# general
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.nn.functional import binary_cross_entropy as bce
import numpy as np
# fairness
from humancompatible.train.fairness.constraints import demographic_parity
from humancompatible.train.fairness.utils import BalancedBatchSampler, ProportionalBatchSampler
# experiment
from model import FairnessClassifier
from data import load_income
from humancompatible.train.sqp.ghost import GhostConfig, GhostSQP, TensorSampler
# hydra
import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig):
    # data
    (f_tr, g_tr, y_tr, f_val, g_val, y_val, f_test, g_test, y_test) = load_income(
        cfg.data.states, cfg.data.sens_attrs, val_split=True, split_seed=cfg.split_seed
    )
    datasets = { "train": TensorDataset(torch.tensor(f_tr), torch.tensor(g_tr), torch.tensor(y_tr)),
        "val": TensorDataset(torch.tensor(f_val), torch.tensor(g_val), torch.tensor(y_val)),
        "test": TensorDataset(torch.tensor(f_test), torch.tensor(g_test), torch.tensor(y_test)) }

    if cfg.data.sampling == "balanced":
        dataloader = DataLoader(
            datasets["train"],
            batch_sampler=BalancedBatchSampler(datasets["train"].tensors[1], batch_size=cfg.data.batch_size),
        )
    elif cfg.data.sampling == "proportional":
        dataloader = DataLoader(
            datasets["train"],
            batch_sampler=ProportionalBatchSampler(datasets["train"].tensors[1], batch_size=cfg.data.batch_size),
        )
    elif cfg.data.sampling is None:
        dataloader = DataLoader(datasets["train"], batch_size=cfg.data.batch_size, shuffle=True)
    else:
        raise ValueError(f"Unknown sampling option: {cfg.data.sampling}")

    # model
    torch.manual_seed(cfg.torch_seed)
    model = FairnessClassifier(
        # intersectional (one constraint per crossed group), same constraint as train.py
        fairness_constraint=lambda pred, sens: demographic_parity(
            pred, sens, mode="overall", absolute=False, ratio=False, bound=cfg.bound),
        input_dim=f_tr.shape[1],
        hidden_dim=32,
        output_dim=1
    ).to(cfg.device)

    ghost_cfg = GhostConfig(
        base_batch=cfg.method.base_batch,
        tau=cfg.method.tau,
        rho=cfg.method.rho,
        beta=cfg.method.beta if not cfg.method.solve_relaxed else None,
        lambda_=cfg.method.lambda_,
        gamma0=cfg.method.gamma0,
        gamma_power=cfg.method.gamma_power,
        solve_dual=cfg.method.solve_dual,
        solve_relaxed=cfg.method.solve_relaxed,
        monte_carlo_sampling=cfg.method.get("monte_carlo_sampling", False),
        alpha=cfg.method.get("alpha"),
        qp_solver=cfg.method.get("qp_solver", "osqp"),
    )

    if ghost_cfg.monte_carlo_sampling:
        # MLMC draws its own batches; batches are row indices into the train set
        X, S, Y = (t.to(cfg.device) for t in datasets["train"].tensors)
        idx = torch.arange(len(Y), device=cfg.device)
        sampler = TensorSampler(idx, idx)  # shortcut: (X, y) slots both hold row indices; write a 3-tensor Sampler if this confuses
        objective_fn = lambda net, b: bce(net(X[b[0]]), Y[b[0]])
        constraint_fns = lambda net, b: net(X[b[0]], S[b[0]])[1]
    else:
        sampler = objective_fn = constraint_fns = None  # loss/constraint tensors are passed to step()

    solver = GhostSQP(
        model,
        objective_fn=objective_fn,
        constraint_fns=constraint_fns,
        sampler=sampler,
        cfg=ghost_cfg,
        rng=np.random.default_rng(cfg.torch_seed)
    )


    #### run ####
    history_df = train_ghost(
        model,
        dataloader,
        datasets,
        solver,
        cfg.epochs
    )

    # one column per config value (e.g. method.dual.lr), repeated on every epoch row
    history_df = history_df.merge(pd.json_normalize(OmegaConf.to_container(cfg, resolve=True)), how="cross")
    history_df.to_csv(Path(HydraConfig.get().runtime.output_dir) / "history.csv", index=False)

    

def eval_model(model, dataset):
    # datasets and loader stay on CPU; data moves to the model's device at use
    features, groups, labels = (t.to(next(model.parameters()).device) for t in dataset[:])
    preds, constraint = model(features, sens=groups)
    loss = bce(preds, labels)
    return loss, constraint

def full_eval_dict(model, datasets, epoch):
    with torch.no_grad():
        train_loss, train_constraint = eval_model(model, datasets["train"])
        val_loss, val_constraint = eval_model(model, datasets["val"])
        test_loss, test_constraint = eval_model(model, datasets["test"])

    res_dict = {}
    res_dict.update({f"train_c{j}": train_constraint[j].item() for j in range(len(train_constraint))})
    res_dict.update({f"val_c{j}": val_constraint[j].item() for j in range(len(val_constraint))})
    res_dict.update({f"test_c{j}": test_constraint[j].item() for j in range(len(test_constraint))})
    res_dict.update({
        "epoch": epoch,
        "train_loss": train_loss.item(),
        "val_loss": val_loss.item(),
        "test_loss": test_loss.item(),
        **{f"{s}_viol": c.max().item() for s, c in
           [("train", train_constraint), ("val", val_constraint), ("test", test_constraint)]},
    })
    return res_dict

def train_ghost(model: FairnessClassifier, loader, datasets, solver, epochs) -> pd.DataFrame:
    history = []
    
    model.eval()
    res_dict = full_eval_dict(model, datasets, 0) | {"time": 0.0}
    history.append(res_dict)
    model.train()

    train_time = 0.0  # cumulative seconds in solver steps, evaluation excluded
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        if solver.cfg.monte_carlo_sampling:
            # same number of steps per epoch as the loader, so epochs line up with the other runs
            for _ in range(len(loader)):
                info = solver.step()
        else:
            device = next(model.parameters()).device
            for feat, sens, labels in loader:
                feat, sens, labels = feat.to(device), sens.to(device), labels.to(device)

                preds, c = model(feat, sens)
                loss = bce(preds, labels)
                info = solver.step(loss, c)
        if next(model.parameters()).is_cuda:
            torch.cuda.synchronize()  # count queued GPU work in this epoch
        train_time += time.perf_counter() - t0

        # evaluate on validation set
        model.eval()
        res_dict = full_eval_dict(model, datasets, epoch) | {"time": train_time}
        history.append(res_dict)
        model.train()

    return pd.DataFrame(history)
        

if __name__ == "__main__":
    main()
