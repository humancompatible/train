# general
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch.nn.functional import binary_cross_entropy as bce
# fairness
from humancompatible.train.fairness.constraints import demographic_parity
from humancompatible.train.fairness.utils import BalancedBatchSampler, ProportionalBatchSampler
# experiment
from model import BaseClassifier, FairnessClassifier
from data import load_income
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

    c_bound = cfg.bound

    def fairness_con(pred, sens):
        return demographic_parity(pred, sens, mode="overall", ratio=False, absolute=False, bound=c_bound)

    # model
    torch.manual_seed(cfg.torch_seed)
    model = BaseClassifier(
        input_dim=f_tr.shape[1],
        hidden_dim=32,
        output_dim=1
    )

    # dual optimizer
    dual_opt = instantiate(cfg.method.dual, m = g_tr.shape[1])

    #### run ####
    history_df = train(
        model,
        fairness_con,
        dataloader,
        datasets,
        primal=torch.optim.AdamW(model.parameters(), lr=cfg.method.primal_lr),
        dual=dual_opt,
        epochs=cfg.epochs,
    )

    # one column per config value (e.g. method.dual.lr), repeated on every epoch row
    history_df = history_df.merge(pd.json_normalize(OmegaConf.to_container(cfg, resolve=True)), how="cross")
    history_df.to_csv(Path(HydraConfig.get().runtime.output_dir) / "history.csv", index=False)

    

def eval_model(model, constraint_fn, dataset):
    features, groups, labels = dataset[:]
    preds = model(features)
    constraint = constraint_fn(preds, groups)
    loss = bce(preds, labels)
    return loss, constraint

def full_eval_dict(model, datasets, constraint_fn, epoch):
    with torch.no_grad():
        train_loss, train_constraint = eval_model(model, constraint_fn, datasets["train"])
        val_loss, val_constraint = eval_model(model, constraint_fn, datasets["val"])
        test_loss, test_constraint = eval_model(model, constraint_fn, datasets["test"])

    res_dict = {}
    res_dict.update({f"train_c{j}": train_constraint[j].item() for j in range(len(train_constraint))})
    res_dict.update({f"val_c{j}": val_constraint[j].item() for j in range(len(val_constraint))})
    res_dict.update({f"test_c{j}": test_constraint[j].item() for j in range(len(test_constraint))})
    res_dict.update({
        "epoch": epoch,
        "train_loss": train_loss.item(),
        "val_loss": val_loss.item(),
        "test_loss": test_loss.item(),
        # bounds differ per constraint, so log the violation here
        **{f"{s}_viol": c.max().item() for s, c in
           [("train", train_constraint), ("val", val_constraint), ("test", test_constraint)]},
    })
    return res_dict

def train(model, constraint_fn, loader: torch.utils.data.DataLoader, datasets, primal, dual, epochs) -> pd.DataFrame:
    # per-group weights undo the sampler's group shares; plain shuffling has none
    w = getattr(loader.batch_sampler, "group_weights", None)
    model.train()
    history = []

    # evaluate on validation set
    model.eval()
    res_dict = full_eval_dict(model, datasets, constraint_fn, 0) | {"time": 0.0}
    history.append(res_dict)
    model.train()

    train_time = 0.0  # cumulative seconds in optimizer steps, evaluation excluded
    for epoch in range(1, epochs+1):
        t0 = time.perf_counter()
        for batch in loader:
            primal.zero_grad()

            features, groups, labels = batch
            preds = model(features)
            constraint = constraint_fn(preds, groups)
            
            loss = bce(preds, labels, weight=None if w is None else w[groups.argmax(1)].unsqueeze(1))
            lagr = dual.update_forward(loss, constraint)
            
            lagr.backward()
            primal.step()
        train_time += time.perf_counter() - t0

        # evaluate on validation set
        model.eval()
        res_dict = full_eval_dict(model, datasets, constraint_fn, epoch) | {"time": train_time}
        history.append(res_dict)
        model.train()

    return pd.DataFrame(history)


if __name__ == "__main__":
    main()
