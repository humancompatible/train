import torch
from torch.optim import Optimizer


class MoreauEnvelope(Optimizer):
    r"""
    A wrapper over a PyTorch `Optimizer` that adds the gradient of the Moreau-envelope
    smoothing term :math:`\frac{\mu}{2} \|x - z\|^2` before each primal step, as in the
    smoothed primal-dual methods of Huang, Zhang & Alacaoglu (2025),
    https://arxiv.org/abs/2504.07607.

    The prox centre :math:`z` is an EMA of the iterates, updated from the *pre-step*
    iterate :math:`x_k`: :math:`z \leftarrow (1 - \beta) z + \beta x_k`.
    It is created per parameter at the first step that parameter has a gradient, so
    param groups added to the wrapped optimizer later are covered too. Any other
    attribute is delegated to the wrapped optimizer.

    :meth:`state_dict` / :meth:`load_state_dict` cover only the wrapped optimizer:
    the prox centres are not checkpointed, so they restart at the current iterate
    when training resumes.

    :param optimizer: The primal optimizer to wrap.
    :type optimizer: torch.optim.Optimizer
    :param mu: Smoothing multiplier; defaults to 2.0.
    :type mu: float
    :param beta: Prox-centre update rate; defaults to 0.5.
    :type beta: float
    :param primal_update_process_length: Number of primal steps per prox-centre update; defaults to 1.
    :type primal_update_process_length: int
    :param blacklist: List of indices of param groups to not apply Moreau smoothing to; defaults to None.
    :type blacklist: list[int] | None
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        mu: float = 2.0,
        beta: float = 0.5,
        primal_update_process_length: int = 1,
        blacklist: list[int] | None = None,
    ) -> None:
        if mu < 0:
            raise ValueError(f"The smoothing parameter `mu` must be non-negative, got {mu}.")
        self.optimizer = optimizer
        self.mu, self.beta = mu, beta
        self.primal_update_process_length = primal_update_process_length
        self.iter = 0
        self._z = {}
        self.blacklist = blacklist or []

    def step(self) -> None:
        """Add :math:`\\mu(x - z)` to each parameter's gradient, then step the
        wrapped optimizer. Unlike :meth:`torch.optim.Optimizer.step`, takes no closure."""
        update_z = self.iter + 1 == self.primal_update_process_length
        with torch.no_grad():
            for i, param_group in enumerate(self.optimizer.param_groups):
                if i in self.blacklist:
                    continue
                for param in param_group["params"]:
                    if param.grad is None:
                        continue
                    if param not in self._z:
                        self._z[param] = param.clone()
                    z = self._z[param]
                    param.grad.add_(param, alpha=self.mu).add_(z, alpha=-self.mu)
                    if update_z:
                        z.lerp_(param, self.beta)

        self.optimizer.step()
        self.iter = (self.iter + 1) % self.primal_update_process_length

    def __getattr__(self, name):
        # Missing only after unpickling without __getstate__; guards against
        # infinite recursion through self.optimizer.
        if name == "optimizer":
            raise AttributeError(name)
        return getattr(self.optimizer, name)

    def __getstate__(self):
        # Optimizer.__getstate__ keeps only defaults/state/param_groups, which here
        # live on the wrapped optimizer.
        return self.__dict__.copy()

    def __setstate__(self, state):
        # Bypasses Optimizer.__setstate__, whose _patch_step_function would wrap
        # MoreauEnvelope.step class-wide and run the inner optimizer's hooks twice.
        self.__dict__.update(state)

    # Optimizer.load_state_dict would write state/param_groups onto the wrapper,
    # shadowing the delegation. shortcut: prox centres _z are not saved, so they
    # restart at the current iterate on resume; save them if that matters.
    def state_dict(self):
        """State of the wrapped optimizer. The prox centres are not included."""
        return self.optimizer.state_dict()

    def load_state_dict(self, state_dict):
        """Load the state of the wrapped optimizer, as returned by :meth:`state_dict`."""
        self.optimizer.load_state_dict(state_dict)


class MoreauHook:
    r"""
    Moreau-envelope smoothing as a step pre-hook on a PyTorch `Optimizer`; same maths
    and parameters as :class:`MoreauEnvelope`, but the wrapped optimizer stays the one
    you call ``step()`` on, so LR schedulers, ``state_dict`` and pickling need no
    special handling. Call ``self.handle.remove()`` to switch the smoothing off.

    The prox centres are not checkpointed (as in :class:`MoreauEnvelope`), so they
    restart at the current iterate when training resumes.
    """

    # shortcut: add a state_dict here if resuming must restore the prox centres _z.

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        mu: float = 2.0,
        beta: float = 0.5,
        primal_update_process_length: int = 1,
        blacklist: list[int] | None = None,
    ) -> None:
        if mu < 0:
            raise ValueError(f"The smoothing parameter `mu` must be non-negative, got {mu}.")
        self.mu, self.beta = mu, beta
        self.primal_update_process_length = primal_update_process_length
        self.iter = 0
        self._z = {}
        self.blacklist = blacklist or []
        self.handle = optimizer.register_step_pre_hook(self._pre_step)

    @torch.no_grad()
    def _pre_step(self, optimizer, args, kwargs) -> None:
        update_z = self.iter + 1 == self.primal_update_process_length
        for i, param_group in enumerate(optimizer.param_groups):
            if i in self.blacklist:
                continue
            for param in param_group["params"]:
                if param.grad is None:
                    continue
                if param not in self._z:
                    self._z[param] = param.clone()
                z = self._z[param]
                param.grad.add_(param, alpha=self.mu).add_(z, alpha=-self.mu)
                if update_z:
                    z.lerp_(param, self.beta)
        self.iter = (self.iter + 1) % self.primal_update_process_length
