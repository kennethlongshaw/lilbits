"""DeepSeek-V4-style Muon.

Differences from torch.optim.Muon (PyTorch's version follows Keller Jordan's original):
- 10 Newton-Schulz steps in two phases: 8 with the fast quintic (3.4445, -4.7750, 2.0315),
  then 2 with (2, -1.5, 0.5), which pins singular values at 1 instead of leaving them ~0.7-1.2.
- Update RMS matched to AdamW at 0.18 (scale 0.18 * sqrt(max(n, m))), so AdamW lrs carry over.
- Nesterov momentum 0.95, decoupled weight decay W <- W (1 - lr*wd).
Newton-Schulz runs in bf16 on CUDA (as DeepSeek does) and fp32 elsewhere.
"""

from __future__ import annotations

import math

import torch

FAST = (3.4445, -4.7750, 2.0315)
STABLE = (2.0, -1.5, 0.5)


@torch.no_grad()
def hybrid_newton_schulz(
    G: torch.Tensor, fast_steps: int = 8, stable_steps: int = 2, eps: float = 1e-7
) -> torch.Tensor:
    """Approximate the orthogonal polar factor U V^T of G (2D)."""
    dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(dtype)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.t()
    X = X / (X.norm() + eps)
    for i in range(fast_steps + stable_steps):
        a, b, c = FAST if i < fast_steps else STABLE
        A = X @ X.t()
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.t()
    return X.to(G.dtype)


@torch.no_grad()
def batched_newton_schulz(G: torch.Tensor, fast_steps: int = 8, stable_steps: int = 2, eps: float = 1e-7) -> torch.Tensor:
    """hybrid_newton_schulz on a stack of same-shape matrices (k, a, b): one bmm chain for the whole stack."""
    dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(dtype)
    transposed = X.shape[-2] > X.shape[-1]
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)
    for i in range(fast_steps + stable_steps):
        a, b, c = FAST if i < fast_steps else STABLE
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


class DeepSeekMuon(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        update_rms: float = 0.18,
        nesterov: bool = True,
        fast_steps: int = 8,
        stable_steps: int = 2,
        batched: bool = True,
        compile_ns: bool = False,
        cuda_graph: bool = False,
    ):
        """batched: momentum / decay / update with torch._foreach_* and Newton-Schulz once per stack of same-shape
        matrices (bmm) instead of a Python loop per matrix; the same math."""
        self.batched = batched
        # compile_ns: torch.compile the batched Newton-Schulz (one graph per matrix shape; ~30% faster on a 4090)
        self._ns = torch.compile(batched_newton_schulz, dynamic=False) if compile_ns else batched_newton_schulz
        # cuda_graph (CUDA, batched, one param group): the whole step (momentum, decay, Newton-Schulz per shape stack,
        # update) is captured once and replayed: ~900 kernel launches -> one. Gradients are copied into static buffers
        # first (training loops may set grads to None), and lr is a device tensor, so a changing lr needs no recapture.
        self.cuda_graph = cuda_graph
        self._graph = None
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            update_rms=update_rms,
            nesterov=nesterov,
            fast_steps=fast_steps,
            stable_steps=stable_steps,
        )
        super().__init__(params, defaults)
        for g in self.param_groups:
            for p in g["params"]:
                if p.dim() != 2:
                    raise ValueError("DeepSeekMuon only handles 2D parameters")

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        if self.cuda_graph and len(self.param_groups) == 1 and self.param_groups[0]["params"][0].is_cuda:
            self._step_graph(self.param_groups[0])
            return loss
        if self.batched:
            for g in self.param_groups:
                self._step_batched(g)
            return loss
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p)
                buf = state["momentum_buffer"]
                buf.mul_(g["momentum"]).add_(p.grad)
                update = p.grad.add(buf, alpha=g["momentum"]) if g["nesterov"] else buf
                O = hybrid_newton_schulz(update, g["fast_steps"], g["stable_steps"])
                scale = g["update_rms"] * math.sqrt(max(p.shape))
                if g["weight_decay"]:
                    p.mul_(1 - g["lr"] * g["weight_decay"])
                p.add_(O, alpha=-g["lr"] * scale)
        return loss

    def _step_batched(self, g: dict) -> None:
        ps = [p for p in g["params"] if p.grad is not None]
        if not ps:
            return
        grads = [p.grad for p in ps]
        bufs = []
        for p in ps:
            st = self.state[p]
            if "momentum_buffer" not in st:
                st["momentum_buffer"] = torch.zeros_like(p)
            bufs.append(st["momentum_buffer"])
        torch._foreach_mul_(bufs, g["momentum"])
        torch._foreach_add_(bufs, grads)
        ups = torch._foreach_add(grads, bufs, alpha=g["momentum"]) if g["nesterov"] else bufs
        if g["weight_decay"]:
            torch._foreach_mul_(ps, 1 - g["lr"] * g["weight_decay"])
        by_shape: dict[tuple, list[int]] = {}
        for i, p in enumerate(ps):
            by_shape.setdefault(tuple(p.shape), []).append(i)
        for shape, idx in by_shape.items():
            O = self._ns(torch.stack([ups[i] for i in idx]), g["fast_steps"], g["stable_steps"])
            torch._foreach_add_([ps[i] for i in idx], list(O.unbind(0)),
                                alpha=-g["lr"] * g["update_rms"] * math.sqrt(max(shape)))

    def _graph_body(self, g: dict) -> None:
        ps, grads, bufs, lr = self._g_params, self._g_grads, self._g_bufs, self._g_lr
        torch._foreach_mul_(bufs, g["momentum"])
        torch._foreach_add_(bufs, grads)
        ups = torch._foreach_add(grads, bufs, alpha=g["momentum"]) if g["nesterov"] else bufs
        if g["weight_decay"]:
            torch._foreach_mul_(ps, 1 - lr * g["weight_decay"])
        for shape, idx in self._g_shapes:
            O = self._ns(torch.stack([ups[i] for i in idx], 0), g["fast_steps"], g["stable_steps"])
            O = O * (-lr * g["update_rms"] * math.sqrt(max(shape)))
            torch._foreach_add_([ps[i] for i in idx], list(O.unbind(0)))

    def _step_graph(self, g: dict) -> None:
        if self._graph is None:
            ps = list(g["params"])
            self._g_params = ps
            self._g_grads = [torch.zeros_like(p) for p in ps]
            self._g_bufs = []
            for p in ps:
                st = self.state[p]
                st.setdefault("momentum_buffer", torch.zeros_like(p))
                self._g_bufs.append(st["momentum_buffer"])
            self._g_lr = torch.zeros((), device=ps[0].device, dtype=ps[0].dtype)
            shapes: dict[tuple, list[int]] = {}
            for i, p in enumerate(ps):
                shapes.setdefault(tuple(p.shape), []).append(i)
            self._g_shapes = list(shapes.items())
            # warm up on a side stream (allocator / compile), then restore the state the warm-up changed
            saved = [t.clone() for t in ps + self._g_bufs]
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    self._graph_body(g)
            torch.cuda.current_stream().wait_stream(s)
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                self._graph_body(g)
            torch._foreach_copy_(ps + self._g_bufs, saved)
        grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in self._g_params]
        torch._foreach_copy_(self._g_grads, grads)
        self._g_lr.fill_(g["lr"])
        self._graph.replay()
