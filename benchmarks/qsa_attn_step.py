"""Decode cost of ONE attention step vs context length: dense vs MSA vs QSA (example 20), batch 1, 1 thread.

End-to-end PyTorch decode is dominated by per-op overhead at these sizes, so this times only the attention layer's
decode step (index scores + top-k + gather + softmax attention, or plain dense attention) over a filled cache.

    uv run python benchmarks/qsa_attn_step.py --d 96 --contexts 512,2048,8192,32768,131072
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from lilbits.models.looped_msa import MSACore
from lilbits.models.qsa import QSACore, _msa_new_cache


def bench(fn, n: int) -> float:
    for _ in range(5):
        fn()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t) / n * 1e3


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=96)
    ap.add_argument("--contexts", default="512,2048,8192,32768,131072")
    ap.add_argument("--iters", type=int, default=200)
    a = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    msa = MSACore(a.d, 4, 2, 32, 16, 4).eval()
    qsa = QSACore(a.d, 4, 2, 2, 32, 4, 15, mlp=False).eval()
    del msa.mlp
    msa.mlp = None
    rows = []
    for T in (int(c) for c in a.contexts.split(",")):
        t = T - 1
        x = torch.randn(1, 1, a.d)
        mc = _msa_new_cache(msa, T)
        mc.K.normal_(), mc.V.normal_(), mc.KI.normal_()
        qc = qsa.new_cache(T)
        qc.K.normal_(), qc.V.normal_(), qc.KB.normal_()

        def msa_step(sparse):
            # MSACore.step without its MLP (the same attention code as decode)
            from lilbits.models.looped_msa import _attn_only_step

            return _attn_only_step(msa, x, (mc.K, mc.V, mc.KI), t, sparse)

        row = {
            "context": T,
            "dense_ms": bench(lambda: msa_step(False), a.iters),
            "msa_ms": bench(lambda: msa_step(True), a.iters),
            "qsa_ms": bench(lambda: qsa.step_attn(x, qc, t, True), a.iters),
            "dense_kv_bytes_fp16": T * 2 * msa.G * msa.D * 2,
            "msa_index_bytes_fp16": T * msa.d_idx * 2,
            "qsa_index_bytes_fp16": (T // qsa.r + qsa.r) * qsa.d_idx * 2,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
