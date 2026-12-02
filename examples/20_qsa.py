"""Qwen Sparse Attention (QSA, Qwen3.8-Flash-Next) vs dense attention vs example 17's MSA, on FineWeb-Edu bytes.

QSA (models/qsa.py): a light MQA indexer scores 4-byte micro-blocks from block-MEAN-POOLED keys (one indexer key per
4 bytes), sum over index heads of ReLU(q . k_block); each query attends to its top 15 complete blocks plus its own
micro-block (at most 64 bytes, example 17's MSA budget). Indexer trained by KL to the max-pooled, head-summed main
attention: dense attention + KL for the first --dense-frac of steps, then sparse.

Two layouts, every model trained at --bytes-per-param on its own params:

Qwen layout at flagship size (d --d, 4 layers):
flag       the flagship: plain GDN d96 x 4, 4 heads, q/k/v conv 4 (LeanLM)
q_dense    3 flagship GDN blocks + 1 dense softmax attention block (Qwen3.8-Next's 3:1 ratio)
q_msa      the same with MSA (example 17's MSACore: per-token index scores, max-pooled 16-byte blocks, top 4)
q_qsa      the same with QSA

Example 17's best looped model (one GDN + attention + SwiGLU block looped 1..--rloops, width --loop-d):
hyb_dense  example 17's hyb_dense (its fineweb-edu winner)
hyb_msa    example 17's hyb (MSA)
hyb_qsa    the same block with QSA

train   CorpusBytes(--corpus) train split, Lightning Fabric, AdamW + warmup/cosine (example 17's loop)
test    held-out bpb (looped: per test-time loop count); sparse models also with sparsity switched off
infer   batch 1, PyTorch eager, 1 thread: decode ms/byte after a --prompt prefill and after a --long-prompt prefill,
        attended keys per step, memory that grows with context (K/V + indexer keys, FP16) vs the fixed GDN state

uv run python examples/20_qsa.py                                           # smoke run
uv run python examples/20_qsa.py --mode train --models q_qsa --bytes-per-param 20 --ckpt runs/qsa/q_qsa.pt
"""

from __future__ import annotations

import math
import time

import torch
from torch import nn

from lilbits.corpus import CorpusBytes
from lilbits.measure import Meter
from lilbits.models.lean_lm import LeanLM
from lilbits.models.looped_msa import HybridLoopLM
from lilbits.models.qsa import QSAHybridLoopLM, QwenStackLM, attn_cache_bytes
from lilbits.models.stateful_lm import state_bytes
from lilbits.runner import Example, run

STACK = ("flag", "q_dense", "q_msa", "q_qsa")
LOOP = ("hyb_dense", "hyb_msa", "hyb_qsa")
ATTN = (QwenStackLM, HybridLoopLM)


def add_args(ap):
    ap.add_argument("--models", default=",".join(STACK + LOOP), help=f"comma list from {STACK + LOOP}")
    ap.add_argument("--corpus", default="fineweb_edu", help="lilbits.corpus source: fineweb_edu | wiki40b | mixed")
    ap.add_argument("--d", type=int, default=96, help="Qwen-layout / flagship width")
    ap.add_argument("--loop-d", type=int, default=160, help="looped-hybrid width (example 17's fineweb-edu run)")
    ap.add_argument("--gdn-heads", type=int, default=4)
    ap.add_argument("--conv-size", type=int, default=4, help="GDN q/k/v short conv in the Qwen-layout models")
    ap.add_argument("--rloops", type=int, default=6, help="looped: max loops (random 1..rloops per training step)")
    ap.add_argument("--test-loops", default="1,2,3,4,6")
    ap.add_argument("--decode-loops", type=int, default=4)
    ap.add_argument("--attn-heads", type=int, default=4)
    ap.add_argument("--kv-groups", type=int, default=2)
    ap.add_argument("--d-idx", type=int, default=32, help="index head width (MSA and QSA)")
    ap.add_argument("--msa-block", type=int, default=16)
    ap.add_argument("--msa-topk", type=int, default=4)
    ap.add_argument("--qsa-block", type=int, default=4, help="QSA micro-block, bytes (the paper's r = 4)")
    ap.add_argument("--qsa-blocks", type=int, default=15, help="QSA selected blocks (+ the own block)")
    ap.add_argument("--idx-heads", type=int, default=2, help="QSA index query heads")
    ap.add_argument("--dense-frac", type=float, default=0.2, help="sparse models: share of steps dense + KL")
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--bytes-per-param", type=float, default=0, help="> 0: steps from bytes per own parameter")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--eval-batches", type=int, default=16)
    ap.add_argument("--prompt", type=int, default=512, help="infer: prompt bytes")
    ap.add_argument("--gen", type=int, default=128, help="infer: bytes to decode")
    ap.add_argument("--long-prompt", type=int, default=4096, help="infer: a long prompt (0: skip)")


def _stack(args, kind: str) -> QwenStackLM:
    return QwenStackLM(
        args.d, args.gdn_heads, 3, 1, kind, args.attn_heads, args.kv_groups, args.d_idx, args.msa_block,
        args.msa_topk, args.qsa_block, args.qsa_blocks, args.idx_heads, args.conv_size,
    )  # fmt: skip


def build(args, meta):
    out: dict[str, nn.Module] = {}
    for name in args.models.split(","):
        if name == "flag":
            lin = lambda i, o: nn.Linear(i, o, bias=False)
            out[name] = LeanLM(args.d, args.gdn_heads, 4, lin, n_draft=0, conv_size=args.conv_size)
        elif name in ("q_dense", "q_msa", "q_qsa"):
            out[name] = _stack(args, name[2:])
        elif name in ("hyb_dense", "hyb_msa"):
            m = HybridLoopLM(
                args.loop_d, args.gdn_heads, args.rloops, True, args.attn_heads, args.kv_groups, args.d_idx,
                args.msa_block, args.msa_topk,
            )  # fmt: skip
            m.sparse = name == "hyb_msa"
            out[name] = m
        elif name == "hyb_qsa":
            out[name] = QSAHybridLoopLM(
                args.loop_d, args.gdn_heads, args.rloops, args.attn_heads, args.kv_groups, args.idx_heads, args.d_idx,
                args.qsa_block, args.qsa_blocks,
            )  # fmt: skip
        else:
            raise ValueError(name)
    return out


def _params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def train_fn(models, args, fab):
    out: dict = {}
    for name, m in models.items():
        src = CorpusBytes("train", seed=args.seed, source=args.corpus)
        steps = args.steps
        if args.bytes_per_param > 0:
            steps = math.ceil(args.bytes_per_param * _params(m) / (args.batch * args.seq))
        depth_g = torch.Generator().manual_seed(args.seed + 17)
        with Meter() as mt:
            sparse_final = getattr(m, "sparse", False)
            kw = args.kl_weight if isinstance(m, ATTN) and sparse_final else 0.0
            n_dense = round(args.dense_frac * steps) if kw else steps
            opt = torch.optim.AdamW(m.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.wd)
            wrapped, opt = fab.setup(m, opt)
            n_warm, losses, info, t0 = max(1, int(0.05 * steps)), [], {}, time.perf_counter()
            for step in range(steps):
                if isinstance(m, ATTN):
                    m.sparse = sparse_final and step >= n_dense
                f = (
                    (step + 1) / n_warm
                    if step < n_warm
                    else 0.1 + 0.45 * (1 + math.cos(math.pi * (step - n_warm) / max(1, steps - n_warm)))
                )
                for g in opt.param_groups:
                    g["lr"] = args.lr * f
                x = fab.to_device(src.sample(args.batch, args.seq))
                if isinstance(m, HybridLoopLM):
                    r = int(torch.randint(1, m.loops + 1, (1,), generator=depth_g))
                    loss, info = m.loss(x, kw, loops=r)
                elif isinstance(m, QwenStackLM):
                    loss, info = m.loss(x, kw)
                else:
                    loss, info = m.loss(x, 0)
                opt.zero_grad(set_to_none=True)
                fab.backward(loss)
                fab.clip_gradients(wrapped, opt, max_norm=1.0)
                opt.step()
                losses.append(info["ce"])
                if (step + 1) % max(1, steps // 20) == 0:
                    el = time.perf_counter() - t0
                    extra = f" kl {info['index_kl']:.3f}" if "index_kl" in info else ""
                    print(f"{name} {step + 1}/{steps} ce {info['ce']:.4f}{extra} {el / (step + 1):.2f} s/step",
                          flush=True)  # fmt: skip
            if isinstance(m, ATTN):
                m.sparse = sparse_final
            span = max(1, len(losses) // 10)
        train_bytes = steps * args.batch * args.seq
        out[name] = {
            "steps": steps,
            "dense_steps": n_dense if kw else None,
            **{k: v for k, v in info.items() if k != "ce"},
            "final_ce": sum(losses[-span:]) / span,
            "ce_curve": [sum(losses[i * span : (i + 1) * span]) / span for i in range(10)]
            if len(losses) >= 20
            else losses,
            **mt.as_dict(),
            "params": _params(m),
            "train_bytes": train_bytes,
            "bytes_per_param": train_bytes / _params(m),
            "epochs": train_bytes / len(src),
        }
    return out, {}


def held_out(args):
    src = CorpusBytes("test", seed=999, source=args.corpus)
    return [src.sample(args.batch, args.seq) for _ in range(args.eval_batches)]


@torch.no_grad()
def bpb(m: nn.Module, batches, loops: int | None = None) -> float:
    tot = 0.0
    for x in batches:
        if isinstance(m, HybridLoopLM):
            logits = m(x[:, :-1], loops=loops)[0]
        else:
            logits = m(x[:, :-1])[0]
        tot += nn.functional.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten()).item()
    return tot / len(batches) / math.log(2)


def test_fn(models, args):
    ev = held_out(args)
    out: dict = {}
    for name, m in models.items():
        m.eval()
        res: dict = {"params": _params(m)}
        if isinstance(m, HybridLoopLM):
            loops = [int(n) for n in args.test_loops.split(",")]
            res["bpb_by_test_loops"] = {n: bpb(m, ev, n) for n in loops}
            best = min(res["bpb_by_test_loops"], key=res["bpb_by_test_loops"].get)
            res["bpb"], res["best_loops"] = res["bpb_by_test_loops"][best], best
            if m.sparse:
                m.sparse = False
                res["bpb_sparsity_off"] = bpb(m, ev, best)
                m.sparse = True
                res["mean_attended_keys_per_query"] = m(ev[0][:, :-1], loops=best)[2].item()
        else:
            res["bpb"] = bpb(m, ev)
            if isinstance(m, QwenStackLM) and m.sparse:
                m.sparse = False
                res["bpb_sparsity_off"] = bpb(m, ev)
                m.sparse = True
                res["mean_attended_keys_per_query"] = m(ev[0][:, :-1])[2].item()
        out[name] = res
    return out


@torch.no_grad()
def _decode_ms(m: nn.Module, prompt: torch.Tensor, n: int, loops: int | None):
    """Decode-only wall and CPU ms per byte: generate(n + 1) minus a prefill-only generate(1)."""

    def gen(k):
        if isinstance(m, LeanLM):
            return m.generate(prompt, k), {}
        if isinstance(m, HybridLoopLM):
            return m.generate(prompt, k, loops=loops)
        return m.generate(prompt, k)

    gen(1)
    t, c = time.perf_counter(), time.process_time()
    gen(1)
    pt, pc = time.perf_counter() - t, time.process_time() - c
    t, c = time.perf_counter(), time.process_time()
    _, info = gen(n + 1)
    wt, wc = time.perf_counter() - t, time.process_time() - c
    return (wt - pt) / n * 1e3, (wc - pc) / n * 1e3, info


def _fixed_state(m: nn.Module, prompt: torch.Tensor, loops: int) -> int:
    with torch.no_grad():
        if isinstance(m, LeanLM):
            return state_bytes(m(prompt)[1])
        if isinstance(m, QwenStackLM):
            return state_bytes(m.gdn_states(prompt))
        _, s0 = m._gdn(m.embed(prompt), None)
        return state_bytes([s0]) * loops  # one GDN state per loop


def _cache(m: nn.Module, T: int) -> int:
    """FP16 memory that grows with context: K/V, plus indexer keys only for sparse models."""
    if isinstance(m, QwenStackLM):
        return m.cache_bytes(T)
    if isinstance(m, HybridLoopLM):
        return attn_cache_bytes(m.core, T, m.sparse)
    return 0


def infer_fn(models, args):
    src = CorpusBytes("test", seed=7, source=args.corpus)
    prompts = {"short": src.sample(1, args.prompt)[:, : args.prompt]}
    if args.long_prompt:
        prompts["long"] = src.sample(1, args.long_prompt)[:, : args.long_prompt]
    out: dict = {"threads": torch.get_num_threads(), "gen": args.gen}
    for name, m in models.items():
        m.eval()
        loops = args.decode_loops if isinstance(m, HybridLoopLM) else None
        with Meter() as mt:
            res: dict = {"decode_loops": loops}
            _decode_ms(m, prompts["short"][:, :32], 4, loops)  # warm up
            for key, p in prompts.items():
                T = p.shape[1] + args.gen
                ms, cpu, info = _decode_ms(m, p, args.gen, loops)
                res[key] = {
                    "context_bytes": T,
                    "decode_ms_per_byte": ms,
                    "decode_cpu_ms_per_byte": cpu,
                    **info,
                    "growing_cache_bytes_fp16": _cache(m, T),
                }
            res["fixed_state_bytes"] = _fixed_state(m, prompts["short"], loops or 1)
            res["cache_bytes_per_context_byte_fp16"] = _cache(m, 1000) / 1000
        out[name] = {**res, **mt.as_dict()}
    return out


EXAMPLE = Example(
    "20_qsa", __doc__ or "", add_args, build, train_fn, test_fn, infer_fn,
    runtime_args=("gen", "prompt", "long_prompt", "decode_loops", "test_loops", "eval_batches"),
)  # fmt: skip

if __name__ == "__main__":
    run(EXAMPLE)
