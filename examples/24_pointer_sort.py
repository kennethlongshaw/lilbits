"""A pointer network sorts the text before prediction (models/pointer_sort.py), vs the same model reading it in order.

PointerSortLM is a two-level GDN byte LM in SpaceHNet's shape: a byte encoder, a main network that steps once per
block of --block bytes, a byte decoder. Before the encoder summarizes a finished block, the block's bytes are put in
some order; the decoder always reads the text in order and predicts the next byte. Each byte carries a tag for its
position in the block, so no order loses information: the question is only which order the summary is easiest to
learn from. Every model is pretrained from scratch at --bytes-per-param on its own parameter count.

none       text order: the same model without a pointer (the baseline)
sort       bytes sorted by value (a fixed, content-based sort)
reverse    bytes back to front (a fixed, content-blind control)
ptr        learned pointer network: slot queries point at the block's bytes, Sinkhorn makes the pointer scores a
           soft permutation, the forward pass uses the hard one (greedy pointer decoding) with straight-through
           gradients, trained end to end on the next-byte loss alone
ptr2       the same pointer reading the block in two causal passes: a small GDN reads it, then rereads it from the
           state the first read ended in, so every byte's key has seen the whole block (no bidirectional encoder)
ssort2     score-then-sort: the two-pass reader gives each byte one score, the block is sorted by it (SoftSort
           relaxation, Prillo & Eisenschlos 2020, straight-through)

Chunk arms (models/pointer_sort.py ChunkPointerLM): two H-Net levels. Bytes merge into word chunks by SpaceHNet's
space rule; a chunk network reads the chunks in text order; then each finished group of --group chunks is reordered
by the pointer and read by a second level (an encoder over the reordered chunks, a main network once per group). The
byte decoder gets the current chunk's output and the last finished group's output.
c_none     text order (the chunk baseline)
c_ptr, c_ptr2, c_ssort2   the pointer variants above, reordering chunks instead of bytes

hnet       reference: SpaceHNet (space-rule patches, same widths and total depth, no reordering)

train   CorpusBytes(--corpus) train split, Lightning Fabric, DeepSeek Muon on the 2D block matrices + AdamW on the rest
        (--optim adamw: AdamW for all), warmup + cosine; wall, CPU, peak RSS, train bytes/s
test    held-out bpb; for ptr: how far its orders are from text order (identity share, mean displacement, share of
        slots that pick the same position in every block)
infer   batch 1, 1 thread, PyTorch eager: encode (one parallel forward over a --prompt-byte prompt, bytes/s) and
        streaming decode (one byte per call with carried GDN states, bytes/s and ms/byte); linear MACs per byte,
        fixed decode state bytes, peak RSS

uv run python examples/24_pointer_sort.py                                          # smoke run, all models
uv run python examples/24_pointer_sort.py --models ptr --bytes-per-param 10 --ckpt runs/ptr/ptr.pt
"""

from __future__ import annotations

import math
import time

import torch
from torch import nn

from lilbits.corpus import CorpusBytes
from lilbits.measure import Meter
from lilbits.models.pointer_sort import (
    ChunkPointerConfig,
    ChunkPointerLM,
    ChunkPointerStream,
    PointerSortConfig,
    PointerSortLM,
    PointerSortStream,
    perm_stats,
)
from lilbits.models.space_hnet import SpaceHNet, SpaceHNetConfig, SpaceHNetStream
from lilbits.models.stateful_lm import state_bytes
from lilbits.runner import Example, run
from lilbits.training.optim import DeepSeekMuon

# arm -> (order, pointer reader)
BYTE_ARMS = {"none": ("none", "mean"), "sort": ("sort", "mean"), "reverse": ("reverse", "mean"),
             "ptr": ("ptr", "mean"), "ptr2": ("ptr", "twopass"), "ssort2": ("softsort", "twopass")}  # fmt: skip
CHUNK_ARMS = {"c_none": ("none", "mean"), "c_ptr": ("ptr", "mean"), "c_ptr2": ("ptr", "twopass"),
              "c_ssort2": ("softsort", "twopass")}  # fmt: skip
NAMES = (*BYTE_ARMS, *CHUNK_ARMS, "hnet")


def add_args(ap):
    ap.add_argument("--models", default=",".join(NAMES), help=f"comma list from {NAMES}")
    ap.add_argument("--corpus", default="fineweb_edu", help="lilbits.corpus source: fineweb_edu | wiki40b | mixed")
    ap.add_argument("--d-outer", type=int, default=64)
    ap.add_argument("--d-main", type=int, default=96)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--n-enc", type=int, default=1)
    ap.add_argument("--n-main", type=int, default=4)
    ap.add_argument("--n-dec", type=int, default=3)
    ap.add_argument("--block", type=int, default=8, help="byte arms: bytes per block (what the pointer reorders)")
    ap.add_argument("--group", type=int, default=4, help="chunk arms: word chunks per group (pointer reorders)")
    ap.add_argument("--n-chunk", type=int, default=2, help="chunk arms: level-1 GDN blocks over chunks in text order")
    ap.add_argument("--n-enc2", type=int, default=1, help="chunk arms: level-2 GDN blocks over the reordered chunks")
    ap.add_argument("--n-main2", type=int, default=1, help="chunk arms: level-2 GDN blocks, one step per group")
    ap.add_argument("--no-pos-tags", action="store_true", help="drop the in-block position tags (sorting is lossy)")
    ap.add_argument("--d-ptr", type=int, default=32)
    ap.add_argument("--sinkhorn-iters", type=int, default=8)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--gumbel", type=float, default=0.0)
    ap.add_argument("--optim", default="muon_ds", choices=["muon_ds", "adamw"])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--bytes-per-param", type=float, default=0, help="> 0: steps from bytes per own parameter")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--eval-batches", type=int, default=64)
    ap.add_argument("--prompt", type=int, default=2048, help="infer: prompt bytes for the encode timing")
    ap.add_argument("--gen", type=int, default=512, help="infer: bytes fed one at a time for the decode timing")


def build(args, meta):
    out: dict[str, nn.Module] = {}
    for name in args.models.split(","):
        if name == "hnet":
            out[name] = SpaceHNet(SpaceHNetConfig(
                d_outer=args.d_outer, d_main=args.d_main, heads_outer=args.heads, heads_main=args.heads,
                n_enc=args.n_enc, n_main=args.n_main, n_dec=args.n_dec, align="start", max_patch=16,
            ))  # fmt: skip
        elif name in BYTE_ARMS:
            order, reader = BYTE_ARMS[name]
            out[name] = PointerSortLM(PointerSortConfig(
                d_outer=args.d_outer, d_main=args.d_main, heads=args.heads, n_enc=args.n_enc, n_main=args.n_main,
                n_dec=args.n_dec, block=args.block, order=order, reader=reader, pos_tags=not args.no_pos_tags,
                d_ptr=args.d_ptr, sinkhorn_iters=args.sinkhorn_iters, tau=args.tau, gumbel=args.gumbel,
            ))  # fmt: skip
        elif name in CHUNK_ARMS:
            order, reader = CHUNK_ARMS[name]
            out[name] = ChunkPointerLM(ChunkPointerConfig(
                d_outer=args.d_outer, d_main=args.d_main, heads=args.heads, n_enc=args.n_enc, n_chunk=args.n_chunk,
                n_enc2=args.n_enc2, n_main2=args.n_main2, n_dec=args.n_dec, group=args.group, align="start",
                max_patch=16, order=order, reader=reader, pos_tags=not args.no_pos_tags, d_ptr=args.d_ptr,
                sinkhorn_iters=args.sinkhorn_iters, tau=args.tau, gumbel=args.gumbel,
            ))  # fmt: skip
        else:
            raise ValueError(name)
    return out


def _params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def _optimizers(m: nn.Module, args) -> list[torch.optim.Optimizer]:
    """muon_ds: DeepSeek Muon on every 2D nn.Linear weight (blocks, up / down, pointer), AdamW on embeddings, tags,
    slot queries and norms. Muon's update RMS is matched to AdamW, so both use --lr."""
    if args.optim == "adamw":
        return [torch.optim.AdamW(m.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.wd)]
    lin = {id(mod.weight) for mod in m.modules() if isinstance(mod, nn.Linear)}
    mu = [p for p in m.parameters() if id(p) in lin]
    rest = [p for p in m.parameters() if id(p) not in lin]
    return [
        DeepSeekMuon(mu, lr=args.lr, weight_decay=args.wd),
        torch.optim.AdamW(rest, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0),
    ]


def train_fn(models, args, fab):
    out: dict = {}
    for name, m in models.items():
        src = CorpusBytes("train", seed=args.seed, source=args.corpus)
        steps = args.steps
        if args.bytes_per_param > 0:
            steps = math.ceil(args.bytes_per_param * _params(m) / (args.batch * args.seq))
        opts = _optimizers(m, args)
        _, *opts = fab.setup(m, *opts)
        n_warm, losses, stats, t0 = max(1, int(0.05 * steps)), [], {}, time.perf_counter()
        with Meter() as mt:
            for step in range(steps):
                f = (step + 1) / n_warm if step < n_warm else 0.1 + 0.45 * (
                    1 + math.cos(math.pi * (step - n_warm) / max(1, steps - n_warm)))  # fmt: skip
                for o in opts:
                    for g in o.param_groups:
                        g["lr"] = args.lr * f
                x = fab.to_device(src.sample(args.batch, args.seq))
                loss, stats = m.loss(x)
                for o in opts:
                    o.zero_grad(set_to_none=True)
                fab.backward(loss)
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                for o in opts:
                    o.step()
                losses.append(loss.item())
                if (step + 1) % max(1, steps // 20) == 0:
                    el = time.perf_counter() - t0
                    extra = "".join(f" {k} {v:.3f}" for k, v in stats.items() if k != "bytes_per_patch")
                    print(f"{name} {step + 1}/{steps} bpb {loss.item() / math.log(2):.4f}{extra} "
                          f"{el / (step + 1):.3f} s/step", flush=True)  # fmt: skip
        span = max(1, len(losses) // 10)
        train_bytes = steps * args.batch * args.seq
        out[name] = {
            "steps": steps,
            "final_train_bpb": sum(losses[-span:]) / span / math.log(2),
            "bpb_curve": [sum(losses[i * span : (i + 1) * span]) / span / math.log(2) for i in range(10)]
            if len(losses) >= 20
            else [v / math.log(2) for v in losses],
            **{f"last_{k}": v for k, v in stats.items()},
            **mt.as_dict(),
            "train_bytes_per_s": train_bytes / mt.wall_s,
            "params": _params(m),
            "train_bytes": train_bytes,
            "bytes_per_param": train_bytes / _params(m),
            "epochs": train_bytes / len(src),
        }
    return out, {}


def test_fn(models, args):
    src = CorpusBytes("test", seed=999, source=args.corpus)
    ev = [src.sample(8, args.seq) for _ in range(args.eval_batches)]
    out: dict = {}
    for name, m in models.items():
        m.eval()
        tot, perms, bpp = 0.0, [], []
        for x in ev:
            loss, st = m.loss(x)
            tot += loss.item()
            if isinstance(m, (PointerSortLM, ChunkPointerLM)):
                p = m(x[:, :-1])[1]["perm"]
                perms.append(p.reshape(-1, p.shape[-1]))
            if not isinstance(m, PointerSortLM):
                bpp.append(st["bytes_per_patch"])
        res = {"params": _params(m), "bpb": tot / len(ev) / math.log(2)}
        if perms:
            res.update(perm_stats(torch.cat(perms)))
        if isinstance(m, PointerSortLM):
            res["bytes_per_top_step"] = args.block
        else:
            res["bytes_per_chunk"] = sum(bpp) / len(bpp)
            if isinstance(m, ChunkPointerLM):
                res["bytes_per_top_step"] = res["bytes_per_chunk"] * args.group
        out[name] = res
    return out


def _stream(m: nn.Module):
    if isinstance(m, PointerSortLM):
        return PointerSortStream(m)
    return ChunkPointerStream(m) if isinstance(m, ChunkPointerLM) else SpaceHNetStream(m)


def infer_fn(models, args):
    src = CorpusBytes("test", seed=7, source=args.corpus)
    prompt = src.sample(1, args.prompt)[:, : args.prompt]
    text = src.sample(1, args.gen)[0, : args.gen].tolist()
    ev = src.sample(4, args.seq)
    out: dict = {"threads": torch.get_num_threads()}
    for name, m in models.items():
        m.eval()
        with Meter() as mt:
            m(prompt[:, :64])  # warm up
            t, c = time.perf_counter(), time.process_time()
            m(prompt)
            enc_wall, enc_cpu = time.perf_counter() - t, time.process_time() - c
            s = _stream(m)
            for b in text[:16]:  # warm up
                s.feed(b)
            s = _stream(m)
            t, c = time.perf_counter(), time.process_time()
            for b in text:
                s.feed(b)
            dec_wall, dec_cpu = time.perf_counter() - t, time.process_time() - c
        if isinstance(m, PointerSortLM):
            macs = m.macs_per_byte()
            states = [*s.enc, *s.main, *s.dec]
        else:
            macs = m.macs_per_byte(m(ev[:, :-1])[1]["bytes_per_patch"])
            if isinstance(m, ChunkPointerLM):
                states = [*s.enc, *s.chunk, *s.enc2, *s.main2, *s.dec]
            else:
                states = [*s.enc, *s.main, *s.dec]
        out[name] = {
            "encode_bytes_per_s": args.prompt / enc_wall,
            "encode_cpu_us_per_byte": enc_cpu / args.prompt * 1e6,
            "decode_bytes_per_s": args.gen / dec_wall,
            "decode_ms_per_byte": dec_wall / args.gen * 1e3,
            "decode_cpu_ms_per_byte": dec_cpu / args.gen * 1e3,
            "macs_per_byte": macs,
            "decode_state_bytes_fp32": state_bytes(states),
            **mt.as_dict(),
        }
    return out


EXAMPLE = Example(
    "24_pointer_sort", __doc__ or "", add_args, build, train_fn, test_fn, infer_fn,
    runtime_args=("prompt", "gen", "eval_batches"),
)  # fmt: skip

if __name__ == "__main__":
    run(EXAMPLE)
