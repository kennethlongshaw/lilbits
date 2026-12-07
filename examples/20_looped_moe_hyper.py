"""Looped MoE + FiLM hypernetwork (models/looped_moe.py) vs dense, dense looped and plain MoE at matched params.

lmoe_h       the full recipe: unique first / last GDN blocks, one shared GDN + MoE block looped (random 1..--loops
             in training, truncated backprop through the last --bptt loops), loop embedding in the router, per-loop
             aux-loss-free balancing + router z-loss, loop-boundary RMSNorm + input re-injection, sandwich norms,
             FiLM hypernetwork W = U·diag(1 + s_t)·V (zero-init, tanh-bounded, 0.2x lr); staged training:
               A (first 30%)  1 loop: a plain MoE
               B (to 65%)     random loop counts, truncated backprop
               C (rest)       hypernetwork on; the base is frozen for its first --freeze share of steps, then not
lmoe         lmoe_h without the hypernetwork (stages A, B, then more B)
lmoe_cold    lmoe_h trained all at once: random loops and hypernetwork on from step 0
lmoe_naive   looped MoE without the stabilizers: fixed --loops loops, full backprop, no boundary norm / re-injection
             / sandwich norms, no hypernetwork
moe          plain MoE: first + 2 unique GDN + MoE blocks + last, experts per block chosen to match lmoe_h's params
dloop        dense looped: one shared GDN + SwiGLU block, SwiGLU width chosen to match params, lmoe's recipe/stages
dloop_h      dloop + the hypernetwork (stage C as in lmoe_h)
dense        plain GDN + SwiGLU stack, depth chosen to match params

v2 (after v1's results; results/looped_moe/README.md):
lmoe2_nohyp  every pass reads A[norm(x); e] + loop_emb[l] (learned adapter, loop embedding on the hidden state)
lmoe2_cold   lmoe2_nohyp + a per-expert FiLM hypernetwork (--hyper2 wide) at --hyper2-lr, no stages, no freeze
lmoe2_h      lmoe2_cold staged by conversion: a plain MoE with 2 unique blocks of experts / 2 experts trains for the
             first stage, then is tied into the loop (experts concatenated, GDN mixers averaged)
lmoe2_div    lmoe2_cold + --div-weight x the agreement of consecutive loops' router distributions

Every model trains on the same bytes (--bytes-per-param x lmoe_h's params), on --corpus.
test    held-out bpb; looped models per test-time loop count (and with the hypernetwork switched off); monitoring
        signals on held-out data: residual RMS after each loop, expert load per loop, routing overlap between
        consecutive loops (chance = k / experts), |s| and tanh saturation
infer   batch 1, 1 thread: prefill bytes/s and decode ms/byte per loop count, active weights per byte, fp16/int8 size

uv run python examples/20_looped_moe_hyper.py                                         # smoke run
uv run python examples/20_looped_moe_hyper.py --corpus fineweb_edu --bytes-per-param 20 --models lmoe_h,moe
"""

from __future__ import annotations

import math
import time

import torch
from torch import nn

from lilbits.corpus import CorpusBytes
from lilbits.measure import Meter
from lilbits.models.looped_moe import LoopedMoELM, routing_overlap, tie_into_loop
from lilbits.runner import Example, run

ALL = ("lmoe_h", "lmoe", "lmoe_cold", "lmoe_naive", "moe", "dloop", "dloop_h", "dense")
V2 = ("lmoe2_h", "lmoe2_cold", "lmoe2_nohyp", "lmoe2_div")
LOOPED = ("lmoe_h", "lmoe", "lmoe_cold", "lmoe_naive", "dloop", "dloop_h", *V2)
STAGED = ("lmoe_h", "lmoe", "dloop", "dloop_h")


def add_args(ap):
    ap.add_argument("--models", default=",".join(ALL), help=f"comma list from {ALL}")
    ap.add_argument("--corpus", default="fineweb_edu", help="fineweb_edu | wiki40b | mixed")
    ap.add_argument("--d", type=int, default=96)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--exp-hidden", type=int, default=128, help="hidden width of one expert")
    ap.add_argument("--k", type=int, default=2, help="active experts per token")
    ap.add_argument("--loops", type=int, default=4, help="max loops (random 1..loops while training)")
    ap.add_argument("--bptt", type=int, default=2, help="loops that keep gradients (the last ones)")
    ap.add_argument("--hyper", type=int, default=32, help="hypernetwork hidden width")
    ap.add_argument("--hyper-lr", type=float, default=0.2, help="hypernetwork lr multiplier")
    ap.add_argument("--hyper2", type=int, default=16, help="v2 hypernetwork hidden width (per-expert output)")
    ap.add_argument("--hyper2-lr", type=float, default=1.0, help="v2 hypernetwork lr multiplier")
    ap.add_argument("--div-weight", type=float, default=0.1, help="lmoe2_div: weight of the loop-diversity loss")
    ap.add_argument("--freeze", type=float, default=0.1, help="share of all steps the base is frozen at stage C start")
    ap.add_argument("--stages", default="0.3,0.65", help="ends of stage A and B as shares of the steps")
    ap.add_argument("--z-weight", type=float, default=1e-3)
    ap.add_argument("--bias-gamma", type=float, default=1e-3, help="aux-loss-free balancing step")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--bytes-per-param", type=float, default=0, help="> 0: overrides --steps (lmoe_h's params)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--eval-batches", type=int, default=16)
    ap.add_argument("--test-loops", default="1,2,3,4,6")
    ap.add_argument("--decode-loops", default="1,2,4")
    ap.add_argument("--prompt", type=int, default=512)
    ap.add_argument("--gen", type=int, default=128)


def _params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def parse_spec(name: str) -> dict:
    """lm-E4-k2-h128-L4-fixed-naive: E experts of hidden h, k active, max L loops, fixed | rand loop count,
    optional U1 (a unique GDN mixer per loop, only the MoE FFN shared),
    wiring naive (no boundary norm / re-injection / sandwich) | adapter (v2) | normadd (v1 recipe). No hypernetwork."""
    parts = name.split("-")[1:]
    out = {"wiring": parts[-1], "mode": parts[-2]}
    for p in parts[:-2]:
        out[p[0]] = int(p[1:])
    return out


def _make(args, name: str, *, mid_hidden: int = 0, experts: int = 0, n_mid: int = 0) -> LoopedMoELM:
    a = args
    if name.startswith("dense-"):  # dense-N: N + 2 plain GDN + SwiGLU blocks (smaller-dense controls)
        return LoopedMoELM(a.d, a.heads, 1, int(a.d * 8 / 3) // 8 * 8, 1, 1, int(name[6:]), 0, recipe=False)
    if name.startswith("lm-"):
        c = parse_spec(name)
        recipe = c["wiring"] != "naive"
        loop_in = {"naive": "none", "adapter": "adapter", "normadd": "norm_add"}[c["wiring"]]
        return LoopedMoELM(
            a.d,
            a.heads,
            c["E"],
            c["h"],
            c["k"],
            c["L"],
            1,
            0,
            recipe=recipe,
            loop_in=loop_in,
            unique_mixers=c.get("U", 0) > 0,
        )
    if name in ("lmoe_h", "lmoe", "lmoe_cold"):
        return LoopedMoELM(a.d, a.heads, a.experts, a.exp_hidden, a.k, a.loops, 1, a.hyper if name != "lmoe" else 0)
    if name == "lmoe_naive":
        return LoopedMoELM(a.d, a.heads, a.experts, a.exp_hidden, a.k, a.loops, 1, 0, recipe=False)
    if name == "moe":
        return LoopedMoELM(a.d, a.heads, experts, a.exp_hidden, a.k, 1, 2, 0, recipe=False)
    if name in ("dloop", "dloop_h"):
        return LoopedMoELM(a.d, a.heads, 1, mid_hidden, 1, a.loops, 1, a.hyper if name == "dloop_h" else 0)
    if name == "dense":
        return LoopedMoELM(a.d, a.heads, 1, int(a.d * 8 / 3) // 8 * 8, 1, 1, n_mid, 0, recipe=False)
    if name in V2:  # v2: adapter loop input + loop embedding on the hidden state, per-expert FiLM at full lr
        hyp = 0 if name == "lmoe2_nohyp" else a.hyper2
        return LoopedMoELM(
            a.d, a.heads, a.experts, a.exp_hidden, a.k, a.loops, 1, hyp, loop_in="adapter", per_expert=True
        )
    raise ValueError(name)


def _tie_source(args) -> LoopedMoELM:
    """lmoe2_h's stage A: a plain MoE with 2 unique sandwich-norm blocks of experts / 2 experts each."""
    a = args
    return LoopedMoELM(a.d, a.heads, a.experts // 2, a.exp_hidden, a.k, 1, 2, 0, recipe=True)


def matched(args) -> dict:
    """Free size knob of each baseline, chosen so its params are closest to lmoe_h's."""
    with torch.device("meta"):
        target = _params(_make(args, "lmoe_h"))
        best = lambda name, key, rng: min(rng, key=lambda v: abs(_params(_make(args, name, **{key: v})) - target))
        return {
            "target_params": target,
            "moe_experts": best("moe", "experts", range(1, 2 * args.experts + 1)),
            "dloop_hidden": best("dloop", "mid_hidden", range(64, 64 * args.d, 16)),
            "dense_mid": best("dense", "n_mid", range(1, 16)),
        }


def build(args, meta):
    m = meta.get("matched") or matched(args)
    kw = {"moe": {"experts": m["moe_experts"]}, "dense": {"n_mid": m["dense_mid"]}}
    kw["dloop"] = kw["dloop_h"] = {"mid_hidden": m["dloop_hidden"]}
    return {name: _make(args, name, **kw.get(name, {})) for name in args.models.split(",")}  # lm-* specs too


@torch.no_grad()
def monitor(m: LoopedMoELM, x: torch.Tensor, loops: int | None = None) -> dict:
    was = m.training
    m.eval()
    _, _, _, st = m(x[:, :-1], loops=loops, collect=True)
    for moe in m.moes():
        moe.loads = {}
    m.train(was)
    out: dict = {"resid_rms": [round(v, 3) for v in st["resid_rms"]]}
    if st.get("topk"):
        n_mid = len(m.mids)
        out["routing_overlap"] = [round(v, 3) for v in routing_overlap(st["topk"], n_mid)]
        out["max_expert_share_per_loop"] = [round(max(ld), 3) for ld in st["load"][::n_mid]]
        out["min_expert_share_per_loop"] = [round(min(ld), 3) for ld in st["load"][::n_mid]]
    if st.get("s_abs"):
        out["s_abs"] = [round(v, 4) for v in st["s_abs"]]
        out["s_saturated"] = [round(v, 4) for v in st["s_sat"]]
    return out


def train_fn(models, args, fab):
    mt_ = matched(args)
    if args.bytes_per_param > 0:
        args.steps = math.ceil(args.bytes_per_param * mt_["target_params"] / (args.batch * args.seq))
    steps = args.steps
    a_end, b_end = (round(float(f) * steps) for f in args.stages.split(","))
    out: dict = {}
    for name, m in models.items():
        src = CorpusBytes("train", args.seed, args.corpus)
        probe = CorpusBytes("test", 123, args.corpus).sample(4, args.seq)
        g = torch.Generator().manual_seed(args.seed + 17)
        hyper_mult = args.hyper2_lr if name in V2 else args.hyper_lr

        def make_opt(mod, hyper_mult=hyper_mult):
            hyp = [p for n, p in mod.named_parameters() if ".hyp" in n]
            base = [p for n, p in mod.named_parameters() if ".hyp" not in n]
            groups = [{"params": base, "lr": args.lr, "mult": 1.0}]
            if hyp:
                groups.append({"params": hyp, "lr": args.lr * hyper_mult, "mult": hyper_mult})
            o = torch.optim.AdamW(groups, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
            return fab.setup(mod, o)

        hyp = [p for n, p in m.named_parameters() if ".hyp" in n]
        tie_src = _tie_source(args) if name == "lmoe2_h" else None
        cur = tie_src if tie_src is not None else m
        wrapped, opt = make_opt(cur)
        n_warm, losses, mon = max(1, int(0.05 * steps)), [], []
        has_hyper = bool(hyp)
        with Meter() as mt:
            for step in range(steps):
                f = (
                    (step + 1) / n_warm
                    if step < n_warm
                    else 0.1 + 0.45 * (1 + math.cos(math.pi * (step - n_warm) / max(1, steps - n_warm)))
                )
                frozen = False
                if tie_src is not None and step == a_end:  # stage A done: tie the plain MoE into the loop
                    tie_into_loop(tie_src, m)
                    cur, tie_src = m, None
                    wrapped, opt = make_opt(m)
                if name.startswith("lm-"):
                    c = parse_spec(name)
                    if c["mode"] == "fixed":
                        loops, bptt = c["L"], None
                    else:
                        loops, bptt = int(torch.randint(1, c["L"] + 1, (1,), generator=g)), args.bptt
                elif name == "lmoe2_h":
                    loops = 1 if step < a_end else int(torch.randint(1, args.loops + 1, (1,), generator=g))
                    bptt = args.bptt
                elif name in STAGED:
                    stage = "A" if step < a_end else "B" if step < b_end else "C"
                    m.hyper_on = has_hyper and stage == "C"
                    frozen = has_hyper and stage == "C" and step < b_end + round(args.freeze * steps)
                    loops = 1 if stage == "A" else int(torch.randint(1, args.loops + 1, (1,), generator=g))
                    bptt = args.bptt
                elif name == "lmoe_cold" or (name in LOOPED and m.recipe):
                    loops, bptt = int(torch.randint(1, args.loops + 1, (1,), generator=g)), args.bptt
                elif name == "lmoe_naive":
                    loops, bptt = args.loops, None
                else:
                    loops, bptt = None, None
                for grp in opt.param_groups:
                    grp["lr"] = 0.0 if (frozen and grp["mult"] == 1.0) else args.lr * f * grp["mult"]
                x = fab.to_device(src.sample(args.batch, args.seq))
                div = args.div_weight if name == "lmoe2_div" else 0.0
                loss, info = cur.loss(x, loops=loops, bptt=bptt, z_weight=args.z_weight, div_weight=div)
                opt.zero_grad(set_to_none=True)
                fab.backward(loss)
                fab.clip_gradients(wrapped, opt, max_norm=1.0)
                opt.step()
                for moe in cur.moes():
                    moe.update_bias(args.bias_gamma)
                losses.append(info["ce"])
                if (step + 1) % max(1, steps // 10) == 0 or step == steps - 1:
                    mon.append({"step": step + 1, **monitor(cur, probe)})
                    print(name, step + 1, f"ce {sum(losses[-50:]) / len(losses[-50:]):.3f}", mon[-1], flush=True)
        m.hyper_on = has_hyper
        span = max(1, len(losses) // 10)
        out[name] = {
            "steps": steps,
            "stage_ends": [a_end, b_end] if name in STAGED else None,
            "ce_curve": [sum(losses[i * span : (i + 1) * span]) / span for i in range(10)],
            "monitor": mon,
            **mt.as_dict(),
            "params": _params(m),
            "train_bytes": steps * args.batch * args.seq,
            "bytes_per_param": steps * args.batch * args.seq / _params(m),
        }
    return out, {"matched": mt_}


@torch.no_grad()
def bpb(m: LoopedMoELM, batches, loops: int | None = None) -> float:
    tot = 0.0
    for x in batches:
        logits, _, _, _ = m(x[:, :-1], loops=loops)
        tot += nn.functional.cross_entropy(logits.flatten(0, 1), x[:, 1:].flatten()).item()
    for moe in m.moes():
        moe.loads = {}
    return tot / len(batches) / math.log(2)


def test_fn(models, args):
    src = CorpusBytes("test", 999, args.corpus)
    ev = [src.sample(args.batch, args.seq) for _ in range(args.eval_batches)]
    out: dict = {}
    for name, m in models.items():
        m.eval()
        res: dict = {"bpb": bpb(m, ev), "params": _params(m)}
        if m.max_loops > 1:
            res["bpb_by_test_loops"] = {n: bpb(m, ev, n) for n in (int(v) for v in args.test_loops.split(","))}
            res["monitor_at_test_loops_max"] = monitor(m, ev[0], max(res["bpb_by_test_loops"]))
            if m.hyper_on:
                m.hyper_on = False
                res["bpb_hyper_off"] = bpb(m, ev)
                m.hyper_on = True
        res["monitor"] = monitor(m, ev[0])
        out[name] = res
    return out


@torch.no_grad()
def _decode(m, prompt, n, loops):
    """Decode-only ms/byte (prefill excluded) and prefill bytes/s, batch 1."""
    m(prompt[:, :32], loops=loops)  # warm up
    t, c = time.perf_counter(), time.process_time()
    logits, states, _, _ = m(prompt, loops=loops)
    pre = time.perf_counter() - t
    tok = logits[:, -1:].argmax(-1)
    t, c = time.perf_counter(), time.process_time()
    for _ in range(n):
        logits, states, _, _ = m(tok, states, loops=loops)
        tok = logits[:, -1:].argmax(-1)
    for moe in m.moes():
        moe.loads = {}
    flat = [states[0], *(t for loop in states[1] for t in loop), states[2]]
    return {
        "decode_state_bytes": sum(t.numel() * t.element_size() for t in flat if t is not None),
        "prefill_bytes_per_s": prompt.shape[1] / pre,
        "decode_ms_per_byte": (time.perf_counter() - t) / n * 1e3,
        "decode_cpu_ms_per_byte": (time.process_time() - c) / n * 1e3,
    }


def infer_fn(models, args):
    prompt = CorpusBytes("test", 7, args.corpus).sample(1, args.prompt)[:, : args.prompt]
    out: dict = {"threads": torch.get_num_threads()}
    for name, m in models.items():
        m.eval()
        with Meter() as mt:
            res: dict = {"params": _params(m), "fp16_bytes": 2 * _params(m), "int8_bytes_approx": _params(m)}
            for r in [int(v) for v in args.decode_loops.split(",")] if m.max_loops > 1 else [1]:
                res[f"loops_{r}"] = {
                    **_decode(m, prompt, args.gen, r),
                    "active_weights_per_byte": m.active_params_per_byte(r),
                }
            gen, _ = m.generate(prompt, 60, loops=m.max_loops)
            res["sample"] = bytes(gen[0, args.prompt :].tolist()).decode(errors="replace")
        out[name] = {**res, **mt.as_dict()}
    return out


EXAMPLE = Example(
    "20_looped_moe_hyper",
    __doc__ or "",
    add_args,
    build,
    train_fn,
    test_fn,
    infer_fn,
    runtime_args=("gen", "prompt", "test_loops", "decode_loops", "eval_batches"),
)

if __name__ == "__main__":
    run(EXAMPLE)
