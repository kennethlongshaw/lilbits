"""Multi-pass prompt reading for recurrent byte LMs: read the prompt N times, carrying the state, then continue.

After Arora et al., "Just read twice: closing the recall gap for recurrent language models" (2024,
arXiv:2407.05483). A recurrent model has to decide what to keep in its fixed-size state the moment it reads a byte,
before it knows what will be asked. Reading the prompt again with the state from the first read lets it store
things on pass 2 knowing everything that comes later. This is the recurrent analog of example 16's sleep (a
transformer that re-reads each window into its KV cache), and it costs prompt bytes only: decode is unchanged and
the state stays the same size.

    stream (N passes)   prompt SEP prompt SEP ... prompt continuation        (N - 1 extra copies, SEP = 0x1E)

    models      hnet    the flagship's BEST_HNET (enc 1x64, main 4x96, dec 3x64; examples/flagship_edge_lm.py)
                plain   plain GDN d64 x 8 (the flagship table's same-bpb baseline)
    data        lilbits.corpus (~10 MB, or --corpus fineweb_edu / wiki40b: ~100 MB) with 25% of steps on example
                16's few-shot key -> value maps (8 keys)
    train       --passes 1: plain next-byte LM.
                --passes N > 1: each row is cut at a random p in [S/4, 3S/4]; the model reads x[:p] N - 1 times
                (SEP after each), then the whole row x. Loss on pass 1 (x[1..p-1], first sight) and on the final
                pass after the prompt (x[p..S], predicted after N reads): every byte of the row is a target exactly
                once, as in a plain LM, and the re-read prompt is never a copy target. 20 bytes / param, counting
                unique row bytes (repeats are compute, not data).
    eval        any checkpoint, reading the prompt 1, 2, 3 times (inference-only repetition on --passes 1 models):
                - bpb64: the flagship's held-out bpb (64 x 8 x 256, one pass)
                - continuation bpb: the same rows, prompt = first 192 bytes, score the last 64 after N reads
                - few-shot recall: prompts of 16 / 32 / 64 / 128 map bytes then 64 query bytes; accuracy on each
                  key's first query, bucketed by how often the prompt showed that key (0 shots = chance, 1/26);
                  also example 16's in-sequence accuracy by shots (one pass)
    engine      export W8A8, continuation bpb and few-shot recall through the Rust engine, and prefill cost of an
                N-pass read of a 512-byte prompt (one thread)

    uv run python examples/19_multipass_prompt.py train runs/19/hnet_p1.pt --arch hnet --passes 1
    uv run python examples/19_multipass_prompt.py train runs/19/hnet_p2.pt --arch hnet --passes 2
    uv run python examples/19_multipass_prompt.py train runs/19/plain_p2.pt --arch plain --passes 2
    uv run python examples/19_multipass_prompt.py eval runs/19/*.pt runs/flagship/best_hnet_o64m96d3.pt
    uv run python examples/19_multipass_prompt.py engine runs/19/*.pt
    uv run python examples/19_multipass_prompt.py table runs/19/*.pt runs/flagship/best_hnet_o64m96d3.pt

Training resumes from the checkpoint if it exists (batches depend only on seed and step).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flagship_edge_lm as fl

from lilbits.corpus import CorpusBytes
from lilbits.data import FewShotMapSource
from lilbits.measure import Meter
from lilbits.mixers.recurrent import ShortConv

SEP = 0x1E  # ASCII record separator: marks the end of one read of the prompt; never in the corpus
CONT = 64  # continuation bytes scored after the prompt
PROMPTS = (16, 32, 64, 128)  # few-shot prompt lengths (bytes of map examples before the query)
MAX_SHOTS = 6
PASSES_EVAL = (1, 2, 3)

PLAIN = {"arch": "plain", "d": 64, "layers": 8, "heads": 4}  # the flagship table's same-bpb plain GDN


def build(cfg: dict) -> torch.nn.Module:
    """fl.build, then (cfg["conv_size"] > 1) a causal short conv of that width on every GDN block's q / k / v, as in
    the models of the JRT paper. conv_size 1 is a per-channel scale; the Rust engine runs
    both (conv > 1 keeps the q/k/v history in its state)."""
    model = fl.build(cfg)
    c = cfg.get("conv_size", 1)
    if c > 1:
        for mod in model.modules():
            if isinstance(mod, ShortConv):
                ch = mod.conv.in_channels
                torch.manual_seed(cfg["seed"] + ch)
                new = ShortConv(ch, c)
                mod.kernel, mod.conv = new.kernel, new.conv
    return model


def load(path: str):
    ck = torch.load(path, weights_only=False)
    m = build(ck["cfg"])
    m.load_state_dict(ck["state"])
    return m.eval(), ck


def logits_of(model, x: torch.Tensor) -> torch.Tensor:
    out = model(x)
    return out[0]


def multipass(x: torch.Tensor, p: int, n: int, sep: int = SEP) -> torch.Tensor:
    """(B, L) rows -> (B, (n - 1)(p + 1) + L): x[:, :p] then SEP, n - 1 times, then the whole row."""
    if n <= 1:
        return x
    s = torch.full((x.shape[0], 1), sep, dtype=x.dtype)
    return torch.cat([x[:, :p], s] * (n - 1) + [x], 1)


def multipass_loss(model, x: torch.Tensor, p: int, n: int) -> torch.Tensor:
    """x: (B, S + 1). n = 1: plain CE. n > 1: CE on pass 1's prompt targets (x[1..p-1]) and on the final pass's
    targets after the prompt (x[p..S])."""
    if n <= 1:
        return F.cross_entropy(logits_of(model, x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
    st = multipass(x, p, n)
    lg = logits_of(model, st[:, :-1])
    off = (n - 1) * (p + 1)
    pos = torch.cat([torch.arange(0, p - 1), torch.arange(off + p - 1, st.shape[1] - 1)])  # predicting positions
    return F.cross_entropy(lg[:, pos].flatten(0, 1), st[:, pos + 1].flatten())


def cmd_train(a) -> None:
    path = Path(a.ckpt)
    torch.set_num_threads(a.threads)
    if path.exists():
        ck = torch.load(path, weights_only=False)
        cfg = ck["cfg"]
        print(f"resuming {path} at step {ck['step']}/{cfg['steps']}")
    else:
        base = {"hnet": fl.BEST_HNET, "plain": {**fl.BEST_HNET, **PLAIN}, "flagship": {**fl.BEST_HNET, **fl.BEST}}
        cfg = dict(base[a.arch])
        cfg.pop("fmt")
        cfg.update(heads_outer=cfg["heads"], heads_main=cfg["heads"], seed=a.seed, passes=a.passes,
                   fewshot_frac=a.fewshot_frac, keys=a.keys, corpus=a.corpus, conv_size=a.conv_size)  # fmt: skip
        ck = None
    torch.manual_seed(cfg["seed"])
    model = build(cfg)
    n_params = fl.params(model)
    if ck is None:
        cfg["steps"] = a.steps or math.ceil(cfg["bytes_per_param"] * n_params / (cfg["batch"] * cfg["seq"]))
        cfg["train_bytes"] = cfg["steps"] * cfg["batch"] * cfg["seq"]
    mb, bpp = cfg["train_bytes"] / 1e6, cfg["train_bytes"] / n_params
    print(f"{fl.describe(cfg)}, passes {cfg['passes']}: {n_params:,} params, {cfg['steps']} steps = {mb:.1f} MB, "
          f"{bpp:.1f} bytes / param", flush=True)  # fmt: skip
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.95), weight_decay=cfg["wd"])
    step, log = 0, []
    if ck is not None:
        model.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        step, log = ck["step"], ck["log"]
    corpus = cfg.get("corpus", "mixed")
    text, fewshot = (
        CorpusBytes("train", seed=cfg["seed"], source=corpus),
        FewShotMapSource(cfg["keys"], seed=cfg["seed"]),
    )
    cut = torch.Generator()
    ev = fl.held_out(corpus)[:8]
    S, f, n = cfg["seq"], cfg["fewshot_frac"], cfg["passes"]

    def save(final: bool = False) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        state = {"cfg": cfg, "state": model.state_dict(), "step": step, "log": log}
        if not final:
            state["opt"] = opt.state_dict()
        torch.save(state, tmp)
        tmp.replace(path)

    model.train()
    t0, losses, stream = time.perf_counter(), [], 0
    with Meter() as mt:
        while step < cfg["steps"]:
            seed = cfg["seed"] * 1_000_003 + step  # batch depends only on (seed, step): resumable
            if int((step + 1) * f) > int(step * f):  # example 16's deterministic interleave
                fewshot._g.manual_seed(seed)
                x = fewshot.sample(cfg["batch"], S)[0]
            else:
                text._g.manual_seed(seed)
                x = text.sample(cfg["batch"], S)
            cut.manual_seed(seed)
            p = int(torch.randint(S // 4, 3 * S // 4 + 1, (1,), generator=cut))
            for g in opt.param_groups:
                g["lr"] = fl.lr_at(step, cfg["steps"], cfg["lr"])
            loss = multipass_loss(model, x, p, n)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
            stream += S + (n - 1) * (p + 1)
            step += 1
            if step % a.log_every == 0 or step == cfg["steps"]:
                e, _ = fl.bpb(model, ev)
                model.train()
                dt = time.perf_counter() - t0
                row = {"step": step, "train_bpb": sum(losses) / len(losses) / math.log(2), "eval8_bpb": e,
                       "s_per_step": dt / len(losses), "stream_bytes_per_row": stream / len(losses)}  # fmt: skip
                log.append(row)
                print(json.dumps(row), flush=True)
                t0, losses, stream = time.perf_counter(), [], 0
                save()
    cfg["train_meter"] = mt.as_dict()
    save(final=True)


# ---------------------------------------------------------------------------------------------------------- eval


def fewshot_rows(seed: int = 321, batches: int = 8, batch: int = 16):
    """For each prompt length P: (tokens (R, P + CONT + 1), mask (R, P + CONT) of scored predicting positions,
    prompt shots of each scored item). Scored = value bytes in the query whose key was not yet queried there."""
    src = FewShotMapSource(8, seed=seed)
    out = {}
    for P in PROMPTS:
        toks = torch.cat([src.sample(batch, P + CONT)[0] for _ in range(batches)])
        R, L = toks.shape
        mask = torch.zeros(R, L - 1, dtype=torch.bool)
        shots = torch.full((R, L - 1), -1, dtype=torch.long)
        for r in range(R):
            t = toks[r].tolist()
            seen_q: set[int] = set()
            for j in range(P, L - 1, 2):  # j: key position in the query, value at j + 1 predicted at j
                k = t[j]
                if k not in seen_q:
                    mask[r, j] = True
                    shots[r, j] = t[0:P:2].count(k)
                seen_q.add(k)
        out[P] = (toks, mask, shots)
    return out


def bucket(hits: torch.Tensor, shots: torch.Tensor) -> dict:
    res = {}
    for k in range(MAX_SHOTS + 1):
        sel = (shots == k) if k < MAX_SHOTS else (shots >= k)
        res[f"{k}" if k < MAX_SHOTS else f"{k}+"] = (hits[sel].float().mean().item(), int(sel.sum()))
    return res


def acc_table(per_p: dict) -> dict:
    """{P: (hits, shots)} -> accuracy by prompt shots (all P pooled) and by P."""
    hits = torch.cat([h for h, _ in per_p.values()])
    shots = torch.cat([s for _, s in per_p.values()])
    return {"by_shots": bucket(hits, shots), "by_prompt": {P: h.float().mean().item() for P, (h, _) in per_p.items()},
            "all": hits.float().mean().item()}  # fmt: skip


@torch.no_grad()
def fewshot_eval(predict, rows: dict, n: int, sep: int) -> dict:
    """predict(stream (R, T)) -> argmax predictions (R, T)."""
    per_p = {}
    for P, (toks, mask, shots) in rows.items():
        st = multipass(toks, P, n, sep)
        off = (n - 1) * (P + 1) if n > 1 else 0
        pred = predict(st[:, :-1])[:, off:]
        hit = pred == toks[:, 1:]
        per_p[P] = (hit[mask], shots[mask])
    return acc_table(per_p)


@torch.no_grad()
def cont_bpb(nll_fn, batches, n: int, sep: int) -> float:
    """bits / byte on the last CONT targets of each held-out row after reading its first S - CONT bytes n times."""
    tot, cnt = 0.0, 0
    for x in batches:
        P = x.shape[1] - 1 - CONT
        st = multipass(x, P, n, sep)
        tot += nll_fn(st, CONT)
        cnt += x.shape[0] * CONT
    return tot / cnt / math.log(2)


def torch_nll(model):
    def f(st: torch.Tensor, last: int) -> float:
        lg = logits_of(model, st[:, :-1])[:, -last:]
        return F.cross_entropy(lg.flatten(0, 1), st[:, -last:].flatten(), reduction="sum").item()

    return f


def torch_pred(model):
    return lambda st: logits_of(model, st).argmax(-1)


@torch.no_grad()
def insequence_accuracy(model, batches: int = 8) -> dict:
    """Example 16's metric: one pass over 256-byte map sequences, accuracy on every value byte by earlier shots."""
    src = FewShotMapSource(8, seed=321)
    hits, shots = [], []
    for _ in range(batches):
        x, s = src.sample(16, 256)
        pred = logits_of(model, x[:, :-1]).argmax(-1)
        sel = s[:, 1:] >= 0
        hits.append((pred == x[:, 1:])[sel])
        shots.append(s[:, 1:][sel])
    return bucket(torch.cat(hits), torch.cat(shots))


def cmd_eval(a) -> None:
    torch.set_num_threads(a.threads)
    rows = fewshot_rows()
    for p in a.ckpts:
        m, ck = load(p)
        held = fl.held_out(ck["cfg"].get("corpus", "mixed"))
        t = time.perf_counter()
        res: dict = {"ckpt": p, "params": fl.params(m), "passes_trained": ck["cfg"].get("passes", 1)}
        res["bpb64"] = fl.bpb(m, held)[0]
        res["insequence_by_shots"] = insequence_accuracy(m)
        for sep in a.seps:
            for n in PASSES_EVAL:
                key = f"N={n}" + ("" if sep == SEP else f",sep={sep}")
                if n == 1 and sep != SEP:
                    continue
                res[key] = {"cont_bpb": cont_bpb(torch_nll(m), held, n, sep),
                            "fewshot": fewshot_eval(torch_pred(m), rows, n, sep)}  # fmt: skip
                print(p, key, json.dumps({"cont_bpb": res[key]["cont_bpb"],
                                          "fewshot_all": res[key]["fewshot"]["all"]}), flush=True)  # fmt: skip
        res["eval_s"] = time.perf_counter() - t
        Path(p).with_suffix(".mp.json").write_text(json.dumps(res, indent=1))


def engine_nll(lm):
    def f(st: torch.Tensor, last: int) -> float:
        nll = 0.0
        for row in st.numpy():
            lm.reset()
            lg = lm.logits_all(row[:-1])[-last:].astype(np.float64)
            lg -= lg.max(1, keepdims=True)
            lp = lg - np.log(np.exp(lg).sum(1, keepdims=True))
            nll -= lp[np.arange(last), row[-last:]].sum()
        return float(nll)

    return f


def engine_pred(lm):
    def f(st: torch.Tensor) -> torch.Tensor:
        out = []
        for row in st.numpy():
            lm.reset()
            out.append(lm.logits_all(row).argmax(1))
        return torch.from_numpy(np.stack(out)).long()

    return f


def cmd_engine(a) -> None:
    """W8A8 bundle, engine continuation bpb / few-shot recall by N, and the prefill cost of reading a prompt N times."""
    from lilbits.inference import bundle, fused, fused_hnet

    rows = fewshot_rows()
    prompt = np.frombuffer(CorpusBytes("test", seed=7).sample(1, 511)[0].numpy().astype(np.uint8).tobytes(),
                           np.uint8).astype(np.int32)  # fmt: skip
    for p in a.ckpts:
        m, ck = load(p)
        cfg = ck["cfg"]
        held = fl.held_out(cfg.get("corpus", "mixed"))
        arrays = fused.export(m, "w8a8") if cfg["arch"] == "plain" else fused_hnet.export(m, "w8a8")
        base = Path(p).with_suffix(".w8a8")
        size = bundle.write(base.with_suffix(".w8a8.lbm"), arrays)
        lm = fl.runtime(arrays, cfg)
        res: dict = {"ckpt": p, "bundle_bytes": size, "state_bytes": getattr(lm, "state_bytes", lambda: None)(),
                     "engine_bpb64": fl.engine_bpb(lm, held)}  # fmt: skip
        pt = torch.from_numpy(prompt.astype(np.int64))[None]
        for n in PASSES_EVAL:
            st = multipass(pt, len(prompt), n)[0].numpy().astype(np.int32)
            times = []
            for _ in range(a.reps):
                lm.reset()
                t = time.perf_counter()
                lm.prefill(st)
                times.append(time.perf_counter() - t)
            res[f"N={n}"] = {
                "cont_bpb": cont_bpb(engine_nll(lm), held, n, SEP),
                "fewshot": fewshot_eval(engine_pred(lm), rows, n, SEP),
                "prefill_ms_512B_prompt": statistics.median(times) * 1e3,
                "stream_bytes": len(st),
            }
            print(p, n, json.dumps({k: v for k, v in res[f"N={n}"].items() if k != "fewshot"}), flush=True)
        res["prefill_bytes_per_s"] = len(prompt) / (res["N=1"]["prefill_ms_512B_prompt"] / 1e3)
        Path(p).with_suffix(".mp_engine.json").write_text(json.dumps(res, indent=1))


def cmd_table(a) -> None:
    def pct(x):
        return f"{100 * x:.0f}%"

    print("| model | passes trained | read N | bpb64 | continuation bpb | recall 0 / 1 / 2 / 4 / 6+ shots | "
          "recall all | engine cont bpb | engine recall all | prefill ms (512 B prompt) |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|---|---|")
    for p in a.ckpts:
        j = Path(p).with_suffix(".mp.json")
        if not j.exists():
            continue
        r = json.loads(j.read_text())
        ej = Path(p).with_suffix(".mp_engine.json")
        e = json.loads(ej.read_text()) if ej.exists() else {}
        ck = torch.load(p, weights_only=False)
        for key in [k for k in r if k.startswith("N=")]:
            fs = r[key]["fewshot"]["by_shots"]
            sh = " / ".join(pct(fs[s][0]) for s in ("0", "1", "2", "4", "6+"))
            ek = e.get(key, {})
            ecb = f"{ek['cont_bpb']:.3f}" if ek else ""
            era = pct(ek["fewshot"]["all"]) if ek else ""
            epf = f"{ek['prefill_ms_512B_prompt']:.2f}" if ek else ""
            print(
                f"| {fl.describe(ck['cfg'])}, conv {ck['cfg'].get('conv_size', 1)} | {r['passes_trained']} | {key} | "
                f"{r['bpb64']:.3f} | "
                f"{r[key]['cont_bpb']:.3f} | {sh} | {pct(r[key]['fewshot']['all'])} | {ecb} | {era} | {epf} |"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("ckpt")
    t.add_argument("--arch", choices=["hnet", "plain", "flagship"], default="hnet",
                   help="hnet: BEST_HNET; plain: GDN d64 x 8; flagship: BEST (give its --conv-size)")  # fmt: skip
    t.add_argument("--passes", type=int, default=2, help="prompt reads per training row (1 = plain LM)")
    t.add_argument("--fewshot-frac", type=float, default=0.25)
    t.add_argument("--keys", type=int, default=8)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--corpus", default="mixed", help="mixed (~10 MB) | fineweb_edu | wiki40b (~100 MB each)")
    t.add_argument("--conv-size", type=int, default=1, help="GDN q/k/v short conv width (1 = flagship, no conv)")
    t.add_argument("--threads", type=int, default=1)
    t.add_argument("--log-every", type=int, default=250)
    t.add_argument("--steps", type=int, default=0, help="override the 20 bytes / param budget (smoke runs)")
    e = sub.add_parser("eval")
    e.add_argument("ckpts", nargs="+")
    e.add_argument("--threads", type=int, default=1)
    e.add_argument("--seps", type=int, nargs="+", default=[SEP], help="separator bytes to try (10 = newline)")
    g = sub.add_parser("engine")
    g.add_argument("ckpts", nargs="+")
    g.add_argument("--reps", type=int, default=21)
    tb = sub.add_parser("table")
    tb.add_argument("ckpts", nargs="+")
    a = ap.parse_args()
    {"train": cmd_train, "eval": cmd_eval, "engine": cmd_engine, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    main()
