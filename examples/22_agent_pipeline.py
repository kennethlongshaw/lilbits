"""End-to-end micro pipeline for training a tool-using LLM agent the modern way, on one GPU, served on one CPU core.

    stage 1  pretrain   next-byte prediction on 80% WikiText-103 + 20% world prose (lilbits.agent_world.prose_corpus:
                        the four logic tasks' rules and problem setups, no questions or answers)
    stage 2  midtrain   long-context, variable-length continued pretraining on the same data: windows of 512-4,096
                        bytes (stage 1: 128-1,024); bits per byte by position out to 8 KB
    stage 3a sft --kind general   instruct + general tool calls: requests about a problem's setup answered from the
                        prompt, and requests answered with general tools (count, calc, line); call, read, answer
    stage 3b sft --kind check     SFT on the explicit task tool: `check <witness>` with candidate witnesses, `ok` ->
                        the answer in the user's format, `n broken` -> a new candidate; 20% of 3a's episodes replayed
    stage 4  grpo       the same episodes played on the Rust engine, rewarded by the Reasoning Gym verifier

Every stage draws from one shared world (lilbits.agent_world), so content lines up from prose to environment. Level 3
is never trained on. The plan: https://claude.ai/artifact/Tuw1cGrnPXeiXpZQwW3Uk1

    uv run --extra rg python examples/22_agent_pipeline.py pipeline runs/22      # all four stages + summary (~50 min)
    uv run --extra rg python examples/22_agent_pipeline.py pretrain runs/22/s1.pt
    uv run --extra rg python examples/22_agent_pipeline.py midtrain runs/22/s1.pt runs/22/s2.pt
    uv run --extra rg python examples/22_agent_pipeline.py sft runs/22/s2.pt runs/22/s3a.pt --kind general
    uv run --extra rg python examples/22_agent_pipeline.py sft runs/22/s3a.pt runs/22/s3b.pt --kind check
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("ex20", HERE / "20_wikitext_reasoning_gym.py")
ex20 = importlib.util.module_from_spec(_spec)
sys.modules["ex20"] = ex20
_spec.loader.exec_module(ex20)

from lilbits import agent_world as W  # noqa: E402
from lilbits.corpus import CorpusBytes  # noqa: E402
from lilbits.measure import Meter  # noqa: E402

ARCH = "hnet"
# model sizes: "x2" doubles the 0.74M base in the main network (once per patch), so per-byte cost is unchanged
SIZES = {"base": {}, "x2": {"d_main": 128, "n_main": 6},
         "10m": {"d_outer": 128, "d_main": 320, "n_main": 7, "heads_outer": 4, "heads_main": 5},
         # 2x the 10m by depth (deeper beat wider at 10M on bpb and reasoning): main 14 x 320, the per-byte layers as
         # the 10m (encoder 1 / decoder 3, which reasoned best); ~19.8M params, ~4.0 MMAC / byte
         "20m": {"d_outer": 128, "d_main": 320, "n_main": 14, "heads_outer": 4, "heads_main": 5},
         # 2-stage at the 10m's parameter count: space patches, then a learned H-Net level over them (main 2 + 2
         # blocks at d 320 around it, inner 3 x d 288 once per ~3 patches); 10.07M params, 2.05 MMAC / byte (10m:
         # 10.32M, 2.47), torch only
         "10m_h2": {"d_outer": 128, "d_main": 320, "n_main": 2, "n_main_dec": 2, "heads_outer": 4, "heads_main": 5,
                    "inner_layers": 3, "d_inner": 288, "heads_inner": 6, "inner_ratio": 3.0}}
SIZES["10m_h2_noskip"] = {**SIZES["10m_h2"], "chunk_skip": False}  # no word-level skip around the inner network
# 2-stage fixes, screened at 1,000 steps (all ~10M params, <= 2.14 MMAC / byte vs the 10m's 2.47)
SIZES["10m_h2_r2"] = {**SIZES["10m_h2"], "inner_ratio": 2.0}  # chunks of ~2 words: 2.14 MMAC / byte
SIZES["10m_h2_wide"] = {**SIZES["10m_h2"], "n_main": 1, "n_main_dec": 1, "inner_layers": 4, "d_inner": 352,
                        "heads_inner": 11}  # thin word level, wide inner: 10.65M, 1.78
# space patches (GDN per byte) -> word level + learned chunk level, both Grassmann (per-offset, rank 10; offsets 1-16
# words / chunks back): 9.88M params, 1.62 MMAC / byte of linears, fixed small state above the byte level
SIZES["10m_h2g"] = {"d_outer": 128, "d_main": 256, "n_main": 2, "n_main_dec": 1, "heads_outer": 4, "heads_main": 4,
                    "inner_layers": 4, "d_inner": 384, "heads_inner": 6, "inner_ratio": 3.0,
                    "main_mixer": "grassmann", "inner_mixer": "grassmann"}
# 10m_h2g + 400K params in the byte encoder (GDN, where the context lives): 1 -> 3 blocks; 10.30M, 2.05 MMAC / byte
SIZES["10m_h2g_enc3"] = {**SIZES["10m_h2g"], "n_enc": 3}
SIZES["10m_h2_w256"] = {**SIZES["10m_h2"], "d_main": 256, "heads_main": 4, "n_main": 2, "n_main_dec": 1,
                        "inner_layers": 4, "d_inner": 384, "heads_inner": 6}  # 11.64M, 1.81
# --fast (stages 1-2): bf16 autocast, torch.compile, 256 KB steps; with the `fast` extra (fla-core's fused GDN kernel)
# the 10M model trains at ~1.5 MB/s on an RTX 4090 vs ~0.2 MB/s in fp32 eager with 8 KB steps
FAST = {"bf16": True, "compile": True, "bytes_per_step": 262144, "micro_bytes": 65536}  # 4 x 64 KB micro-batches
S1 = {"bytes_per_param": 100, "prose_frac": 0.2, "prose_per_task_level": 1500, "lr": 3e-3, "wd": 0.01,
      "bytes_per_step": 8192, "windows": (128, 256, 512, 1024), "seed": 0}  # fmt: skip
# stage 2: the same data, long and variable windows, continued from stage 1 at a lower peak lr
S2 = {"steps": 3000, "prose_frac": 0.2, "lr": 1e-3, "wd": 0.01, "bytes_per_step": 16384,
      "windows": (512, 1024, 2048, 4096), "seed": 2}  # fmt: skip
POSITIONS = ((0, 512), (512, 1024), (1024, 2048), (2048, 4096), (4096, 8192))
POSITIONS_LONG = (*POSITIONS, (8192, 16384), (16384, 32768))
# stages 1 + 2 as one run (--length-curriculum): windows 128 B-16 KB; the longest window allowed doubles from 1 KB at
# 40% of the bytes to 16 KB at 85%; each step's rows are at the longest allowed window half the time, else at a
# shorter one drawn uniformly, so short contexts stay in the mix
LENGTH_CURRICULUM = {"windows": (128, 256, 512, 1024, 2048, 4096, 8192, 16384),
                     "length_curriculum": ((0.0, 1024), (0.4, 2048), (0.55, 4096), (0.7, 8192), (0.85, 16384))}


def _bytes(text: str, dev: str) -> torch.Tensor:
    return torch.frombuffer(bytearray(text.encode()), dtype=torch.uint8).to(dev)


@torch.no_grad()
def bpb_on(model, data: torch.Tensor, dev: str, rows: int = 64, length: int = 512, seed: int = 999) -> float:
    g = torch.Generator(device=dev).manual_seed(seed)
    ix = torch.randint(0, len(data) - length - 1, (rows, 1), device=dev, generator=g)
    x = data[ix + torch.arange(length + 1, device=dev)].long()
    model.eval()
    tot = 0.0
    for xb in x.split(16):
        logits = model(xb[:, :-1])[0]
        tot += F.cross_entropy(logits.flatten(0, 1), xb[:, 1:].flatten()).item() * len(xb)
    model.train()
    return tot / rows / math.log(2)


@torch.no_grad()
def bpb_by_position(model, data: torch.Tensor, dev: str, rows: int = 16, seed: int = 998,
                    positions=POSITIONS) -> dict:  # fmt: skip
    """Held-out bits per byte by byte position in windows as long as the last position bucket: does the model still
    use context past its training windows?"""
    g = torch.Generator(device=dev).manual_seed(seed)
    L = positions[-1][1]
    ix = torch.randint(0, len(data) - L - 1, (rows, 1), device=dev, generator=g)
    x = data[ix + torch.arange(L + 1, device=dev)].long()
    model.eval()
    ce = torch.cat([F.cross_entropy(model(xb[:, :-1])[0].transpose(1, 2), xb[:, 1:], reduction="none")
                    for xb in x.split(max(1, 4 * POSITIONS[-1][1] // L))]).mean(0) / math.log(2)  # fmt: skip
    model.train()
    return {f"{lo}-{hi}": ce[lo:hi].mean().item() for lo, hi in positions}


def stage_data(dev: str, tools: bool = False) -> dict:
    t = time.perf_counter()
    d = {"wiki": CorpusBytes("train", source=ex20.CORPUS).data.to(dev),
         "prose": _bytes(W.prose_corpus(S1["prose_per_task_level"]), dev),
         "wiki_test": CorpusBytes("test", source=ex20.CORPUS).data.to(dev),
         # held-out world prose: the setups of the test problems (never trained on), levels 0-3, grouped by task
         "prose_test": _bytes("\n\n".join(W.prose(p) for lv in range(4) for p in W.test_set(lv)), dev)}  # fmt: skip
    if tools:  # NousResearch/hermes-function-calling-v1 in chat bytes (lilbits.tool_corpus)
        from lilbits import tool_corpus

        tr, te = tool_corpus.splits()
        d["tools"], d["tools_test"] = _bytes(tr, dev), _bytes(te, dev)
    d["data_s"] = time.perf_counter() - t
    return d


class MultiOpt:
    """Several optimizers stepped as one; param_groups spans all (the lr schedule sets every group)."""

    def __init__(self, *opts):
        self.opts = opts
        self.param_groups = [g for o in opts for g in o.param_groups]

    def zero_grad(self, set_to_none: bool = True):
        for o in self.opts:
            o.zero_grad(set_to_none=set_to_none)

    def step(self):
        for o in self.opts:
            o.step()


def make_opt(model, hp: dict):
    """AdamW, or with hp optim "muon_ds" lilbits' DeepSeek-V4 Muon (RMS-matched to AdamW, so the same lr) for the
    2D weight matrices of the blocks and projections (q k v o, SwiGLU, up / down / residual) and AdamW for the rest
    (byte embedding / tied head, norms, GDN a / b gate rows, decay params, convs)."""
    if hp.get("optim", "adamw") == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=hp["lr"], betas=(0.9, 0.95), weight_decay=hp["wd"], fused=True)
    from lilbits.training.optim import DeepSeekMuon

    # the thought recurrence (think_proj) and the halt head stay on AdamW: full-size Muon steps on a fresh matrix that
    # is applied up to K times in a row destabilize SFT (small test: loss 5.5 vs 1.2 after 60 steps)
    # product-key memory values (pk.values) are lookups too: AdamW
    mu = [q for n, q in model.named_parameters()
          if q.dim() == 2 and n.split(".")[-2] not in ("embed", "a", "b", "e1", "e2", "values") and not n.startswith("ngram.d")
          and not n.startswith(("think_proj", "halt"))]  # n-gram tables (ngram.e1 / e2) are lookups: AdamW
    ids = {id(q) for q in mu}
    pk, mc = getattr(model, "pk", None), getattr(model, "cfg", None)
    special = [] if pk is None else [(q, getattr(mc, f, 1.0)) for q, f in ((pk.values.weight, "pk_vlr"), (pk.keys, "pk_klr"))
                                     if getattr(mc, f, 1.0) != 1.0]
    ids |= {id(q) for q, _ in special}
    rest = [q for q in model.parameters() if id(q) not in ids]
    groups = [{"params": rest}] + [{"params": [q], "lr_mult": m, "weight_decay": 0.0} for q, m in special]
    return MultiOpt(DeepSeekMuon(mu, lr=hp["lr"], weight_decay=hp.get("muon_wd", hp["wd"]), compile_ns=bool(hp.get("compile")),
                                 cuda_graph=bool(hp.get("compile"))),
                    torch.optim.AdamW(groups, lr=hp["lr"], betas=(0.9, 0.95), weight_decay=hp["wd"], fused=True))


def opt_cost(opt) -> dict:
    """Optimizer state memory (MiB) and, for Muon, Newton-Schulz FLOPs per step (per matrix, short side m, long n:
    each iteration X X^T 2m^2n, A A 2m^3, B X 2m^2n); the step time is sampled per log row (opt_ms)."""
    opts = opt.opts if isinstance(opt, MultiOpt) else (opt,)
    state = sum(t.numel() * t.element_size() for o in opts for st in o.state.values() for t in st.values()
                if torch.is_tensor(t))  # fmt: skip
    ns = 0
    for o in opts:
        if type(o).__name__ == "DeepSeekMuon":
            for grp in o.param_groups:
                its = grp["fast_steps"] + grp["stable_steps"]
                for q in grp["params"]:
                    m, n = sorted(q.shape)
                    ns += its * (4 * m * m * n + 2 * m**3)
    return {"opt_state_mib": state / 2**20, "opt_ns_gflop_per_step": ns / 1e9}


def lm_stage(model, hp: dict, d: dict, steps: int, log_every: int, compile_: bool = False) -> dict:
    """Next-byte training on WikiText + world prose rows (prose_frac), each step's window drawn from hp windows at a
    fixed byte budget per step; cosine lr from hp lr."""
    dev = ex20.device()
    opt = make_opt(model, hp)
    loss_fn = lambda x: ex20.fl.loss_fn(model, x)[0]
    if hp.get("micro_bytes"):  # cap the caching allocator below the card: WSL would spill to host RAM, not OOM
        torch.cuda.set_per_process_memory_fraction(0.75)
    if compile_ or hp.get("compile"):  # one compile per window length x patch bucket (~1 min each)
        torch._dynamo.config.cache_size_limit = max(64, torch._dynamo.config.cache_size_limit)
        torch._dynamo.config.accumulated_cache_size_limit = max(512, torch._dynamo.config.accumulated_cache_size_limit)
        loss_fn = torch.compile(loss_fn, dynamic=False)

    def step_fn(x):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(hp.get("bf16"))):
            return loss_fn(x)
    g = torch.Generator(device=dev).manual_seed(hp["seed"])
    import random as _random

    rl_think = _random.Random(hp["seed"] + 7)
    gl = torch.Generator().manual_seed(hp["seed"] + 1)
    log, losses = [], []
    torch.cuda.reset_peak_memory_stats()
    with Meter() as mt, ex20.GpuPower() as pw:
        t0 = time.perf_counter()
        for step in range(1, steps + 1):
            if "length_curriculum" in hp:  # longest window allowed grows with progress; half the rows at it
                ws, frac = hp["windows"], (step - 1) / steps
                top = max(w for p0, w in hp["length_curriculum"] if frac >= p0)
                allowed = [w for w in ws if w <= top]
                if len(allowed) > 1 and float(torch.rand(1, generator=gl)) >= 0.5:
                    L = allowed[int(torch.randint(len(allowed) - 1, (1,), generator=gl))]
                else:
                    L = allowed[-1]
            else:
                L = hp["windows"][int(torch.randint(len(hp["windows"]), (1,), generator=gl))]
            B = max(1, hp["bytes_per_step"] // L)
            u = torch.rand(B, generator=gl)
            n_p = int((u < hp["prose_frac"]).sum())
            tf = hp.get("tools_frac", 0.0)  # tool-calling conversations (lilbits.tool_corpus), when given
            n_t = int(((u >= hp["prose_frac"]) & (u < hp["prose_frac"] + tf)).sum()) if tf else 0
            rows = []
            for data, n in ((d["prose"], n_p), (d.get("tools"), n_t), (d["wiki"], B - n_p - n_t)):
                if n:
                    ix = torch.randint(0, len(data) - L - 1, (n, 1), device=dev, generator=g)
                    rows.append(data[ix + torch.arange(L + 1, device=dev)])
            x = torch.cat(rows).long()
            for grp in opt.param_groups:
                grp["lr"] = grp.get("lr_mult", 1.0) * (hp["lr_fn"](step - 1, steps) if "lr_fn" in hp
                                                       else ex20.fl.lr_at(step - 1, steps, hp["lr"], hp.get("warmup", 0.05)))
            mb = hp.get("micro_bytes", len(x) * L)
            mb = mb.get(L, min(mb.values())) if isinstance(mb, dict) else mb  # per window length (from `tune mem`)
            k = max(1, len(x) * L // mb)  # gradient accumulation over k micro-batches
            if k > 1:  # mix prose and wiki rows across micro-batches
                x = x[torch.randperm(len(x), device=dev, generator=g)]
            opt.zero_grad(set_to_none=True)
            loss = 0.0
            for xm in x.chunk(k):
                if hp.get("think_pretrain"):  # K thoughts mid-window (after patch n / 2), K drawn per micro-batch
                    model.think_k = rl_think.choice(hp["think_pretrain"])
                    model.think_frac = 0.5
                lm = step_fn(xm) / k
                lm.backward()
                loss = loss + lm.detach()
            if hp.get("aux_fn"):  # an extra loss with its own backward (e.g. example 29's decodability terms)
                hp["aux_fn"](model, x, step)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            timed = step % log_every == 0 or step == steps
            if timed:  # optimizer step time, sampled on log steps only (the syncs would slow every step)
                torch.cuda.synchronize()
                t_opt = time.perf_counter()
            opt.step()
            if timed:
                torch.cuda.synchronize()
                opt_ms = (time.perf_counter() - t_opt) * 1e3
            losses.append(loss.detach())
            if not math.isfinite(float(loss)) and hp.get("stop_on_nan"):
                break
            if timed:
                row = {"step": step, "train_bpb": torch.stack(losses).mean().item() / math.log(2),
                       "s": time.perf_counter() - t0, "opt_ms": round(opt_ms, 2)}  # fmt: skip
                mc = getattr(model, "cfg", None)
                if getattr(mc, "patching", "space") == "learned" or getattr(mc, "inner_layers", 0):
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(hp.get("bf16"))):
                        st = model(xm[:4, :-1])[1]
                    row["bytes_per_patch"] = round(st["bytes_per_patch"], 2)
                    if "patches_per_chunk" in st:
                        row["patches_per_chunk"] = round(st["patches_per_chunk"], 2)
                log.append(row)
                print(json.dumps(row), flush=True)
                losses = []
        torch.cuda.synchronize()
    if hp.get("think_pretrain"):
        model.think_k, model.think_frac = 0, None
    rec = ex20.stage_record(mt, pw, steps * hp["bytes_per_step"], 0.0)
    rec["peak_vram_mib"] = torch.cuda.max_memory_allocated() / 2**20
    rec.update(opt_cost(opt))
    return {**rec, "steps": steps, "log": log}


def lm_eval(model, d: dict, positions=POSITIONS) -> dict:
    dev = ex20.device()
    tools = {"bpb_tools": bpb_on(model, d["tools_test"], dev)} if "tools_test" in d else {}
    return {**tools, "bpb_wikitext": bpb_on(model, d["wiki_test"], dev),
            "bpb_world_prose": bpb_on(model, d["prose_test"], dev),
            "by_position_wikitext": bpb_by_position(model, d["wiki_test"], dev, positions=positions),
            "by_position_world_prose": bpb_by_position(model, d["prose_test"], dev, positions=positions)}  # fmt: skip


def cmd_ngram_build(a) -> dict:
    """Build the exact-key word unigram / bigram tables (lilbits.models.ngram) from the first --max-mb of the WikiText
    train bytes with the model's space rule, and save them for SpaceHNetConfig.ngram_table."""
    from lilbits.models.ngram import build_tables
    from lilbits.models.space_hnet import boundaries

    dev = ex20.device()
    data = CorpusBytes("train", source=ex20.CORPUS).data.to(dev)[: a.max_mb << 20]
    if a.tools:  # + the Hermes tool-calling train split (its test split stays unseen)
        from lilbits import tool_corpus

        tools = _bytes(tool_corpus.splits()[0], dev)
        data = torch.cat([data, data.new_tensor([10]), tools])
    t = time.perf_counter()
    bfn = lambda z: boundaries(z, a.align, a.max_patch)
    t1, t2 = build_tables(data, bfn, a.k1, a.k2, max_bytes=len(data))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"t1": t1, "t2": t2, "align": a.align, "max_patch": a.max_patch}, a.out)
    rec = {"out": a.out, "corpus_mb": round(len(data) / 2**20, 1), "unigrams": len(t1.keys), "bigrams": len(t2.keys),
           "s": round(time.perf_counter() - t, 1),
           "top_unigrams": [k[0].decode(errors="replace") for k in t1.keys[:10]],
           "top_bigrams": [" ".join(w.decode(errors="replace") for w in k) for k in t2.keys[:10]]}
    print(json.dumps(rec), flush=True)
    return rec


def pk_decodable(model, cfg: dict, every: int = 4, render_w: float = 0.1, cycle_w: float = 1.0, n: int = 512):
    """Attach example 29's renderer to a model with a product-key memory and return (model, aux_fn): every `every`
    steps, the renderer's loss on words from the batch and the cycle loss on recently used values."""
    import importlib.util
    import random as _random

    spec = importlib.util.spec_from_file_location("ex29", Path(__file__).with_name("29_decodable_memory.py"))
    ex29 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ex29)
    dev = next(model.parameters()).device
    model.pk_render = torch.nn.Linear(cfg["d_main"], cfg["d_main"]).to(dev)
    rng = _random.Random(1)

    def aux(model, x, step):
        mem = model.moe if model.moe is not None else model.pk
        if step % every or mem.last_ids is None:
            return
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = render_w * ex29.render_loss(model, ex29.words_of(x, rng, 256))
            if model.moe is not None:  # expert outputs on sampled inputs (each input's first-choice expert)
                xs, es = model.moe.last_x[:n], model.moe.last_sel[:n, 0]
                v = torch.cat([model.moe.expert(e, xs[es == e]) for e in es.unique().tolist()]).float()
            else:
                ids = model.pk.last_ids.flatten().unique()
                ids = ids[torch.randperm(len(ids), device=dev)[:n]]
                v = model.pk.values(ids).float()
            with torch.no_grad():
                u = ex29.encode_text(model, [t or b"?" for t in ex29.render(model, v.detach())]).float()
            loss = loss + cycle_w * ((v - u) ** 2).sum(-1).mean() / (u**2).sum(-1).mean()
        loss.backward()

    return model, aux


def encode_text(model, texts: list[bytes]) -> torch.Tensor:
    """Text -> the main input space (example 29): byte encoder over " text ", last state, up-projected. (N, d)."""
    from lilbits.models.space_hnet import _run

    dev = next(model.parameters()).device
    seqs = [b" " + t + b" " for t in texts]
    x = torch.zeros(len(seqs), max(map(len, seqs)), dtype=torch.long, device=dev)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(list(s), device=dev)
    last = torch.tensor([len(s) - 1 for s in seqs], device=dev)
    h, _ = _run(model.encoder, model._embed(x), None)
    return model.up(model.n_up(h[torch.arange(len(seqs), device=dev), last]))


def ngram_refresh(model, every: int = 250):
    """aux_fn for a text-valued n-gram table: at step 1 and every `every` steps, re-encode all entries' next words."""
    ng = getattr(model, "ngram", None) or model._orig_mod.ngram

    def aux(m, x, step):
        if step == 1 or step % every == 0:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                ng.refresh(lambda t: encode_text(m, t))

    return aux


def cmd_pretrain(a) -> dict:
    """Stage 1: WikiText-103 + world prose, windows of 128-1,024 bytes, steps from bytes per parameter."""
    dev = ex20.device()
    cfg = {**ex20.ARCHS[ARCH], **ex20.TRAIN, "corpus": ex20.CORPUS, **SIZES[getattr(a, "size", "base")]}
    if getattr(a, "patching", "space") != "space":  # H-Net's learned chunking (torch only: no engine export)
        cfg["patching"] = a.patching
        if getattr(a, "ratio_weight", 0):
            cfg["ratio_weight"] = a.ratio_weight
    S1 = {**globals()["S1"], **(FAST if getattr(a, "fast", False) else {})}
    if getattr(a, "bytes_per_param", 0):
        S1["bytes_per_param"] = a.bytes_per_param
    if getattr(a, "lr", 0):
        S1["lr"] = a.lr
    if getattr(a, "length_curriculum", False):  # stages 1 + 2 in one run
        S1 = {**S1, **LENGTH_CURRICULUM}
    if getattr(a, "tools_frac", 0):  # rows of tool-calling conversations, taken from the WikiText share
        S1["tools_frac"] = a.tools_frac
    if getattr(a, "optim", "adamw") != "adamw":
        S1["optim"] = a.optim
    if getattr(a, "size", "") == "20m" and S1.get("micro_bytes"):  # twice the main activations: halve the micro-batch
        S1["micro_bytes"] = S1["micro_bytes"] // 2
    if getattr(a, "think_pretrain", None):  # latent thoughts in pretraining: the model has them from the start
        S1["think_pretrain"] = tuple(a.think_pretrain)
        cfg["think"] = True
    if getattr(a, "warmup", 0):
        S1["warmup"] = a.warmup
    if getattr(a, "muon_wd", None) is not None:
        S1["muon_wd"] = a.muon_wd
    for kv in getattr(a, "set", None) or []:  # model config overrides, key=value (value parsed as JSON if it can be)
        k, v = kv.split("=", 1)
        try:
            cfg[k] = json.loads(v)
        except ValueError:
            cfg[k] = v
    torch.manual_seed(S1["seed"])
    model = ex20.build(cfg).to(dev)
    if getattr(a, "pk_decodable", False):  # pk or moe: example 29's renderer + cycle loss keep the memory's values decodable
        model, S1["aux_fn"] = pk_decodable(model, cfg)
    if cfg.get("ngram_text"):  # text-valued n-gram table: re-encode every entry from the current weights
        S1["aux_fn"] = ngram_refresh(model, every=getattr(a, "refresh_every", 250))
    n_params = sum(p.numel() for p in model.parameters())
    d = stage_data(dev, tools=bool(S1.get("tools_frac")))
    steps = a.steps or math.ceil(S1["bytes_per_param"] * n_params / S1["bytes_per_step"])
    print(f"stage 1: {n_params:,} params, {steps} steps x {S1['bytes_per_step']} bytes, world prose "
          f"{len(d['prose']) / 1e6:.1f} MB ({S1['prose_frac']:.0%} of rows), data built in {d['data_s']:.0f} s",
          flush=True)  # fmt: skip
    rec = lm_stage(model, S1, d, steps, a.log_every, a.compile)
    res = lm_eval(model, d, POSITIONS_LONG if "length_curriculum" in S1 else POSITIONS)
    cfg["pretrain"] = {**{k: v for k, v in S1.items() if k != "aux_fn"}, **rec, **res, "data_s": d["data_s"]}
    cfg["eval"] = {"bytes_per_patch": 5.9}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "state": model.state_dict(), "step": steps, "log": rec["log"]}, a.out)
    print(json.dumps({"stage": 1, **res, "wall_s": rec["wall_s"], "gpu_kj": rec["gpu_energy_kj"],
                      "peak_vram_mib": rec["peak_vram_mib"], "opt_state_mib": rec["opt_state_mib"],
                      "opt_ns_gflop_per_step": rec["opt_ns_gflop_per_step"]}), flush=True)  # fmt: skip
    return res


@torch.no_grad()
def cmd_testbpb(a) -> None:
    """Bits per byte on the whole WikiText-103 test split (1.24 MB) in non-overlapping windows (state reset per
    window), bf16: the number to compare models by; lm_eval's samples are 32 KB."""
    dev = ex20.device()
    if a.tools:  # the held-out Hermes function-calling conversations instead
        from lilbits import tool_corpus

        test, name = _bytes(tool_corpus.splits()[1], dev), "Hermes FC test"
    else:
        test, name = CorpusBytes("test", source=ex20.CORPUS).data.to(dev), "WikiText-103 test"
    L = a.window
    for path in a.ckpts:
        model = ex20.load(path)[0].to(dev).eval()
        n, tot, cnt, patches = (len(test) - 1) // L, 0.0, 0, 0.0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, n, 16):
                idx = torch.arange(i, min(i + 16, n), device=dev)[:, None] * L + torch.arange(L + 1, device=dev)
                x = test[idx].long()
                logits, st = model(x[:, :-1])
                tot += F.cross_entropy(logits.float().flatten(0, 1), x[:, 1:].flatten(), reduction="sum").item()
                cnt += x[:, 1:].numel()
                patches += x[:, 1:].numel() / st.get("bytes_per_patch", float("nan"))
        print(f"{path}: {name}, {cnt / 1e6:.2f} MB in {L}-byte windows: {tot / cnt / math.log(2):.3f} bpb, "
              f"{cnt / patches:.2f} bytes / patch", flush=True)  # fmt: skip


def cmd_tune(a) -> None:
    """Two short probes for the --fast stage 1 on --size (like Lightning's Tuner, in this loop):
    mem  for each stage 1 window length, the peak GPU memory of one eager bf16 training micro-batch at 16-512 KB
         (eager is an upper bound for the compiled step); prints the largest that keeps the peak under --budget GB
    lr   learning-rate range test (Smith): --steps steps with lr rising exponentially from 1e-5 to 1e-1, loss per
         step; suggests the lr of steepest loss descent and the lr at minimum loss / 10"""
    dev = ex20.device()
    cfg = {**ex20.ARCHS[ARCH], **ex20.TRAIN, "corpus": ex20.CORPUS, **SIZES[a.size]}
    torch.manual_seed(S1["seed"])
    model = ex20.build(cfg).to(dev)
    d = stage_data(dev)
    torch.cuda.set_per_process_memory_fraction(0.75)
    if a.what == "mem":
        best = {}
        for L in a.windows or S1["windows"]:
            for kb in (16, 32, 64, 128, 256, 512):
                if kb * 1024 < L:
                    continue
                B = kb * 1024 // L
                ix = torch.randint(0, len(d["wiki"]) - L - 1, (B, 1), device=dev)
                x = d["wiki"][ix + torch.arange(L + 1, device=dev)].long()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                try:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = ex20.fl.loss_fn(model, x)[0]
                    loss.backward()
                    torch.cuda.synchronize()
                    peak = torch.cuda.max_memory_allocated() / 2**30
                except torch.OutOfMemoryError:
                    peak = float("inf")
                model.zero_grad(set_to_none=True)
                print(f"window {L}: {kb} KB micro-batch ({B} rows) peak {peak:.1f} GB", flush=True)
                if peak <= a.budget:
                    best[L] = kb * 1024
                else:
                    break
        print(json.dumps({"micro_bytes": best}), flush=True)
        return
    lo, hi, n = 1e-5, 1e-1, a.steps
    hp = {**S1, **FAST, "lr_fn": lambda i, _: lo * (hi / lo) ** (i / max(1, n - 1)), "stop_on_nan": True}
    if a.micro_kb:
        hp["micro_bytes"] = a.micro_kb * 1024
    rec = lm_stage(model, hp, d, n, 1)
    lrs = [hp["lr_fn"](r["step"] - 1, n) for r in rec["log"]]
    ls = [r["train_bpb"] for r in rec["log"]]
    sm, e = [], None
    for v in ls:  # exponential smoothing, as Lightning's lr_find
        e = v if e is None else 0.95 * e + 0.05 * v
        sm.append(e)
    ok = [i for i, v in enumerate(sm) if math.isfinite(v)]
    i_min = min(ok, key=lambda i: sm[i])
    grads = [(sm[i + 1] - sm[i - 1]) / (math.log(lrs[i + 1]) - math.log(lrs[i - 1])) for i in ok[1:-1] if i < i_min]
    i_steep = ok[1:][min(range(len(grads)), key=lambda j: grads[j])] if grads else i_min
    out = {"lr_steepest": lrs[i_steep], "lr_min_loss": lrs[i_min], "lr_min_over_10": lrs[i_min] / 10,
           "curve": [(round(lr, 7), round(v, 4)) for lr, v in zip(lrs, sm, strict=True)][:: max(1, n // 40)]}
    print(json.dumps(out), flush=True)


def cmd_midtrain(a) -> dict:
    """Stage 2: long-context, variable-length continued pretraining from stage 1 on the same data (windows
    512-4,096 bytes); bits per byte by position out to 8 KB, before and after."""
    dev = ex20.device()
    model, ck = ex20.load(a.src)
    cfg = ck["cfg"]
    model = model.to(dev).train()
    d = stage_data(dev)
    before = lm_eval(model, d)
    hp = {**S2, "steps": a.steps or S2["steps"]}
    if getattr(a, "fast", False):  # same bytes as the default stage 2 unless --mbytes, in 256 KB steps
        hp = {**hp, **FAST, "lr": ck["cfg"]["pretrain"]["lr"] / 3}
        hp["steps"] = a.steps or math.ceil((a.mbytes or S2["steps"] * S2["bytes_per_step"] / 1e6) * 1e6
                                           / hp["bytes_per_step"])  # fmt: skip
    print(f"stage 2 from {a.src}: {hp['steps']} steps x {hp['bytes_per_step']} bytes, windows {hp['windows']}",
          flush=True)  # fmt: skip
    rec = lm_stage(model, hp, d, hp["steps"], a.log_every, False)
    after = lm_eval(model, d)
    cfg = {**cfg, "midtrain": {**hp, **rec, "before": before, **after}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "state": model.state_dict(), "step": hp["steps"], "log": rec["log"]}, a.out)
    print(json.dumps({"stage": 2, "wall_s": rec["wall_s"], "gpu_kj": rec["gpu_energy_kj"],
                      "peak_vram_mib": rec["peak_vram_mib"]}), flush=True)  # fmt: skip
    for k in ("wikitext", "world_prose"):
        print(f"bits per byte by position, {k}: " + ", ".join(
            f"{pos} {before['by_position_' + k][pos]:.3f} -> {after['by_position_' + k][pos]:.3f}"
            for pos in before["by_position_" + k]), flush=True)  # fmt: skip
    return after


# --- stage 3: instruct SFT on agent episodes with worked solutions -------------------------------------------------


def pack(pairs: list[tuple[bytes, list[bool]]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """[(bytes, trained mask)] -> right-padded bytes (N, T), target mask (N, T - 1), lengths (N,)."""
    T = max(len(b) for b, _ in pairs)
    x = torch.zeros(len(pairs), T, dtype=torch.uint8)
    m = torch.zeros(len(pairs), T - 1, dtype=torch.bool)
    for i, (b, mk) in enumerate(pairs):
        x[i, : len(b)] = torch.frombuffer(bytearray(b), dtype=torch.uint8)
        m[i, : len(b) - 1] = torch.tensor(mk[1:], dtype=torch.bool)  # target t+1 is trained when its byte is
    return x, m, torch.tensor([len(b) for b, _ in pairs])


def train_levels(model, cfg: dict, levels: list[list[tuple[bytes, list[bool]]]], hp: dict, replay, log_every: int,
                 tag: str) -> dict:  # fmt: skip
    """Masked next-byte training over difficulty levels with the smooth curriculum (one level per batch; the
    frontier mixes level floor(p) and the next by the fraction of p, 30% of batches replay easier levels; p rises
    while the frontier loss is below the gate, and is pushed to reach the top by 75% of the steps), plus `replay`
    rows of stage 1 text with full loss in every batch. Batches are capped at max_bytes of padded bytes."""
    import random

    dev = ex20.device()
    data = []
    for pairs in levels:
        x, m, ln = pack([q[:2] for q in pairs])
        data.append((x.to(dev), m.to(dev), ln.to(dev), [q[2] if len(q) > 2 else None for q in pairs]))
    opt = make_opt(model, hp)  # AdamW, or Muon with hp optim "muon_ds"
    g = torch.Generator(device=dev).manual_seed(hp["seed"])
    rl = random.Random(hp["seed"])
    top, prog, ema, log, losses, progress = len(levels) - 1, 0.0, None, [], [], []
    torch.cuda.reset_peak_memory_stats()
    with Meter() as mt, ex20.GpuPower() as pw:
        t0 = time.perf_counter()
        for step in range(1, hp["steps"] + 1):
            k = int(prog)
            if k > 0 and rl.random() < 0.3:
                lv = rl.randrange(k)
            else:
                lv = k + 1 if k < top and rl.random() < prog - k else k
            X, M, ln, EX = data[lv]
            idx = torch.randint(0, len(X), (hp["rows"],), device=dev, generator=g)
            T = min(X.shape[1], max(128, 1 << (int(ln[idx].max()) - 1).bit_length()))
            idx = idx[: max(4, min(len(idx), hp["max_bytes"] // T))]
            x, m = X[idx, :T].long(), M[idx, : T - 1]
            n_text = 0
            if replay is not None and hp["replay"]:
                n_text = max(1, round(hp["replay"] * len(idx)))
                corpus = replay[int(rl.random() < 0.5)]
                ix = torch.randint(0, len(corpus) - T, (n_text, 1), device=dev, generator=g)
                x = torch.cat([x, corpus[ix + torch.arange(T, device=dev)].long()])
            for grp in opt.param_groups:
                grp["lr"] = ex20.fl.lr_at(step - 1, hp["steps"], hp["lr"])
            if hp.get("think_ks"):  # latent thinking: this batch's number of thought steps
                model.think_k = rl.choice(hp["think_ks"])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(hp.get("bf16"))):
                if "loss_fn" in hp:  # a custom loss that also gets each task row's extras (e.g. thought targets)
                    loss = hp["loss_fn"](model, x, m, n_text, [EX[i] for i in idx.tolist()])
                else:
                    loss = ex20.ft_loss(model, x, m, n_text)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach())
            if not math.isfinite(float(loss)) and hp.get("stop_on_nan"):
                break
            if top:
                if lv >= k:
                    ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
                if ema is not None and ema < hp["gate"] and step > 100:
                    prog = min(top, prog + top / (0.4 * hp["steps"]))
                prog = max(prog, min(top, top * (step / hp["steps"] - 0.15) / 0.6))
            if step % log_every == 0 or step == hp["steps"]:
                row = {"stage": tag, "step": step, "loss": torch.stack(losses).mean().item(),
                       "progress": round(prog, 2), "s": time.perf_counter() - t0}  # fmt: skip
                log.append(row)
                progress.append((step, round(prog, 2)))
                print(json.dumps(row), flush=True)
                losses = []
        torch.cuda.synchronize()
    return {**ex20.stage_record(mt, pw, 0, 0.0), "steps": hp["steps"], "progress": progress, "log": log}


def engine(ckpt: str, think: int | None = None):
    """The checkpoint as the Rust engine runs it (W8A8 export next to the checkpoint). think: thought steps after the
    first ASSISTANT byte (default: the checkpoint's think_k_eval, 0 if it has none)."""
    import numpy as np

    ex20.cmd_export(argparse.Namespace(ckpt=ckpt))
    ck = torch.load(ckpt, weights_only=False)
    lm = ex20.fl.runtime(dict(np.load(Path(ckpt).with_suffix(".w8a8.npz"))), ck["cfg"])
    if hasattr(lm, "set_think"):
        lm.set_think(ck["cfg"].get("think_k_eval", 0) if think is None else think)
    return lm


def load_think(src: str, think: bool):
    """A checkpoint as a model, with the thinking parameters added (fresh) when `think` and the checkpoint has none."""
    ck = torch.load(src, weights_only=False)
    cfg = {**ck["cfg"], "think": bool(think or ck["cfg"].get("think", False))}
    model = ex20.build(cfg)
    missing, unexpected = model.load_state_dict(ck["state"], strict=False)
    assert not unexpected and all(k.startswith(("think_", "n_think", "halt.")) for k in missing), (missing, unexpected)
    return model, ck, cfg


def pinned(core: int = 2):
    import contextlib
    import os

    @contextlib.contextmanager
    def cm():
        old = os.sched_getaffinity(0)
        os.sched_setaffinity(0, {core})
        try:
            yield
        finally:
            os.sched_setaffinity(0, old)

    return cm()


def print_levels(name: str, ev: dict, metric: str = "acc") -> None:
    print(f"\n{name}: {metric} by task, levels L0 / L1 / L2 / L3 (L3 never trained)")
    for t in W.TASKS:
        v = [ev.get(f"{t}/L{lv}", {}).get(metric, float("nan")) for lv in range(4)]
        print(f"  {t:16s} " + " / ".join(f"{100 * x:3.0f}" for x in v))
    means = [sum(ev.get(f"{t}/L{lv}", {}).get(metric, float("nan")) for t in W.TASKS) / len(W.TASKS)
             for lv in range(4)]  # fmt: skip
    print(f"  {'task mean':16s} " + " / ".join(f"{100 * x:3.0f}" for x in means), flush=True)


S3 = {"steps": 1000, "replay_3a": 0.2, "rows": 64, "max_bytes": 65536, "lr": 1e-3, "wd": 0.01,
      "n_per_task": 3000, "wrong_first": 0.3, "replay": 0.0, "gate": 0.2, "seed": 1}  # fmt: skip


def engine_eval_agent(ckpt: str, n_per_task: int = 100, pass_k: int = 16, k_per_task: int = 25,
                      think: int | None = None) -> dict:
    """Stage 3/4 eval on the engine (W8A8, one pinned core): every test episode at L0-L3 played greedily with the
    real tool; final-answer accuracy, valid episodes, tool calls that parse, guesses fixed after `check`, tool calls
    and µs per episode; pass@k on the first k_per_task problems per task at L0-L2 (sampled episodes)."""
    import numpy as np

    lm = engine(ckpt, think)
    res, lat, calls = {}, [], []
    with pinned():
        for lv in range(4):
            for p in W.test_set(lv, n_per_task):
                t = time.perf_counter()
                o = W.run_episode(lm, p)
                lat.append(time.perf_counter() - t)
                calls.append(len(o["calls"]))
                r = res.setdefault(f"{p.task}/L{lv}", {"acc": [], "valid": [], "parsed": [], "fixed": []})
                ok = o["answer"] is not None and W.score(p, o["answer"]) >= 1.0
                r["acc"].append(float(ok))
                r["valid"].append(float(o["valid"]))
                r["parsed"].extend(float(res_ != "bad format") for _, res_ in o["calls"])
                if o["calls"] and o["calls"][0][1] != "ok":
                    r["fixed"].append(float(ok))
        for lv in range(4):  # instruction following: questions about the setup, answered from the prompt
            for p in W.test_set(lv, n_per_task)[::4]:
                for q, ans in W.instruct_pairs(p):
                    lm.reset()
                    logits = lm.prefill(list((W.USER + q + W.END + W.ASSISTANT).encode()))
                    out = bytearray()
                    while len(out) < 80:
                        b = int(logits.argmax())
                        if b == ord(W.END):
                            break
                        out.append(b)
                        logits = lm.prefill([b])
                    res[f"{p.task}/L{lv}"].setdefault("instruct", []).append(
                        float(out.decode("utf-8", "replace") == ans)
                    )
        for lv in range(4):  # general tools: the right call, and the answer that uses its result
            for p in W.test_set(lv, n_per_task)[::4]:
                for q, call, _ in W.general_tool_pairs(p):
                    o = W.run_episode(lm, p, user=q, max_new=200)
                    r = res[f"{p.task}/L{lv}"]
                    r.setdefault("tools", []).append(float(o["answer"] == W.run_tool(p, call, q)))
                    r.setdefault("tool_call", []).append(float(bool(o["calls"]) and o["calls"][0][0] == call))
        rng = np.random.default_rng(0)
        for lv in range(3):
            per: dict = {}
            for p in W.test_set(lv, n_per_task):
                if len(per.setdefault(p.task, [])) >= k_per_task:
                    continue
                hit = any(
                    (o := W.run_episode(lm, p, greedy=False, rng=rng))["answer"] is not None
                    and W.score(p, o["answer"]) >= 1.0
                    for _ in range(pass_k)
                )
                per[p.task].append(float(hit))
            for t, v in per.items():
                res[f"{t}/L{lv}"]["pass@k"] = v
    out = {k: {m: (sum(v) / len(v) if v else float("nan")) for m, v in r.items()} for k, r in res.items()}
    out["_us_per_episode"] = 1e6 * sum(lat) / len(lat)
    out["_calls_per_episode"] = sum(calls) / len(calls)
    suffix = ".eval3.json" if think is None else f".think{think}.eval3.json"
    Path(ckpt).with_suffix(suffix).write_text(json.dumps(out, indent=1))
    return out


def cmd_sft(a) -> dict:
    """Stage 3, instruct + tool-call SFT (assistant bytes trained), levels L0 -> L2 with the smooth curriculum, L3
    held out: 30% instruction episodes about a problem's setup answered from the prompt, 70% tool-call episodes
    (candidate witness -> check -> answer in the user's format, or a new candidate after `n broken`), no worked
    solutions. --worked: the first version (worked-solution episodes). --scratch: the skip control."""
    import random

    dev = ex20.device()
    if a.scratch:
        cfg = {**ex20.ARCHS[ARCH], **ex20.TRAIN, "corpus": ex20.CORPUS}
        torch.manual_seed(S3["seed"])
        model = ex20.build(cfg)
    else:
        model, ck, cfg = load_think(a.src, bool(getattr(a, "think_ks", None)) or bool(getattr(a, "trace", False)))
    model = model.to(dev).train()
    hp = {**S3, "steps": a.steps or S3["steps"]}
    if getattr(a, "think_ks", None):  # latent thinking after the ASSISTANT byte, thoughts sampled per batch
        hp["think_ks"] = tuple(a.think_ks)
        cfg["think_k_eval"] = a.think_eval
    trace = bool(getattr(a, "trace", False))  # tool episodes think their worked trace (decodable) + halt; others don't
    if trace:
        hp["loss_fn"], hp["trace"] = trace_think_loss, True
        cfg["think_k_eval"] = a.think_eval
    if getattr(a, "optim", "adamw") != "adamw":
        hp["optim"] = a.optim
    if getattr(a, "lr", 0):
        hp["lr"] = a.lr
    if getattr(a, "fast", False):  # bf16 autocast, allocator capped below the card (WSL spills instead of OOM)
        hp["bf16"] = True
        torch.cuda.set_per_process_memory_fraction(0.75)
    if getattr(a, "repair", False):  # 3b: a near miss, check names what is broken, then the repair
        hp["repair"] = True
    if getattr(a, "wrong_first", None) is not None:
        hp["wrong_first"] = a.wrong_first
    rng = random.Random(hp["seed"])
    guard = W.Guard("sft", None if a.scratch else a.src)  # never a GRPO or test problem
    t = time.perf_counter()
    if getattr(a, "worked", False):  # the first version: worked-solution episodes (task skill taught by SFT)
        levels = [[W.episode(p, rng, wrong_first=rng.random() < hp["wrong_first"])
                   for p in guard(W.problems("train", lv, hp["n_per_task"]))] for lv in range(3)]  # fmt: skip
    elif a.kind == "general":  # 3a: instructions + general tools (count, calc, line), half each
        levels = [[W.instruct_episode(p, rng) if rng.random() < 0.5 else W.general_tool_episode(p, rng)
                   for p in guard(W.problems("train", lv, hp["n_per_task"]))] for lv in range(3)]  # fmt: skip
        if trace:
            levels = [[(*e, []) for e in lvl] for lvl in levels]
    else:  # 3b: the explicit task tool `check`, with 20% of 3a's episodes replayed

        def ep(p):
            if rng.random() >= hp["replay_3a"]:
                if not trace:
                    return W.tool_episode(p, rng, repair=bool(hp.get("repair")))
                # thinking: the thoughts spell the right trace, so only episodes whose first candidate is the right
                # witness think it; near-miss-first episodes (taught for repair) get no thoughts and no halt0 target,
                # so the answer never learns to contradict its thoughts
                fr = rng.random() < 0.5 if hp.get("repair") else True
                e = W.tool_episode(p, rng, repair=bool(hp.get("repair")), first_right=fr)
                return (*e, thought_words(p) if fr else None)
            e = W.instruct_episode(p, rng) if rng.random() < 0.5 else W.general_tool_episode(p, rng)
            return (*e, []) if trace else e

        levels = [[ep(p) for p in guard(W.problems("train", lv, hp["n_per_task"], block=1))] for lv in range(3)]
    hp["kind"] = "worked" if getattr(a, "worked", False) else a.kind
    if getattr(a, "self_fix", None):  # self-correction episodes from that model's own failed first attempts
        import numpy as np  # noqa: F401

        fck = torch.load(a.self_fix, weights_only=False)
        engine(a.self_fix)  # writes the W8A8 export
        npz = str(Path(a.self_fix).with_suffix(".w8a8.npz"))
        for lv in range(3):
            probs = guard(W.problems("train", lv, hp["n_per_task"] // 2, block=2))
            fails = W.failed_attempts(npz, fck["cfg"], probs)
            levels[lv] += [W.fix_episode(p, work, wit) for p, work, wit in fails]
            print(f"  L{lv}: {len(fails)} failed first attempts of {len(probs)} -> self-fix episodes", flush=True)
        hp["self_fix"] = a.self_fix
    data_s = time.perf_counter() - t
    src = "scratch" if a.scratch else a.src
    print(f"stage 3 (from {src}): {sum(map(len, levels))} episodes over L0-L2, data built in {data_s:.0f} s",
          flush=True)  # fmt: skip
    rec = train_levels(model, cfg, levels, hp, None, a.log_every, "3")
    model.think_k = 0
    cfg = {**cfg, "sft": {**{k: v for k, v in hp.items() if k != "loss_fn"}, **rec, "data_s": data_s, "from": src}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "state": model.state_dict(), "step": hp["steps"], "log": rec["log"]}, a.out)
    guard.save(a.out)
    print(json.dumps({"stage": 3, "out": a.out, "wall_s": rec["wall_s"], "gpu_kj": rec["gpu_energy_kj"]}), flush=True)
    report_agent(a.out, "stage 3")
    return rec


EFFORTS = {"off": 0, "low": 32, "medium": 64, "high": 128}  # thought caps; a thought is ~ a word


THINK_CAP = 64


def thought_words(p) -> list[bytes]:
    """The worked trace as one word per thought (knights: one case and its verdict, e.g. KKN:x), at most THINK_CAP."""
    ws = W.solution(p)[0].split()
    if p.task == "knights_knaves":
        ws = [f"{a}:{b}" for a, b in zip(ws[1::2], ws[2::2], strict=True)]
    return [w.encode() for w in ws[:THINK_CAP]]


def trace_think_loss(model, x, m, n_text, extras, w_dec: float = 1.0, w_halt: float = 0.1):
    """Answer CE after len(trace) thoughts per row + each thought decoding its trace word through the byte decoder
    (fresh state, then a space) + the halt head: stop after the last trace word."""
    dev = x.device
    nohalt0 = torch.tensor([e is None for e in extras] + [False] * n_text, device=dev)  # no thoughts, no halt0 target
    extras = [e or [] for e in extras]
    Kv = torch.tensor([len(e) for e in extras] + [0] * n_text, device=dev)
    model.think_k = Kv
    logits, st = model(x[:, :-1])
    ce = F.cross_entropy(logits.transpose(1, 2), x[:, 1:], reduction="none")
    n = len(x) - n_text
    mf = m.float()
    ans = (ce[:n] * mf).sum() / mf.sum()
    if n_text:
        ans = ans + ce[n:].mean()
    h0, hm = st["halt0_logits"].float(), st["has_marker"].float() * (~nohalt0).float()
    halt0 = (F.binary_cross_entropy_with_logits(h0, (Kv == 0).float(), reduction="none") * hm).sum() / hm.sum().clamp_min(1)
    if "thoughts" not in st:  # no row thinks in this batch: only "do not think" for every prompt
        model.think_k = 0
        return ans + w_halt * halt0
    valid = st["thought_valid"]
    th = st["thoughts"][valid]  # (N, d_main), row-major: row b's thoughts 0..Kv[b]-1
    words = [w + b" " for e in extras for w in e]
    L = max(map(len, words))
    tgt = torch.zeros(len(words), L, dtype=torch.long, device=dev)
    tm = torch.zeros(len(words), L, device=dev)
    for i, w in enumerate(words):
        tgt[i, : len(w)] = torch.tensor(list(w), device=dev)
        tm[i, : len(w)] = 1
    rl = model.render_logits(th, tgt[:, :-1])
    dec = (F.cross_entropy(rl.transpose(1, 2).float(), tgt, reduction="none") * tm).sum() / tm.sum()
    k = torch.arange(valid.shape[1], device=dev)[None]
    hl = st["halt_logits"].float()
    halt = F.binary_cross_entropy_with_logits(hl, (k == Kv[:, None] - 1).float(), reduction="none")
    halt = (halt * valid).sum() / valid.sum()
    model.think_k = 0
    return ans + w_dec * dec + w_halt * (halt + halt0)


def copy_loss(model, x, m, n_text, extras):
    """SFT loss with the word-level copy head: a masked patch's word core is scored as
    log((1 - lam) P_generate(core bytes) + lam P_copy(an earlier patch with the same core)); every other masked byte
    is plain CE. Mean over masked bytes (a core counts its length), + plain CE of the n_text text rows."""
    from lilbits.models.space_hnet import word_cores

    xi, y = x[:, :-1], x[:, 1:]
    logits, st = model(xi)
    logp = logits.float().log_softmax(-1).gather(-1, y[..., None])[..., 0]  # (B, T-1)
    n_rows = len(x) - n_text
    loss = logp.new_zeros(())
    if n_text:
        loss = loss - logp[n_rows:].mean()
    xt, mt, lp = x[:n_rows], m[:n_rows].float(), logp[:n_rows]
    z, n = st["copy_z"][:n_rows], st["n"]
    full = model.boundaries(xt)
    pid = full.long().cumsum(1) - 1
    core, (h1, h2), ln = word_cores(xt, pid, n)
    # target byte t is x[t + 1]: its patch, whether it is core, and whether it is trained
    tp, tc = pid[:, 1:].clamp_max(n), core[:, 1:]
    in_core = tc & (mt > 0)
    B = len(xt)
    zero = lambda dt: torch.zeros(B, n + 1, dtype=dt, device=x.device)
    core_lp = zero(torch.float32).scatter_add(1, tp, lp * tc.float())[:, :n]  # log P_generate(core of p)
    core_tr = zero(torch.float32).scatter_add(1, tp, in_core.float())[:, :n]
    elig = (ln > 0) & (core_tr == ln.float())  # every core byte of the patch is trained (and inside the window)
    alpha, beta, lam = model.copy.parts(z)
    P = model.copy.word_probs(alpha, beta)
    same = (h1[:, :, None] == h1[:, None, :]) & (h2[:, :, None] == h2[:, None, :]) & (ln[:, None, :] > 0)
    pc = (P * same.float()).sum(-1)  # P_copy(the right word) (B, n)
    mix = torch.logaddexp(torch.log1p(-lam.clamp_max(1 - 1e-6)) + core_lp, torch.log(lam.clamp_min(1e-6) * pc + 1e-12))
    byte_elig = elig.gather(1, tp.clamp_max(n - 1)) & tc & (tp < n)
    plain = -(lp * mt * (~byte_elig).float()).sum()
    copied = -(mix * elig.float()).sum()
    loss = loss + (plain + copied) / mt.sum().clamp_min(1)
    return loss


@torch.no_grad()
def copy_answer(model, prompt: bytes, max_new: int = 24) -> tuple[str, float, str]:
    """Direct answer with the copy head: at the answer's patch, copy the most likely earlier word if the gate says so
    (> 0.5), else generate greedily. -> (answer, gate, best copy candidate)."""
    from lilbits.models.space_hnet import word_cores

    dev = next(model.parameters()).device
    x = torch.tensor([list(prompt)], device=dev)
    logits, st = model(x)
    z, n, pid = st["copy_z"], st["n"], st["pid"]
    alpha, beta, lam = model.copy.parts(z)
    P = model.copy.word_probs(alpha, beta)
    p = int(pid[0, -1])
    core, _, _ = word_cores(x, pid, n)
    cores: dict[int, bytearray] = {}
    for b, c, q in zip(x[0].tolist(), core[0].tolist(), pid[0].tolist()):
        if c and q < p:
            cores.setdefault(q, bytearray()).append(b)
    row = P[0, p].tolist()
    words: dict[str, float] = {}
    for i, w in cores.items():
        k = w.decode(errors="replace")
        words[k] = words.get(k, 0.0) + row[i]
    best = max(words, key=words.get) if words else ""
    g = float(lam[0, p])
    if g > 0.5 and best:
        return best, g, best
    out = bytearray()
    for _ in range(max_new):
        b = int(logits[0, -1].argmax())
        if b == ord(W.END):
            break
        out.append(b)
        x = torch.cat([x, torch.tensor([[b]], device=dev)], 1)
        logits, _ = model(x)
    return out.decode(errors="replace"), g, best


def answer_episode(p) -> tuple[bytes, list[bool]]:
    """Direct answer: the question, then the answer with no working and no tools (the thinking, if any, is latent)."""
    return W._turns([(W.USER + p.question + W.END, False), (W.ASSISTANT + p.answer + W.END, True)])


@torch.no_grad()
def think_eval(model, K: int, n_per_task: int = 100, levels=range(4), max_new: int = 128, rows: int = 32,
               halt: bool = False, tasks: tuple = W.TASKS) -> dict:
    """Greedy direct answers on the test problems with K thought steps (torch, recomputing the window per byte):
    accuracy per task and level. halt: K is the cap; each problem stops at the first thought whose halt head says
    stop (p > 0.5)."""
    dev = ex20.device()
    model.eval()
    model.think_k = K
    res: dict = {}
    per: dict = {}
    used: list = []
    for lv in levels:
        probs = sorted(W.test_set(lv, n_per_task, tasks), key=lambda q: len(q.question))
        for i in range(0, len(probs), rows):
            ps = probs[i : i + rows]
            pre = [(W.USER + q.question + W.END + W.ASSISTANT).encode() for q in ps]
            gen = [bytearray() for _ in ps]
            done = [False] * len(ps)
            if halt and K:  # each problem's thought count: the first halt, else the cap
                L0 = max(map(len, pre))
                x0 = torch.zeros(len(ps), L0, dtype=torch.long, device=dev)
                for r, b in enumerate(pre):
                    x0[r, : len(b)] = torch.tensor(list(b), device=dev)
                model.think_k = K
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    st0 = model(x0)[1]
                hl = torch.cat([st0["halt0_logits"][:, None], st0["halt_logits"]], 1).float()  # 0 .. K thoughts
                stop = hl > 0
                kv = torch.where(stop.any(1), stop.float().argmax(1), torch.full_like(stop[:, 0], K, dtype=torch.long))
                model.think_k = kv
                used.extend(kv.tolist())
            for _ in range(max_new):
                seqs = [a + bytes(g) for a, g in zip(pre, gen, strict=True)]
                L = max(map(len, seqs))
                x = torch.zeros(len(ps), L, dtype=torch.long, device=dev)
                for r, b in enumerate(seqs):
                    x[r, : len(b)] = torch.tensor(list(b), device=dev)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(x)[0]
                last = torch.tensor([len(b) - 1 for b in seqs], device=dev)
                nxt = lg[torch.arange(len(ps), device=dev), last].argmax(-1).tolist()
                for r, c in enumerate(nxt):
                    if done[r]:
                        continue
                    if c == ord(W.END):
                        done[r] = True
                    else:
                        gen[r].append(c)
                if all(done):
                    break
            for q, g, d in zip(ps, gen, done, strict=True):
                ok = d and W.score(q, g.decode("utf-8", "replace")) >= 1.0
                res.setdefault(f"{q.task}/L{lv}", []).append(float(ok))
                per.setdefault(f"L{lv}", {})[q.question] = int(ok)  # for paired (McNemar) comparisons
    model.think_k = 0
    out = {k: sum(v) / len(v) for k, v in res.items()}
    out["_per_problem"] = per
    if used:
        out["_thoughts_used"] = sum(used) / len(used)
    return out


def cmd_think(a) -> dict:
    """Latent reasoning SFT: direct-answer episodes (question -> answer, no working, no tools) at L0-L2 with the smooth
    curriculum, each batch thinking think_ks[random] steps in the main network after the ASSISTANT byte; then greedy
    accuracy at L0-L3 for every effort (off / low / medium / high = 0 / 4 / 8 / 16 thoughts). --think-ks 0 is the
    control (same model and data, never thinks)."""
    import random

    dev = ex20.device()
    ck = torch.load(a.src, weights_only=False)
    cfg = {**ck["cfg"], "think": not a.no_think}
    if getattr(a, "copy", False):
        cfg["copy_head"] = True
    torch.manual_seed(S3["seed"])
    model = ex20.build(cfg)
    missing, unexpected = model.load_state_dict(ck["state"], strict=False)
    assert not unexpected and all(k.startswith(("think_", "n_think", "halt.", "copy.")) for k in missing), (
        missing, unexpected)
    if a.no_think:  # any architecture (2-stage, Grassmann, ...): plain direct-answer SFT, the effort "off" eval only
        a.think_ks, a.efforts, a.trace = [0], ["off"], False
    tasks = {"wide": W.WIDE_TASKS, "needle": ("needle_haystack",)}.get(a.tasks, W.TASKS)
    model = model.to(dev).train()
    hp = {**S3, "steps": a.steps or S3["steps"], "think_ks": tuple(a.think_ks), "bf16": True}
    if a.seed is not None:
        hp["seed"] = a.seed
        torch.manual_seed(a.seed)
    torch.cuda.set_per_process_memory_fraction(0.75)
    rng = random.Random(hp["seed"])
    guard = W.Guard("sft", a.src)  # never a GRPO or test problem
    if getattr(a, "copy", False):
        hp["loss_fn"] = copy_loss
    if a.trace:  # thoughts = the worked trace, one word each, decodable; halt after the last; answer after them
        hp.pop("think_ks")
        hp["loss_fn"], hp["trace"] = trace_think_loss, True
        levels = [[(*answer_episode(p), thought_words(p))
                   for p in guard(W.problems("train", lv, a.n_per_task, block=1))] for lv in range(3)]  # fmt: skip
    else:
        levels = [[answer_episode(p) for p in guard(W.problems("train", lv, a.n_per_task, block=1, tasks=tasks))]
                  for lv in range(3)]  # fmt: skip
    print(f"think SFT (from {a.src}): {sum(map(len, levels))} direct-answer episodes over L0-L2, "
          f"{'trace thoughts' if a.trace else 'thoughts ' + str(hp['think_ks'])}", flush=True)  # fmt: skip
    del rng
    rec = train_levels(model, cfg, levels, hp, None, a.log_every, "think")
    model.think_k = 0
    cfg = {**cfg, "think_sft": {**{k: v for k, v in hp.items() if k != "loss_fn"}, **rec, "from": a.src}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "state": model.state_dict(), "step": hp["steps"], "log": rec["log"]}, a.out)
    guard.save(a.out)
    ev = {}
    if getattr(a, "copy", False):  # direct answers with the copy head: accuracy, gate, and whether the pointer was right
        model.eval()
        for lv in range(4):
            probs = W.test_set(lv, a.eval_n, tasks)
            acc = gates = ptr = 0.0
            for p in probs:
                ans, g, best = copy_answer(model, (W.USER + p.question + W.END + W.ASSISTANT).encode())
                acc += W.score(p, ans) >= 1.0
                gates += g
                ptr += W.score(p, best) >= 1.0
            k = len(probs)
            ev[f"L{lv}"] = {"acc": acc / k, "gate": gates / k, "pointer_right": ptr / k}
            print(json.dumps({"copy_eval": f"L{lv}", **{q: round(v, 3) for q, v in ev[f"L{lv}"].items()}}), flush=True)
        Path(a.out).with_suffix(".think.json").write_text(json.dumps(ev, indent=1))
        return ev
    for name, K in EFFORTS.items():
        if a.efforts and name not in a.efforts:
            continue
        t = time.perf_counter()
        ev[name] = think_eval(model, K, a.eval_n, halt=bool(a.trace), tasks=tasks)
        print(json.dumps({"effort": name, "K": K, "s": round(time.perf_counter() - t),
                          "thoughts_used": round(ev[name].get("_thoughts_used", K), 2),
                          **{lv: round(sum(v for k, v in ev[name].items() if k.endswith("/" + lv)) / len(tasks), 3)
                             for lv in ("L0", "L1", "L2", "L3")}}), flush=True)  # fmt: skip
    if a.trace:
        ev["fidelity"] = thought_fidelity(model)
        print(json.dumps({"thought_fidelity": ev["fidelity"]}), flush=True)
    Path(a.out).with_suffix(".think.json").write_text(json.dumps(ev, indent=1))
    return ev


@torch.no_grad()
def thought_fidelity(model, n_per_task: int = 25, show: int = 1) -> dict:
    """Read the thoughts: with K = len(trace) thoughts per test problem, render each through the byte decoder and
    compare with its trace word. -> exact-word rate per task and level (and a few printed examples)."""
    dev = ex20.device()
    model.eval()
    out: dict = {}
    for lv in range(4):
        for task in ("knights_knaves", "circuit_logic", "mini_sudoku", "course_schedule"):
            ps = [q for q in W.test_set(lv, n_per_task) if q.task == task]
            hit = tot = 0
            for i, q in enumerate(ps):
                words = thought_words(q)
                x = torch.tensor([list((W.USER + q.question + W.END + W.ASSISTANT).encode())], device=dev)
                model.think_k = len(words)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    st = model(x)[1]
                    said = model.render(st["thoughts"][0].float())
                hit += sum(a == b for a, b in zip(said, words, strict=True))
                tot += len(words)
                if i < show:
                    print(f"  {task} L{lv}: trace {b' '.join(words).decode()!r}\n    thoughts "
                          f"{b' '.join(said).decode('utf-8', 'replace')!r}", flush=True)  # fmt: skip
            out[f"{task}/L{lv}"] = hit / max(1, tot)
    model.think_k = 0
    return out


def report_agent(ckpt: str, name: str, think: int | None = None) -> dict:
    import os

    if os.environ.get("LILBITS_NO_REPORT"):  # small tests: skip the engine eval
        return {}
    ev = engine_eval_agent(ckpt, think=think)
    for metric in ("acc", "valid", "parsed", "fixed", "pass@k", "instruct", "tools", "tool_call"):
        print_levels(f"{name} {metric}", ev, metric)
    print(f"  engine: {ev['_us_per_episode']:.0f} µs / episode, {ev['_calls_per_episode']:.2f} tool calls / episode",
          flush=True)  # fmt: skip
    return ev


# --- stage 4: GRPO on agent episodes ---------------------------------------------------------------------------

S4 = {"steps": 200, "prompts": 32, "group": 16, "oversample": 4, "lr": 1e-4, "wd": 0.0, "epochs": 2, "clip": 0.2,
      "kl": 0.02, "max_new": 400, "call_cost": 0.05, "repeat_cost": 0.0, "micro_bytes": 65536,
      "workers": 16}  # fmt: skip


def repeats(o: dict) -> int:
    """Tool calls identical to an earlier call in the same episode (the same request, so the same reply)."""
    seen, n = set(), 0
    for call, _ in o["calls"]:
        n += call.strip() in seen
        seen.add(call.strip())
    return n


def agent_reward(p, o: dict, call_cost: float, repeat_cost: float = 0.0) -> float:
    """1 if the final answer passes the Reasoning Gym verifier, else 0; minus call_cost per tool call and
    repeat_cost per call that repeats an earlier one; 0 for an episode that never gave an answer (broken format or
    out of bytes)."""
    if o["answer"] is None:
        return 0.0
    return float(W.score(p, o["answer"]) >= 1.0) - call_cost * len(o["calls"]) - repeat_cost * repeats(o)


def cmd_grpo(a) -> dict:
    """Stage 4: GRPO on agent episodes sampled on the Rust engine with the real tool (CPU workers), fresh problems
    every step at L0-L2, dynamic sampling (only groups with mixed rewards), centered advantages, PPO-clipped passes,
    KL to the stage 3 model, byte-budgeted micro-batches on the GPU."""
    from lilbits.inference import fused_hnet

    dev = ex20.device()
    model, ck, cfg = load_think(a.src, False)
    model = model.to(dev).train()
    ref = load_think(a.src, False)[0].to(dev).eval()
    K = cfg.get("think_k_eval", 0) if getattr(a, "think", None) is None else a.think
    model.think_k = ref.think_k = K  # the cap, exported as the engine's hthink; the engine stops at the halt head
    cfg["think_k_eval"] = K
    model_export = fused_hnet.export

    def export_cap(mdl, fmt):  # the export reads the cap from model.think_k (the torch passes set per-row counts)
        old_k, mdl.think_k = mdl.think_k, K
        try:
            return model_export(mdl, fmt)
        finally:
            mdl.think_k = old_k
    for q in ref.parameters():
        q.requires_grad_(False)
    hp = {**S4, "steps": a.steps or S4["steps"], "overlap": bool(getattr(a, "overlap", False))}
    if getattr(a, "train_new", False):  # only the blocks a grow added (odd main blocks); everything else frozen
        for n, prm in model.named_parameters():
            prm.requires_grad_(n.startswith("main.") and int(n.split(".")[1]) % 2 == 1)
        hp["train_new"] = True
    sampler = W.AgentSampler(cfg, hp["workers"])
    if getattr(a, "optim", "adamw") != "adamw":
        hp["optim"] = a.optim
        opt = make_opt(model, hp)
    else:
        opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=hp["lr"], betas=(0.9, 0.95),
                                weight_decay=hp["wd"])  # fmt: skip
    fn = lambda x: model(x)[0]
    if getattr(a, "repeat_cost", None) is not None:
        hp["repeat_cost"] = a.repeat_cost
    if getattr(a, "fast", False):  # bf16 forward passes, smaller micro-batches, allocator capped below the card
        hp["fast"], hp["micro_bytes"] = True, hp["micro_bytes"] // 2
        torch.cuda.set_per_process_memory_fraction(0.75)

    def tlp(f, x):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(hp.get("fast"))):
            out = f(x[:, :-1])
        return out.float().log_softmax(-1).gather(-1, x[:, 1:, None]).squeeze(-1)
    log, sample_s = [], 0.0
    guard = W.Guard("grpo", a.src)  # never an SFT or test problem
    per_level = max(1, math.ceil(hp["prompts"] * hp["oversample"] / 12))
    torch.cuda.reset_peak_memory_stats()
    with Meter() as mt, ex20.GpuPower() as pw:
        t0 = time.perf_counter()
        step_probs = lambda st: guard([p for lv in range(3) for p in W.problems("train", lv, per_level, block=100 + st)])
        submit = lambda st: sampler.submit(step_probs(st), hp["group"], st, max_new=hp["max_new"])
        if hp["overlap"]:  # rollouts for step t+1 run on the CPU while the GPU trains on step t (one update stale)
            sampler.update(export_cap(model, "w8a8"))
            nxt = submit(1)
        for step in range(1, hp["steps"] + 1):
            probs = step_probs(step)
            ts = time.perf_counter()
            if hp["overlap"]:
                outs = nxt()  # sampled with the weights from before the previous update
                sampler.update(export_cap(model, "w8a8"))
                if step < hp["steps"]:
                    nxt = submit(step + 1)
            else:
                sampler.update(export_cap(model, "w8a8"))
                outs = submit(step)()
            sample_s += time.perf_counter() - ts  # with --overlap: only the time the GPU waited for rollouts
            G = hp["group"]
            rew = [agent_reward(probs[i // G], o, hp["call_cost"], hp["repeat_cost"]) for i, o in enumerate(outs)]
            right = [float(o["answer"] is not None and W.score(probs[i // G], o["answer"]) >= 1.0)
                     for i, o in enumerate(outs)]  # fmt: skip
            keep = [i for i in range(len(probs)) if max(rew[i * G : (i + 1) * G]) > min(rew[i * G : (i + 1) * G])]
            keep = keep[: hp["prompts"]]
            row = {"step": step, "reward": sum(rew) / len(rew), "right": sum(right) / len(right),
                   "calls": sum(len(o["calls"]) for o in outs) / len(outs), "kept_groups": len(keep),
                   "repeats": sum(map(repeats, outs)) / len(outs)}  # fmt: skip
            if keep:
                sel = [i * G + j for i in keep for j in range(G)]
                r = torch.tensor([rew[i] for i in sel], device=dev).view(-1, G)
                adv = (r - r.mean(1, keepdim=True)).flatten()
                seqs = [outs[i] for i in sel]
                T = max(len(o["seq"]) for o in seqs)
                buf = torch.zeros(len(seqs), T, dtype=torch.long)
                msk = torch.zeros(len(seqs), T - 1)
                for k, o in enumerate(seqs):
                    buf[k, : len(o["seq"])] = torch.tensor(list(o["seq"]))
                    msk[k, : len(o["seq"]) - 1] = torch.tensor(o["mask"][1:], dtype=torch.float)
                buf, msk = buf.to(dev), msk.to(dev)
                lp_eng = torch.tensor([o["lp"] for o in seqs], device=dev)
                thoughts = torch.tensor([o.get("thoughts", 0) for o in seqs], device=dev)  # per rollout, as sampled
                lengths = msk.sum(1).clamp_min(1)
                micro = max(1, hp["micro_bytes"] // T)
                old, wts, refl, kl_sum = {}, {}, {}, 0.0
                for epoch in range(hp["epochs"]):
                    opt.zero_grad(set_to_none=True)
                    for c in range(0, len(seqs), micro):
                        sl = slice(c, c + micro)
                        mk = msk[sl]
                        model.think_k = ref.think_k = thoughts[sl]
                        tl = tlp(fn, buf[sl]) * mk
                        if epoch == 0:
                            old[c] = tl.detach()
                            wts[c] = (tl.detach().sum(1) - lp_eng[sl]).exp().clamp(max=2.0)
                            with torch.no_grad():
                                refl[c] = tlp(lambda x: ref(x)[0], buf[sl]) * mk
                        ratio = (tl - old[c]).exp()
                        A = (adv[sl] * wts[c])[:, None]
                        obj = torch.minimum(ratio * A, ratio.clamp(1 - hp["clip"], 1 + hp["clip"]) * A) * mk
                        d = refl[c] - tl
                        kl = (d.exp() - d - 1) * mk
                        loss = (-(obj.sum(1) / lengths[sl]) + hp["kl"] * kl.sum(1) / lengths[sl]).sum() / len(seqs)
                        loss.backward()
                        kl_sum += float(kl.sum().detach())
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                row["kl_per_byte"] = kl_sum / hp["epochs"] / float(msk.sum())
            row["s"], row["sample_s"] = time.perf_counter() - t0, sample_s
            log.append(row)
            if step % a.log_every == 0 or step in (1, hp["steps"]):
                print(json.dumps(row), flush=True)
        torch.cuda.synchronize()
    sampler.close()
    rec = {**ex20.stage_record(mt, pw, 0, 0.0), "sample_s": sample_s, "log": log}
    rec["peak_vram_mib"] = torch.cuda.max_memory_allocated() / 2**20
    cfg = {**cfg, "grpo": {**hp, **rec, "from": a.src}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "state": model.state_dict(), "step": hp["steps"], "log": log}, a.out)
    guard.save(a.out)
    print(json.dumps({"stage": 4, "out": a.out, "wall_s": rec["wall_s"], "sample_s": sample_s,
                      "gpu_kj": rec["gpu_energy_kj"], "peak_vram_mib": rec["peak_vram_mib"]}), flush=True)  # fmt: skip
    report_agent(a.out, "stage 4")
    import os

    if not os.environ.get("LILBITS_NO_REPORT"):
        cmd_compare(argparse.Namespace(a=a.src, b=a.out))
    return rec


def cmd_compare(a) -> dict:
    """Two agent checkpoints, greedy episodes on the engine on the same test problems at L0-L3: accuracy per level
    and McNemar's exact test on the problems where exactly one is right."""
    from math import comb

    oks = {}
    for path in (a.a, a.b):
        lm = engine(path)
        with pinned():
            oks[path] = {lv: [float((o := W.run_episode(lm, p))["answer"] is not None and W.score(p, o["answer"]) >= 1)
                              for p in W.test_set(lv)] for lv in range(4)}  # fmt: skip
    res = {}
    for lv in range(4):
        x, y = oks[a.a][lv], oks[a.b][lv]
        oa = sum(bool(i) and not j for i, j in zip(x, y, strict=True))
        ob = sum(bool(j) and not i for i, j in zip(x, y, strict=True))
        n, k = oa + ob, min(oa, ob)
        pv = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
        res[f"L{lv}"] = {"a": sum(x) / len(x), "b": sum(y) / len(y), "only_a": oa, "only_b": ob, "p": pv}
        print(f"L{lv}: {100 * sum(x) / len(x):.1f}% -> {100 * sum(y) / len(y):.1f}%  (only A {oa}, only B {ob}, "
              f"McNemar p = {pv:.3g})", flush=True)  # fmt: skip
    return res


def cmd_grow(a) -> None:
    """Add GDN blocks to the H-Net's main network (it runs once per patch, so each block costs ~1/6 of a per-byte
    block at decode): a new block after each existing one, initialized near the identity: its mixer output and MLP
    down projections are their random init times --init-noise (0: exactly zero), so the grown model computes almost
    exactly what the old one did, while every weight in the new block gets gradient from the first step."""
    torch.manual_seed(getattr(a, "seed", 0))
    model, ck = ex20.load(a.src)
    cfg = dict(ck["cfg"])
    old_n = cfg["n_main"]
    cfg["n_main"] = old_n * 2
    grown = ex20.build(cfg)
    sd_old, sd_new = model.state_dict(), grown.state_dict()
    for k in sd_new:
        if k.startswith("main."):
            i, rest = int(k.split(".")[1]), k.split(".", 2)[2]
            if i % 2 == 0 or a.duplicate:  # an old block in its old order, or (--duplicate) a copy of the one before
                sd_new[k] = sd_old[f"main.{i // 2}.{rest}"].clone()
            elif rest in ("mixer.o.weight", "mlp.down.weight"):  # the new block's output starts as noise
                if a.noise_range:  # uniform magnitude in [lo, hi], random sign
                    lo, hi = a.noise_range
                    mag = torch.empty_like(sd_new[k]).uniform_(lo, hi)
                    sd_new[k] = mag * torch.where(torch.rand_like(mag) < 0.5, -1.0, 1.0)
                else:
                    sd_new[k] = sd_new[k] * a.init_noise
        else:
            sd_new[k] = sd_old[k].clone()
    grown.load_state_dict(sd_new)
    grown.eval()
    x = torch.tensor([list(W.test_set(0)[0].question.encode())])
    with torch.no_grad():
        diff = (grown(x)[0] - model(x)[0]).abs().max().item()
    n_old, n_new = (sum(p.numel() for p in m.parameters()) for m in (model, grown))
    cfg["grown"] = {"from": a.src, "n_main": [old_n, cfg["n_main"]], "params": [n_old, n_new], "max_logit_diff": diff,
                    "init_noise": a.init_noise, "noise_range": a.noise_range,
                    "duplicate": a.duplicate}  # fmt: skip
    torch.save({"cfg": cfg, "state": grown.state_dict(), "step": ck.get("step", 0), "log": ck.get("log", [])}, a.out)
    print(json.dumps({"grown": a.out, **cfg["grown"]}), flush=True)


def cmd_perturb(a) -> None:
    """Shrink and perturb (Ash & Adams 2020): every weight matrix w <- shrink x w + noise x (a fresh random init of
    the same layer); norm gains, decay and bias vectors are left alone."""
    torch.manual_seed(a.seed)
    model, ck = ex20.load(a.src)
    fresh = ex20.build(ck["cfg"]).state_dict()
    sd = model.state_dict()
    x = torch.randint(0, 256, (2, 512), device=next(model.parameters()).device)
    model.eval()
    with torch.no_grad():
        before = model(x)[0]
    new_blocks = set()
    if a.old_only and "grown" in ck["cfg"]:  # grow puts a new block after each old one: odd main indices
        new_blocks = {f"main.{i}." for i in range(1, ck["cfg"]["n_main"], 2)}
    for k, v in sd.items():
        if v.dim() >= 2 and k != "embed.weight" and not any(k.startswith(b) for b in new_blocks):
            sd[k] = a.shrink * v + a.noise * fresh[k]
    model.load_state_dict(sd)
    with torch.no_grad():
        diff = (model(x)[0] - before).abs().max().item()
    cfg = {**ck["cfg"], "perturbed": {"from": a.src, "shrink": a.shrink, "noise": a.noise, "old_only": bool(new_blocks),
                                      "max_logit_diff": diff}}
    torch.save({"cfg": cfg, "state": model.state_dict(), "step": ck.get("step", 0), "log": ck.get("log", [])}, a.out)
    print(json.dumps({"perturbed": a.out, **cfg["perturbed"]}), flush=True)


def cmd_widen(a) -> None:
    """Net2WiderNet on the main network's SwiGLU MLPs: hidden units are added by copying randomly chosen existing
    units (their gate and up rows) and halving the copied units' down columns between original and copy, which keeps
    the function exactly; then noise (x the rows' std) on the copies' gate / up rows breaks the symmetry."""
    torch.manual_seed(a.seed)
    model, ck = ex20.load(a.src)
    cfg = dict(ck["cfg"])
    old_h = model.main[0].mlp.gate.weight.shape[0]
    cfg["main_mlp"] = a.hidden
    wide = ex20.build(cfg)
    sd_old, sd_new = model.state_dict(), wide.state_dict()
    for k in sd_new:
        if not (k.startswith("main.") and ".mlp." in k):
            sd_new[k] = sd_old[k].clone()
    extra = a.hidden - old_h
    for i in range(cfg["n_main"]):
        src = torch.randint(0, old_h, (extra,))
        g, u, dn = (sd_old[f"main.{i}.mlp.{n}.weight"] for n in ("gate", "up", "down"))
        counts = torch.bincount(src, minlength=old_h).float() + 1  # copies per original unit, itself included
        new_g, new_u = torch.cat([g, g[src]]), torch.cat([u, u[src]])
        new_g[old_h:] += a.noise * g.std() * torch.randn_like(new_g[old_h:])
        new_u[old_h:] += a.noise * u.std() * torch.randn_like(new_u[old_h:])
        split = dn / counts[None]  # each unit's outgoing weight shared equally among it and its copies
        sd_new[f"main.{i}.mlp.gate.weight"], sd_new[f"main.{i}.mlp.up.weight"] = new_g, new_u
        sd_new[f"main.{i}.mlp.down.weight"] = torch.cat([split, split[:, src]], 1)
    wide.load_state_dict(sd_new)
    model.eval()
    wide.eval()
    x = torch.tensor([list(W.test_set(0)[0].question.encode())])
    with torch.no_grad():
        diff = (wide(x)[0] - model(x)[0]).abs().max().item()
    n_old, n_new = (sum(p.numel() for p in m.parameters()) for m in (model, wide))
    cfg["widened"] = {"from": a.src, "main_mlp": [old_h, a.hidden], "params": [n_old, n_new], "noise": a.noise,
                      "max_logit_diff": diff}  # fmt: skip
    torch.save({"cfg": cfg, "state": wide.state_dict(), "step": ck.get("step", 0), "log": ck.get("log", [])}, a.out)
    print(json.dumps({"widened": a.out, **cfg["widened"]}), flush=True)


STAGES = (("s1", "1 pretrain"), ("s2", "2 mid-train (long context)"), ("s3a", "3a instruct + general tools"),
          ("s3b", "3b check-tool SFT"), ("s4", "4 GRPO"))  # fmt: skip


def cmd_pipeline(a) -> None:
    """All stages in order (a stage whose checkpoint exists is skipped), then the summary table."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = {k: str(out / f"{k}.pt") for k, _ in STAGES}
    ns = argparse.Namespace
    sft = {"steps": 0, "log_every": 250, "scratch": False, "worked": False, "self_fix": None, "wrong_first": None}
    grow = {"init_noise": 0.0, "noise_range": [0.05, 0.10], "seed": 0, "duplicate": False}  # Kenneth's noise init
    if not Path(f["s1"]).exists():
        cmd_pretrain(ns(out=f["s1"], steps=0, log_every=1000, compile=False, size=a.size))
    if not Path(f["s2"]).exists():
        cmd_midtrain(ns(src=f["s1"], out=f["s2"], steps=0, log_every=500))
    s3_src = f["s2"]
    if a.grow == "early":  # grow after stage 2: SFT and GRPO train the grown model
        s3_src = str(out / "s2_grown.pt")
        if not Path(s3_src).exists():
            cmd_grow(ns(src=f["s2"], out=s3_src, **grow))
    if not Path(f["s3a"]).exists():
        cmd_sft(ns(src=s3_src, out=f["s3a"], kind="general", **sft))
    if not Path(f["s3b"]).exists():
        cmd_sft(ns(src=f["s3a"], out=f["s3b"], kind="check", **sft))
    s4_src = f["s3b"]
    if a.grow == "late":  # grow right before GRPO: SFT runs on the small model
        s4_src = str(out / "s3b_grown.pt")
        if not Path(s4_src).exists():
            cmd_grow(ns(src=f["s3b"], out=s4_src, **grow))
    if not Path(f["s4"]).exists():
        cmd_grpo(ns(src=s4_src, out=f["s4"], steps=a.grpo_steps, log_every=20, overlap=a.overlap))
    cmd_summary(ns(dir=a.out))


def cmd_summary(a) -> None:
    """The one table: each stage's training cost next to what it bought, all measured on the engine."""
    from collections import Counter

    d = Path(a.dir)
    keys = {"s1": "pretrain", "s2": "midtrain", "s3a": "sft", "s3b": "sft", "s4": "grpo"}
    mean = lambda e, m: " / ".join(f"{100 * sum(e[f'{t}/L{k}'].get(m, 0) for t in W.TASKS) / len(W.TASKS):.0f}"
                                   for k in range(4))  # fmt: skip
    print("| stage | wall min | GPU kJ | peak VRAM GB | result |")
    print("|---|---|---|---|---|")
    for k, name in STAGES:
        if not (d / f"{k}.pt").exists():
            continue
        c = torch.load(d / f"{k}.pt", weights_only=False)["cfg"]
        r = c[keys[k]]
        ev_path = d / f"{k}.eval3.json"
        if k == "s1":
            res = f"bpb WikiText {r['bpb_wikitext']:.2f}, world prose {r['bpb_world_prose']:.2f}"
        elif k == "s2":
            res = (f"bpb at 4-8 KB: WikiText {r['by_position_wikitext']['4096-8192']:.2f}, world prose "
                   f"{r['by_position_world_prose']['4096-8192']:.2f}")  # fmt: skip
        elif ev_path.exists():
            e = json.loads(ev_path.read_text())
            res = (
                f"answers {mean(e, 'acc')} %, instructions {mean(e, 'instruct')} %, general tools "
                f"{mean(e, 'tools')} %, {e['_calls_per_episode']:.1f} calls, {e['_us_per_episode'] / 1e3:.1f} ms"
            )
        else:
            res = ""
        print(f"| {name} | {r['wall_s'] / 60:.1f} | {r['gpu_energy_kj']:.0f} | "
              f"{r.get('peak_vram_mib', r.get('gpu_peak_alloc_mib', 0)) / 1024:.1f} | {res} |")  # fmt: skip
    base = []
    for lv in range(4):
        accs = []
        for t in W.TASKS:
            ps = [p for p in W.test_set(lv) if p.task == t]
            top = Counter(p.answer for p in ps).most_common(1)[0][0]
            accs.append(sum(W.score(p, top) >= 1 for p in ps) / len(ps))
        base.append(f"{100 * sum(accs) / len(accs):.0f}")
    print(f"| always the most common answer | | | | answers {' / '.join(base)} % |")
    print("\n(task mean at levels L0 / L1 / L2 / L3, L3 never trained; engine W8A8, one core)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ng = sub.add_parser("ngram-build", help="exact-key word n-gram tables for SpaceHNetConfig.ngram_table")
    ng.add_argument("out")
    ng.add_argument("--k1", type=int, default=32768, help="unigram entries")
    ng.add_argument("--k2", type=int, default=65536, help="bigram entries")
    ng.add_argument("--max-mb", type=int, default=64, help="corpus bytes counted (MB)")
    ng.add_argument("--tools", action="store_true", help="also count the Hermes tool-calling train split")
    ng.add_argument("--align", default="start")
    ng.add_argument("--max-patch", type=int, default=16)
    p = sub.add_parser("pretrain", help="stage 1")
    p.add_argument("out")
    p.add_argument("--steps", type=int, default=0, help="default: 100 bytes per parameter")
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--size", choices=sorted(SIZES), default="base")
    p.add_argument("--fast", action="store_true", help="bf16 + torch.compile + 256 KB steps (use the fast extra)")
    p.add_argument("--bytes-per-param", type=float, default=0)
    p.add_argument("--tools-frac", type=float, default=0, help="share of rows from lilbits.tool_corpus (Hermes FC)")
    p.add_argument("--length-curriculum", action="store_true",
                   help="stages 1 + 2 as one run: windows grow from 1 KB to 16 KB (LENGTH_CURRICULUM)")
    p.add_argument("--lr", type=float, default=0)
    p.add_argument("--patching", choices=("space", "learned"), default="space",
                   help="learned: H-Net dynamic chunking (router + ratio loss + smoothing) instead of the space rule")
    p.add_argument("--ratio-weight", type=float, default=0, help="with --patching learned (default 0.03)")
    p.add_argument("--set", nargs="*", action="extend", help="model config overrides, e.g. n_enc=2 align=end max_patch=12 (repeatable)")
    p.add_argument("--warmup", type=float, default=0, help="warmup fraction of steps (default 0.05)")
    p.add_argument("--think-pretrain", type=int, nargs="+", help="thought counts sampled per micro-batch, e.g. 0 4 8")
    p.add_argument("--pk-decodable", action="store_true", help="with --set pk_mem=N: train the memory decodable (example 29)")
    p.add_argument("--muon-wd", type=float, default=None, help="weight decay on the Muon matrices (default --wd)")
    p.add_argument("--optim", choices=("adamw", "muon_ds"), default="adamw",
                   help="muon_ds: DeepSeek-V4 Muon on the 2D block matrices, AdamW on the rest")
    m = sub.add_parser("midtrain", help="stage 2")
    m.add_argument("src")
    m.add_argument("out")
    m.add_argument("--steps", type=int, default=0)
    m.add_argument("--log-every", type=int, default=250)
    m.add_argument("--fast", action="store_true", help="bf16 + torch.compile + 256 KB steps")
    m.add_argument("--mbytes", type=float, default=0, help="with --fast: training bytes in MB (default: as stage 2)")
    tu = sub.add_parser("tune", help="memory probe (mem) or lr range test (lr) for --fast stage 1")
    tu.add_argument("what", choices=("mem", "lr"))
    tu.add_argument("--size", choices=sorted(SIZES), default="10m")
    tu.add_argument("--budget", type=float, default=14.0, help="mem: peak GB allowed (eager; compiled uses less)")
    tu.add_argument("--steps", type=int, default=300)
    tu.add_argument("--micro-kb", type=int, default=0)
    tu.add_argument("--windows", type=int, nargs="*", help="mem: window lengths (default: stage 1's)")
    tb = sub.add_parser("testbpb", help="bpb on the whole WikiText-103 test split")
    tb.add_argument("ckpts", nargs="+")
    tb.add_argument("--window", type=int, default=4096)
    tb.add_argument("--tools", action="store_true", help="score the Hermes function-calling test split instead")
    th = sub.add_parser("think", help="latent-reasoning SFT on direct answers, then accuracy per effort")
    th.add_argument("src")
    th.add_argument("out")
    th.add_argument("--think-ks", type=int, nargs="+", default=[0, 4, 8, 16], help="thought steps sampled per batch")
    th.add_argument("--steps", type=int, default=0)
    th.add_argument("--n-per-task", type=int, default=3000)
    th.add_argument("--eval-n", type=int, default=100)
    th.add_argument("--log-every", type=int, default=100)
    th.add_argument("--efforts", nargs="*", choices=list(EFFORTS), help="efforts to evaluate (default all)")
    th.add_argument("--trace", action="store_true", help="thoughts supervised to decode the worked trace + halt head")
    th.add_argument("--no-think", action="store_true", help="no thinking parts (any architecture): SFT + off eval")
    th.add_argument("--seed", type=int, help="SFT seed (batch order), default S3's")
    th.add_argument("--copy", action="store_true", help="add the word-level copy head (copy_loss, copy_answer eval)")
    th.add_argument("--tasks", choices=("world", "wide", "needle"), default="world",
                    help="wide: the 14-task benchmark; needle: needle_haystack only")
    f = sub.add_parser("sft", help="stage 3")
    f.add_argument("src", nargs="?")
    f.add_argument("out")
    f.add_argument("--scratch", action="store_true", help="control: no stages 1-2")
    f.add_argument("--fast", action="store_true", help="bf16 autocast + GPU memory cap")
    f.add_argument("--repair", action="store_true", help="3b: near miss -> 'n broken: <what>' -> the repair")
    f.add_argument(
        "--kind",
        default="check",
        choices=["general", "check"],
        help="general: 3a, instructions + general tools; check: 3b, the task tool (+20% 3a replay)",
    )
    f.add_argument("--worked", action="store_true", help="first version: worked-solution episodes instead")
    f.add_argument("--self-fix", help="add self-correction episodes from this checkpoint's own failed attempts")
    f.add_argument("--wrong-first", type=float, help=f"share of rejected-guess episodes (default {S3['wrong_first']})")
    f.add_argument("--steps", type=int, default=0)
    f.add_argument("--log-every", type=int, default=250)
    f.add_argument("--think-ks", type=int, nargs="+", help="latent thinking: thought steps sampled per batch")
    f.add_argument("--think-eval", type=int, default=8, help="thought steps for the engine evals (with --think-ks)")
    f.add_argument("--optim", choices=("adamw", "muon_ds"), default="adamw")
    f.add_argument("--trace", action="store_true", help="3b tool episodes think their worked trace (+ halt head)")
    f.add_argument("--lr", type=float, default=0, help=f"peak lr (default {S3['lr']})")
    g = sub.add_parser("grpo", help="stage 4")
    g.add_argument("src")
    g.add_argument("out")
    g.add_argument("--steps", type=int, default=0)
    g.add_argument("--log-every", type=int, default=10)
    g.add_argument("--train-new", action="store_true", help="train only the blocks `grow` added")
    g.add_argument("--overlap", action="store_true", help="sample step t+1 on the CPU while the GPU trains step t")
    g.add_argument("--fast", action="store_true", help="bf16 forward passes, 32 KB micro-batches, GPU memory cap")
    g.add_argument("--repeat-cost", type=float, help="reward penalty per tool call identical to an earlier one")
    g.add_argument("--think", type=int, help="thought steps in rollouts and torch passes (default: the checkpoint's)")
    g.add_argument("--optim", choices=("adamw", "muon_ds"), default="adamw")
    c = sub.add_parser("compare", help="engine A/B of two agent checkpoints (McNemar)")
    c.add_argument("a")
    c.add_argument("b")
    gw = sub.add_parser("grow", help="double the H-Net main network's depth with identity-initialized blocks")
    gw.add_argument("src")
    gw.add_argument("out")
    gw.add_argument("--init-noise", type=float, default=0.01, help="scale of the new blocks' output projections")
    gw.add_argument("--noise-range", type=float, nargs=2, help="instead: output weights = random sign x U(lo, hi)")
    gw.add_argument("--seed", type=int, default=0)
    gw.add_argument(
        "--duplicate", action="store_true", help="instead: each new block is a copy of the trained one before it"
    )
    pt = sub.add_parser("perturb", help="shrink and perturb a checkpoint")
    pt.add_argument("src")
    pt.add_argument("out")
    pt.add_argument("--shrink", type=float, default=0.8)
    pt.add_argument("--noise", type=float, default=0.1, help="x a fresh random init of each weight matrix")
    pt.add_argument("--old-only", action="store_true", help="leave the blocks `grow` added untouched")
    pt.add_argument("--seed", type=int, default=0)
    wd = sub.add_parser("widen", help="Net2Wider on the main network's MLPs")
    wd.add_argument("src")
    wd.add_argument("out")
    wd.add_argument("--hidden", type=int, default=384)
    wd.add_argument("--noise", type=float, default=0.01, help="x the row std, on the copied units")
    wd.add_argument("--seed", type=int, default=0)
    pp = sub.add_parser("pipeline", help="stages 1-4 in order, then the summary table")
    pp.add_argument("out")
    pp.add_argument("--size", choices=sorted(SIZES), default="base")
    pp.add_argument("--grow", choices=("none", "early", "late"), default="none",
                    help="double the main network after stage 2 (early) or after stage 3b (late)")
    pp.add_argument("--grpo-steps", type=int, default=0, help="default: S4 steps")
    pp.add_argument("--overlap", action="store_true", help="GRPO: sample the next step while training this one")
    sm = sub.add_parser("summary", help="the summary table of a pipeline directory")
    sm.add_argument("dir")
    e = sub.add_parser("eval", help="engine eval of an agent checkpoint (stage 3 / 4)")
    e.add_argument("ckpt")
    a = ap.parse_args()
    if a.cmd == "eval":
        report_agent(a.ckpt, Path(a.ckpt).stem)
        return
    cmds = {"ngram-build": cmd_ngram_build, "pretrain": cmd_pretrain, "midtrain": cmd_midtrain, "sft": cmd_sft, "think": cmd_think, "grpo": cmd_grpo,
            "compare": cmd_compare, "pipeline": cmd_pipeline, "summary": cmd_summary, "grow": cmd_grow,
            "perturb": cmd_perturb, "widen": cmd_widen, "testbpb": cmd_testbpb, "tune": cmd_tune}  # fmt: skip
    cmds[a.cmd](a)


if __name__ == "__main__":
    main()
