"""One trained, decodable memory: a product-key memory filled by gradient, whose entries decode to text.

Long-term memory populated by training, like MoE experts or n-gram tables (Meta's memory layers, Lample et al.'s
product keys), with one requirement those lack: every entry must decode back to text, so the memory can be audited
and expanded by writing text. SpaceHNetConfig.pk_mem adds the memory after main block pk_layer (65,536 entries at
pk_mem 256; 4 heads x top-8 reads per patch, each from 2 x 256 half-key scores). Its values live in the main input
space, where the byte encoder puts text, so a value can be rendered to bytes and text can be encoded into a value.

Continued pretraining of the 8-head 10M base on WikiText-103, same steps and data for every arm:
    control     no memory
    mem_free    the memory, values trained freely (plus the renderer's training, which every memory arm has)
    mem_dec     the memory + a cycle loss: render sampled values to text, re-encode the text, pull each value
                toward its text's encoding, so values stay on the "means some text" side
The renderer (a linear map into the model's existing render path, the byte encoder / decoder) is trained on words from
the batch: encode(word) -> the word's bytes. Measured: held-out bpb; bpb with the memory off; and decodability:
cosine(value, encode(render(value))) over the most-used entries, and bpb when every value is replaced by the encoding
of its own decoded text (the memory as its audit text alone). Prints sample decoded entries.

    uv run --extra fast python examples/29_decodable_memory.py runs/par/h8/s12.pt runs/pkmem/a
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

_spec = importlib.util.spec_from_file_location("ex20", Path(__file__).with_name("20_wikitext_reasoning_gym.py"))
_argv, sys.argv = sys.argv, [sys.argv[0]]
ex20 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex20)
sys.argv = _argv

from lilbits.corpus import CorpusBytes  # noqa: E402
from lilbits.models.space_hnet import _run  # noqa: E402


def encode_text(model, texts: list[bytes]) -> torch.Tensor:
    """Text -> the main input space: byte encoder over " text ", state after the last byte, up-projected. (N, d)."""
    dev = next(model.parameters()).device
    seqs = [b" " + t + b" " for t in texts]
    L = max(map(len, seqs))
    x = torch.zeros(len(seqs), L, dtype=torch.long, device=dev)
    for i, s in enumerate(seqs):
        x[i, : len(s)] = torch.tensor(list(s), device=dev)
    last = torch.tensor([len(s) - 1 for s in seqs], device=dev)
    h, _ = _run(model.encoder, model._embed(x), None)
    return model.up(model.n_up(h[torch.arange(len(seqs), device=dev), last]))


def render_loss(model, words: list[bytes]) -> torch.Tensor:
    """Train the renderer: encode(word) -> the word's bytes then a space."""
    dev = next(model.parameters()).device
    u = encode_text(model, words).detach()
    L = max(map(len, words)) + 1
    w = torch.full((len(words), L), 32, dtype=torch.long, device=dev)
    m = torch.zeros(len(words), L, device=dev)
    for i, t in enumerate(words):
        w[i, : len(t)] = torch.tensor(list(t), device=dev)
        m[i, : len(t) + 1] = 1
    lg = model.render_logits(model.pk_render(u), w[:, :-1])  # targets w[:, 0..L-1]
    ce = F.cross_entropy(lg.float().transpose(1, 2), w, reduction="none")
    return (ce * m).sum() / m.sum()


@torch.no_grad()
def render(model, v: torch.Tensor, max_len: int = 12) -> list[bytes]:
    out = []
    for c in v.split(4096):
        out += model.render(model.pk_render(c), max_len=max_len)
    return out


def words_of(x: torch.Tensor, rng: random.Random, n: int) -> list[bytes]:
    """n words (2-12 letters) from a batch of byte rows."""
    raw = bytes(x[: min(8, len(x))].flatten().tolist()).split()
    ws = [w for w in raw if 2 <= len(w) <= 12 and w.isalpha()]
    return rng.sample(ws, min(n, len(ws))) if ws else [b"the"]


@torch.no_grad()
def decodability(model, rows, dev, n_top: int = 1024) -> dict:
    """Usage over held-out rows; for the most-used entries: decoded text, cos(value, encode(text)); bpb with every
    value replaced by the encoding of its decoded text, and with the memory off."""
    pk = model.pk
    counts = torch.zeros(pk.values.num_embeddings, device=dev)
    model.eval()
    for x in rows.split(64):
        model(x[:, :-1].to(dev))
        counts += torch.bincount(pk.last_ids.flatten(), minlength=len(counts)).float()
    top = counts.topk(n_top).indices
    V = pk.values.weight
    texts = render(model, V[top])
    enc = encode_text(model, [t or b"?" for t in texts])
    cos = F.cosine_similarity(V[top].float(), enc.float(), dim=-1)
    res = {"entries_used": int((counts > 0).sum()), "entries": len(counts),
           "top_cos_mean": cos.mean().item(), "top_cos_gt_0.8": (cos > 0.8).float().mean().item(),
           "top_empty_text": sum(not t for t in texts) / len(texts),
           "samples": [(t.decode(errors="replace"), round(c, 3), int(counts[i]))
                       for t, c, i in list(zip(texts, cos.tolist(), top.tolist()))[:40]]}  # fmt: skip
    b_full, _ = ex20.torch_bpb(model, rows, dev)
    # the memory as its audit text alone: every value <- encode(render(value))
    old = V.data.clone()
    all_texts = render(model, V)
    for i in range(0, len(all_texts), 4096):
        V.data[i : i + 4096] = encode_text(model, [t or b"?" for t in all_texts[i : i + 4096]]).to(V.dtype)
    res["bpb_text_only_memory"], _ = ex20.torch_bpb(model, rows, dev)
    V.data.copy_(old)
    w = pk.out.weight.data.clone()
    pk.out.weight.data.zero_()
    res["bpb_memory_off"], _ = ex20.torch_bpb(model, rows, dev)
    pk.out.weight.data.copy_(w)
    res["bpb"] = b_full
    model.train()
    return res


def run(a, arm: str, ck, data, rows) -> dict:
    dev = ex20.device()
    cfg = dict(ck["cfg"])
    if arm != "control":
        cfg.update(pk_mem=a.n_sub, pk_layer=a.layer, pk_heads=a.heads, pk_topk=a.topk)
    torch.manual_seed(0)
    model = ex20.build(cfg)
    missing, unexpected = model.load_state_dict(ck["state"], strict=False)
    assert not unexpected and all(k.startswith("pk.") for k in missing), (missing, unexpected)
    if model.pk is not None:
        model.pk_render = nn.Linear(cfg["d_main"], cfg["d_main"])
    model = model.to(dev)
    vals = [p for n, p in model.named_parameters() if n == "pk.values.weight"]
    rest = [p for n, p in model.named_parameters() if n != "pk.values.weight"]
    groups = [{"params": rest, "lr": a.lr, "weight_decay": 0.01, "base": a.lr}]
    if vals:
        groups.append({"params": vals, "lr": a.value_lr, "weight_decay": 0.0, "base": a.value_lr})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))
    g = torch.Generator(device=dev).manual_seed(1)
    rng = random.Random(1)
    b0, _ = ex20.torch_bpb(model, rows[:64], dev)
    print(json.dumps({"arm": arm, "step": 0, "eval64_bpb": round(b0, 4)}), flush=True)
    t0, log, losses = time.perf_counter(), [], []
    for step in range(1, a.steps + 1):
        ix = torch.randint(0, len(data) - a.seq - 1, (a.batch, 1), device=dev, generator=g)
        x = data[ix + torch.arange(a.seq + 1, device=dev)].long()
        for grp in opt.param_groups:
            grp["lr"] = grp["base"] * min(1.0, step / 100) * 0.5 * (1 + math.cos(math.pi * step / a.steps))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
            loss, _ = model.loss(x)
            extra = {}
            if model.pk is not None and step % a.aux_every == 0:
                rl = render_loss(model, words_of(x, rng, 256))
                extra["render"] = rl.item()
                loss = loss + a.render_w * rl
                if arm == "mem_dec":  # cycle: value -> text -> encoding; pull the value toward it
                    ids = model.pk.last_ids.flatten().unique()
                    ids = ids[torch.randperm(len(ids), device=dev)[: a.cycle_n]]
                    v = model.pk.values(ids).float()
                    with torch.no_grad():
                        u = encode_text(model, [t or b"?" for t in render(model, v.detach())]).float()
                    cyc = ((v - u) ** 2).sum(-1).mean() / (u**2).sum(-1).mean()
                    extra["cycle"] = cyc.item()
                    loss = loss + a.cycle_w * cyc
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
        if step % a.log_every == 0:
            e, _ = ex20.torch_bpb(model, rows[:64], dev)
            row = {"arm": arm, "step": step, "loss": round(sum(losses) / len(losses), 4), "eval64_bpb": round(e, 4),
                   **{k: round(v, 4) for k, v in extra.items()}, "s": round(time.perf_counter() - t0)}  # fmt: skip
            log.append(row)
            print(json.dumps(row), flush=True)
            losses = []
    if model.pk is not None:
        res = decodability(model, rows, dev)
    else:
        res = {"bpb": ex20.torch_bpb(model, rows, dev)[0]}
    res["train_s"] = round(time.perf_counter() - t0)
    print(json.dumps({"arm": arm, **{k: v for k, v in res.items() if k != "samples"}}), flush=True)
    if "samples" in res:
        print(json.dumps({"arm": arm, "samples": res["samples"][:20]}), flush=True)
    return {"result": res, "log": log}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--arms", default="control,mem_free,mem_dec")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--value-lr", type=float, default=3e-3)
    ap.add_argument("--n-sub", type=int, default=256)
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--aux-every", type=int, default=4)
    ap.add_argument("--render-w", type=float, default=0.1)
    ap.add_argument("--cycle-w", type=float, default=1.0)
    ap.add_argument("--cycle-n", type=int, default=512)
    ap.add_argument("--log-every", type=int, default=500)
    a = ap.parse_args()
    ck = torch.load(a.src, weights_only=False, map_location="cpu")
    dev = ex20.device()
    data = CorpusBytes("train", source="wikitext103").data.to(dev)
    rows = ex20.eval_rows()
    out = {"args": vars(a)}
    for arm in a.arms.split(","):
        out[arm] = run(a, arm, ck, data, rows)
        Path(a.out).mkdir(parents=True, exist_ok=True)
        Path(a.out, "result.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
