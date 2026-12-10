"""Retrieved entries read back as text: top-k lookup, then the entries' bytes go through the model like input.

Example 28 added each entry to the model as one vector, which cannot carry the exact bytes of a name the model never
wrote (link 0.2% on unseen names) and did not chain two hops (3%). Here the lookup only *selects* entries; their text
is then inserted into the stream inside a memory span, so the GDN reads them at full fidelity:

    \x01Complete: the friend of Ross adores\x05\x02 [mem Ross friend = Ana; Kai boss = Lee; ...] [mem Ana adores =
    pandas; ...] pandas\x05

Two lookup rounds per question. Round 1's query is the main network's output at the space before the first span (it
has read the question); round 2's query is the output at the space before the second span (it has also read the first
span, so it can ask for "Ana adores"). Keys are the entries' key text encoded by the model (byte encoder, up-projected)
and projected; queries are projected main outputs; each round inserts its top-k entries. Training: the language-model
loss on the answer, with the gold entry of each round shuffled among k - 1 distractors in its span, plus a contrastive
retrieval loss (each round's query must score its gold key above every other key in the step's table). Fresh world
every step (example 28's), evaluation on names never seen in training.

    uv run --extra fast python examples/30_text_retrieval.py runs/par/h8/s12.pt runs/textret/a
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

_spec = importlib.util.spec_from_file_location("ex28", Path(__file__).with_name("28_looped_memory.py"))
ex28 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex28)
ex25, ex20, ex26 = ex28.ex25, ex28.ex20, ex28.ex26

from lilbits import agent_world as W  # noqa: E402


class Retriever(nn.Module):
    def __init__(self, d: int, dk: int = 128):
        super().__init__()
        self.q = nn.Linear(d, dk, bias=False)
        self.k = nn.Linear(d, dk, bias=False)
        self.scale = nn.Parameter(torch.tensor(10.0))


def entry_text(k: str, v: str) -> str:
    return f"{k} = {v}"


def span(entries: list[tuple[str, str]]) -> str:
    return " [mem " + "; ".join(entry_text(k, v) for k, v in entries) + "]"


class Tap:
    """Captures the main network's output (B, n, d) on every forward."""

    def __init__(self, model):
        self.z = None
        model.main[-1].register_forward_hook(lambda m, i, o: setattr(self, "z", o[0]))


def query_at(model, tap, x: torch.Tensor, pos: list[int]) -> torch.Tensor:
    """Main output at the patch whose step is at byte pos[b] (a space, so a patch starts there). (B, d)."""
    pid = model.boundaries(x).long().cumsum(1) - 1
    p = pid[torch.arange(len(x), device=x.device), torch.tensor(pos, device=x.device)]
    return tap.z[torch.arange(len(x), device=x.device), p]


def keys_of(model, ret, keys: list[str]) -> torch.Tensor:
    return F.normalize(ret.k(ex25.encode_values(model, [k.encode() for k in keys]).float()), dim=-1)


def scores(ret, z: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    return ret.scale * F.normalize(ret.q(z.float()), dim=-1) @ K.T


def needs(q) -> list[str]:
    """The gold key of round 1 and round 2 (one-hop / link questions: the same entry twice)."""
    return [q[3][0], q[3][1] if len(q[3]) > 1 else q[3][0]]


def build_row(q, ents: dict, rng: random.Random, k: int, keys: list[str]):
    """Training sequence with gold entries among random distractors; the two query positions."""
    prompt = W.USER + q[1] + W.END + W.ASSISTANT
    spans, pos, cur = [], [], prompt
    for g in needs(q):
        dis = rng.sample([kk for kk in keys if kk != g], k - 1)
        es = [(kk, ents[kk]) for kk in dis] + [(g, ents[g])]
        rng.shuffle(es)
        pos.append(len(cur.encode()))  # the span's leading space
        cur += span(es)
    return W._turns([(cur, False), (" " + q[2] + W.END, True)]), pos


@torch.no_grad()
def answer(model, tap, ret, q, K: torch.Tensor, keys: list[str], ents: dict, k: int, dev) -> tuple[str, list[bool]]:
    cur = (W.USER + q[1] + W.END + W.ASSISTANT).encode()
    hits = []
    for g in needs(q):
        x = torch.tensor([list(cur + b" ")], device=dev)
        model(x)
        z = query_at(model, tap, x, [len(cur)])
        top = scores(ret, z, K)[0].topk(k).indices.tolist()
        hits.append(keys.index(g) in top)
        cur += span([(keys[i], ents[keys[i]]) for i in top]).encode()
    cur += b" "
    out = bytearray()
    for _ in range(16):
        x = torch.tensor([list(cur + bytes(out))], device=dev)
        b = int(model(x)[0][0, -1].argmax())
        if b == ord(W.END):
            break
        out.append(b)
    return out.decode(errors="replace"), hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--negatives", type=int, default=256)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--ret-w", type=float, default=0.3)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--eval-table", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=250)
    a = ap.parse_args()
    from reasoning_gym.cognition import needle_data as d

    r = random.Random(0)
    all_names = r.sample([n for n in d.NAMES if " " not in n and n.isalpha()], 1200)
    names, new_names = all_names[:1000], all_names[1000:]
    verbs = [v for v in d.VERBS if " " not in v]
    things = [s for s in d.SUBJECTS if " " not in s]
    dev = ex20.device()
    ck = torch.load(a.src, weights_only=False, map_location="cpu")
    model = ex20.build(ck["cfg"])
    model.load_state_dict(ck["state"])
    model.ret = Retriever(model.cfg.d_main)
    model = model.to(dev)
    dev = next(model.parameters()).device
    tap = Tap(model)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    rng = random.Random(1)
    t0, log = time.perf_counter(), []
    model.train()
    for step in range(1, a.steps + 1):
        qs, ents = ex28.world(rng, names, verbs, things, a.rows)
        _, noise = ex28.world(rng, names, verbs, things, a.negatives)
        for kk, v in noise.items():
            ents.setdefault(kk, v)
        keys = list(ents)
        built = [build_row(q, ents, rng, a.k, keys) for q in qs]
        L = max(len(b) for (b, _), _ in built)
        x = torch.zeros(len(built), L, dtype=torch.long)
        msk = torch.zeros(len(built), L - 1)
        for i, ((b, mk), _) in enumerate(built):
            x[i, : len(b)] = torch.tensor(list(b))
            msk[i, : len(b) - 1] = torch.tensor(mk[1:], dtype=torch.float)
        x, msk = x.to(dev), msk.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            logits = model(x[:, :-1])[0]
            ce = F.cross_entropy(logits.float().transpose(1, 2), x[:, 1:], reduction="none")
            lm = (ce * msk).sum() / msk.sum()
            K = keys_of(model, model.ret, keys)
            ret_loss = 0.0
            for rd in range(2):
                z = query_at(model, tap, x[:, :-1], [p[rd] for _, p in built])
                gold = torch.tensor([keys.index(needs(q)[rd]) for q in qs], device=dev)
                ret_loss = ret_loss + F.cross_entropy(scores(model.ret, z, K), gold) / 2
            loss = lm + a.ret_w * ret_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, step / 100) * max(0.1, 1 - step / a.steps)
        opt.step()
        if step % a.log_every == 0:
            row = {"step": step, "lm": round(lm.item(), 4), "ret": round(float(ret_loss), 4),
                   "s": round(time.perf_counter() - t0)}  # fmt: skip
            log.append(row)
            print(json.dumps(row), flush=True)

    model.eval()
    res = {}
    for which, ev in (("new_names", new_names), ("known_names", names)):
        re = random.Random(2)
        qs, ents = ex28.world(re, ev, verbs, things, a.n_eval)
        _, noise = ex28.world(re, ev, verbs, things, a.eval_table)
        for kk, v in noise.items():
            ents.setdefault(kk, v)
        keys = list(ents)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            K = torch.cat([keys_of(model, model.ret, keys[i : i + 2048]) for i in range(0, len(keys), 2048)])
            outs = [answer(model, tap, model.ret, q, K, keys, ents, a.k, dev) for q in qs]
        for kind in ("hop2", "hop1", "link"):
            idx = [i for i, q in enumerate(qs) if q[0] == kind]
            res[f"{which}_{kind}"] = round(sum(outs[i][0] == qs[i][2] for i in idx) / max(1, len(idx)), 4)
            res[f"{which}_{kind}_recall_r1"] = round(sum(outs[i][1][0] for i in idx) / max(1, len(idx)), 4)
            res[f"{which}_{kind}_recall_r2"] = round(sum(outs[i][1][1] for i in idx) / max(1, len(idx)), 4)
        res[f"{which}_entries"] = len(keys)
        print(json.dumps({k: v for k, v in res.items() if k.startswith(which)}), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.out, "result.json").write_text(json.dumps({"args": vars(a), "result": res, "log": log}, indent=1))


if __name__ == "__main__":
    main()
