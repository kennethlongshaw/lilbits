"""Transition memory: one editable key -> value table holds both facts and procedures (state machines).

Proof of concept for "memory as a transition table" (examples/25_fact_memory.py is the facts-only version). Every
entry is key words -> answer text, read the same way: at the word boundary after the key, the model's own encoding of
the answer text (byte encoder state, up-projected) is added, gated, to the main network's input.

    fact        (Ross, adores)       -> "pandas"          two-word key, the answer ends the lookup
    transition  (M12, s3, 1)         -> "0 s5"            three-word key, the answer names the next state

A machine is a random Mealy machine (4-6 states, input and output bits). The question "Run M12 from s0 on 1 0 1" is
answered by a trace the model writes itself, one step per line,

    M12 s0 1 = 0 s4
    M12 s4 0 = 1 s2
    M12 s2 1 = 1 s2
    end s2

Writing "M12 s4 0 =" fires the key (M12, s4, 0); the table supplies "1 s2", which the model copies and which sets up the
next key. The machine lives only in the table, so running it means stepping through lookups. Evaluated, by exact
match of the whole trace, on
    train machines            (seen in SFT), inputs of trained lengths (1-6 bits)
    new machines              (written into the table after training)
    edited machines           (one transition of a trained machine changed after training; inputs that use it)
    long inputs               (new machines, 10-12 bits: does stepping hold beyond trained lengths)
    train machines, table off
plus the facts' accuracy in the same table (train / new).

    uv run --extra fast python examples/26_transition_memory.py runs/par/h8/s12.pt runs/trans/a
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

_spec = importlib.util.spec_from_file_location("ex25", Path(__file__).with_name("25_fact_memory.py"))
ex25 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex25)
ex20 = ex25.ex20

from lilbits import agent_world as W  # noqa: E402
from lilbits.models.ngram import pair_hash, pair_hashes, patch_word_hashes, word_hash  # noqa: E402


def key_hash(words: tuple[str, ...]) -> int:
    hs = [word_hash(w.encode()) for w in words]
    k = pair_hash(hs[0], hs[1])
    for h in hs[2:]:
        k = pair_hash(k, h)
    return k


class KVTable:
    """Exact word keys (2 or 3 words) -> answer text. Editable."""

    def __init__(self):
        self.val: dict[int, bytes] = {}

    def set(self, key: tuple[str, ...], value: str) -> None:
        self.val[key_hash(key)] = value.encode()

    def copy(self) -> "KVTable":
        t = KVTable()
        t.val = dict(self.val)
        return t


def kv_fn_for(model, table: KVTable):
    keys = torch.tensor(sorted(table.val), dtype=torch.long)
    texts = [table.val[k] for k in keys.tolist()]

    def fn(x, pid, n):
        dev = x.device
        wh = patch_word_hashes(x, pid, n)
        p1 = F.pad(wh, (1, 0))[:, :-1]
        p2 = F.pad(wh, (2, 0))[:, :-2]
        p3 = F.pad(wh, (3, 0))[:, :-3]
        kk = keys.to(dev)
        out = torch.zeros(*wh.shape, model.cfg.d_main, device=dev)
        k2 = pair_hashes(p2, p1)
        k3 = pair_hashes(pair_hashes(p3, p2), p1)
        found = torch.zeros_like(wh, dtype=torch.bool)
        idx = torch.zeros_like(wh)
        for k, ok in ((k3, (p3 != 0) & (p2 != 0) & (p1 != 0)), (k2, (p2 != 0) & (p1 != 0))):  # longest key first
            i = torch.searchsorted(kk, k).clamp_max(len(kk) - 1)
            hit = (kk[i] == k) & ok & ~found
            idx[hit] = i[hit]
            found |= hit
        if found.any():
            uniq, inv = idx[found].unique(return_inverse=True)
            vals = ex25.encode_values(model, [texts[j] for j in uniq.tolist()])
            out[found] = vals[inv].to(out.dtype)
        return out

    return fn


# ---------------------------------------------------------------- machines


RULES: dict | None = None  # --rules: a shared default machine stored as 2-word rules (state, bit) for any machine;
# each machine's table rows are only its overrides (machine, state, bit). Lookup tries the 3-word key first.


def make_rules(rng: random.Random, k: int = 6) -> dict:
    return {"n": k, "d": {(s, b): (rng.randint(0, 1), rng.randrange(k)) for s in range(k) for b in (0, 1)}}


def make_machines(rng: random.Random, names: list[str]) -> dict[str, dict]:
    ms = {}
    if RULES is not None:
        for nm in names:
            over = {sb: (rng.randint(0, 1), rng.randrange(RULES["n"])) for sb in rng.sample(sorted(RULES["d"]), 3)}
            ms[nm] = {"n": RULES["n"], "d": {**RULES["d"], **over}, "over": over}
        return ms
    for nm in names:
        k = rng.randint(4, 6)
        ms[nm] = {"n": k, "d": {(s, b): (rng.randint(0, 1), rng.randrange(k)) for s in range(k) for b in (0, 1)}}
    return ms


def rule_rows(r: dict):
    return [((f"s{s}", str(b)), f"{o} s{t}") for (s, b), (o, t) in r["d"].items()]


def machine_rows(nm: str, m: dict):
    if "over" in m:
        return [((nm, f"s{s}", str(b)), f"{o} s{t}") for (s, b), (o, t) in m["over"].items()]
    return [((nm, f"s{s}", str(b)), f"{o} s{t}") for (s, b), (o, t) in m["d"].items()]


TAPE = False  # --tape: each line ends with the input still to read, so the next bit is always the first one there


def trace(nm: str, m: dict, bits: list[int]) -> tuple[str, list[tuple[int, int]]]:
    s, lines, used = 0, [], []
    for i, b in enumerate(bits):
        o, t = m["d"][(s, b)]
        rest = " ".join(map(str, bits[i + 1 :])) or "-"
        lines.append(f"{nm} s{s} {b} = {o} s{t}" + (f" | {rest}" if TAPE else ""))
        used.append((s, b))
        s = t
    lines.append(f"end s{s}")
    return "\n".join(lines), used


def m_prompt(nm: str, bits: list[int]) -> str:
    return f"Run {nm} from s0 on " + " ".join(map(str, bits))


def f_prompt(name: str, verb: str) -> str:
    return f"Complete: {name} {verb}"


def episode(prompt: str, ans: str):
    return W._turns([(W.USER + prompt + W.END, False), (W.ASSISTANT + ans + W.END, True)])


@torch.no_grad()
def generate(model, prompts: list[str], max_new: int, bs: int = 128) -> list[str]:
    """Greedy, batched by equal prompt length (no padding needed)."""
    dev = next(model.parameters()).device
    enc = [(W.USER + p + W.END + W.ASSISTANT).encode() for p in prompts]
    out = [""] * len(prompts)
    groups: dict[int, list[int]] = {}
    for i, e in enumerate(enc):
        groups.setdefault(len(e), []).append(i)
    for ids_all in groups.values():
        for c in range(0, len(ids_all), bs):
            ids = ids_all[c : c + bs]
            x = torch.tensor([list(enc[i]) for i in ids], device=dev)
            gen = [bytearray() for _ in ids]
            done = torch.zeros(len(ids), dtype=torch.bool, device=dev)
            for _ in range(max_new):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    b = model(x)[0][:, -1].float().argmax(-1)
                done |= b == ord(W.END)
                for j in torch.nonzero(~done).flatten().tolist():
                    gen[j].append(int(b[j]))
                if bool(done.all()):
                    break
                x = torch.cat([x, b[:, None]], 1)
            for j, i in enumerate(ids):
                out[i] = gen[j].decode(errors="replace")
    return out


def acc(model, table, items, max_new) -> float:
    """items: (prompt, answer). Exact match."""
    model.fact_fn = kv_fn_for(model, table) if table is not None else None
    got = generate(model, [p for p, _ in items], max_new)
    return round(sum(g == a for g, (_, a) in zip(got, items)) / len(items), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--n-machines", type=int, default=300)
    ap.add_argument("--n-new-machines", type=int, default=100)
    ap.add_argument("--n-facts", type=int, default=1000, help="names (x3 facts each); 0 = machines only")
    ap.add_argument("--n-new-facts", type=int, default=200)
    ap.add_argument("--max-len", type=int, default=6)
    ap.add_argument("--rows", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--tape", action="store_true", help="write the remaining input on every trace line")
    ap.add_argument("--rules", action="store_true", help="machines = shared default rules + 3 overrides each")
    a = ap.parse_args()
    global TAPE, RULES
    TAPE = a.tape
    dev = ex20.device()
    ck = torch.load(a.src, weights_only=False, map_location=dev)
    model = ex20.build({**ck["cfg"], "fact_memory": True})
    missing, unexpected = model.load_state_dict(ck["state"], strict=False)
    assert not unexpected and all(k.startswith("fact_") for k in missing), (missing, unexpected)
    model = model.to(dev)
    dev = next(model.parameters()).device

    rng = random.Random(0)
    if a.rules:
        RULES = make_rules(random.Random(7))
    names = [f"M{i}" for i in rng.sample(range(10, 1000), a.n_machines + a.n_new_machines)]
    machines = make_machines(rng, names[: a.n_machines])
    new_machines = make_machines(rng, names[a.n_machines :])
    facts, new_facts, things = ex25.make_facts(0, a.n_facts, a.n_new_facts) if a.n_facts else ([], [], [])

    table = KVTable()
    if RULES is not None:
        for k, v in rule_rows(RULES):
            table.set(k, v)
    for nm, m in machines.items():
        for k, v in machine_rows(nm, m):
            table.set(k, v)
    for nm, v, th in facts:
        table.set((nm, v), th)
    full = table.copy()  # + entries written after training
    for nm, m in new_machines.items():
        for k, v in machine_rows(nm, m):
            full.set(k, v)
    for nm, v, th in new_facts:
        full.set((nm, v), th)
    print(json.dumps({"rows_train": len(table.val), "rows_full": len(full.val)}), flush=True)

    def m_item(r, nm, m, lo, hi):
        bits = [r.randint(0, 1) for _ in range(r.randint(lo, hi))]
        return m_prompt(nm, bits), trace(nm, m, bits)[0]

    mnames = list(machines)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    t0, log = time.perf_counter(), []
    model.train()
    for step in range(1, a.steps + 1):
        model.fact_fn = kv_fn_for(model, table)
        batch = []
        for _ in range(a.rows):
            if facts and rng.random() < 0.5:
                nm, v, th = rng.choice(facts)
                batch.append(episode(f_prompt(nm, v), th))
            else:
                nm = rng.choice(mnames)
                batch.append(episode(*m_item(rng, nm, machines[nm], 1, a.max_len)))
        L = max(len(b) for b, _ in batch)
        x = torch.zeros(len(batch), L, dtype=torch.long)
        msk = torch.zeros(len(batch), L - 1)
        for i, (b, mk) in enumerate(batch):
            x[i, : len(b)] = torch.tensor(list(b))
            msk[i, : len(b) - 1] = torch.tensor(mk[1:], dtype=torch.float)
        x, msk = x.to(dev), msk.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            logits = model(x[:, :-1])[0]
        ce = F.cross_entropy(logits.float().transpose(1, 2), x[:, 1:], reduction="none")
        loss = (ce * msk).sum() / msk.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, step / 100) * max(0.1, 1 - step / a.steps)
        opt.step()
        if step % 250 == 0:
            row = {"step": step, "loss": round(loss.item(), 4), "s": round(time.perf_counter() - t0)}
            log.append(row)
            print(json.dumps(row), flush=True)

    model.eval()
    re = random.Random(2)
    N = a.n_eval
    short_new = (44 if a.tape else 20) * a.max_len + 12
    tr = [m_item(re, nm, machines[nm], 1, a.max_len) for nm in re.choices(mnames, k=N)]
    nw = [m_item(re, nm, new_machines[nm], 1, a.max_len) for nm in re.choices(list(new_machines), k=N)]
    lg = [m_item(re, nm, new_machines[nm], 10, 12) for nm in re.choices(list(new_machines), k=N)]
    # edits: change one transition of a trained machine, ask on inputs whose run uses it
    etab, ed, ed_old = full.copy(), [], []
    for nm in re.sample(mnames, min(N, len(mnames))):
        m = machines[nm]
        for _ in range(200):
            bits = [re.randint(0, 1) for _ in range(re.randint(2, a.max_len))]
            _, used = trace(nm, m, bits)
            sb = re.choice(used)
            o, t = m["d"][sb]
            new = (1 - o, re.choice([u for u in range(m["n"]) if u != t]))
            m2 = {"n": m["n"], "d": {**m["d"], sb: new}}
            etab.set((nm, f"s{sb[0]}", str(sb[1])), f"{new[0]} s{new[1]}")
            ed.append((m_prompt(nm, bits), trace(nm, m2, bits)[0]))
            ed_old.append((m_prompt(nm, bits), trace(nm, m, bits)[0]))
            break
    rule_ed = rule_old = None
    if RULES is not None:  # edit one shared rule: every machine without its own override for it must follow
        sb = sorted(RULES["d"])[0]
        o, t = RULES["d"][sb]
        newv = (1 - o, (t + 1) % RULES["n"])
        rtab = full.copy()
        rtab.set((f"s{sb[0]}", str(sb[1])), f"{newv[0]} s{newv[1]}")
        rule_ed, rule_old = [], []
        pool = [nm for nm in mnames + list(new_machines) if sb not in machines.get(nm, new_machines.get(nm))["over"]]
        while len(rule_ed) < min(N, 200):
            nm = re.choice(pool)
            m = machines.get(nm) or new_machines[nm]
            bits = [re.randint(0, 1) for _ in range(re.randint(2, a.max_len))]
            if sb not in trace(nm, m, bits)[1]:
                continue
            m2 = {**m, "d": {**m["d"], sb: newv}}
            rule_ed.append((m_prompt(nm, bits), trace(nm, m2, bits)[0]))
            rule_old.append((m_prompt(nm, bits), trace(nm, m, bits)[0]))
    res = {
        "machines_train": acc(model, full, tr, short_new),
        "machines_new": acc(model, full, nw, short_new),
        "machines_edited": acc(model, etab, ed, short_new),
        "machines_edited_old_answer": acc(model, etab, ed_old, short_new),
        "machines_long_new": acc(model, full, lg, (44 if a.tape else 20) * 12 + 12),
        "machines_train_no_table": acc(model, None, tr, short_new),
    }
    if rule_ed:
        res["rule_edited"] = acc(model, rtab, rule_ed, short_new)
        res["rule_edited_old_answer"] = acc(model, rtab, rule_old, short_new)
    if facts:
        fe = lambda fs: [(f_prompt(nm, v), th) for nm, v, th in fs]  # noqa: E731
        res["facts_train"] = acc(model, full, fe(re.sample(facts, min(N, len(facts)))), 16)
        res["facts_new"] = acc(model, full, fe(re.sample(new_facts, min(N, len(new_facts)))), 16)
    model.fact_fn = kv_fn_for(model, full)
    res["long_samples"] = [{"prompt": p, "want": w, "got": g} for (p, w), g in zip(lg[:5], generate(model, [p for p, _ in lg[:5]], (44 if a.tape else 20) * 12 + 12))]
    print(json.dumps(res), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": {**ck["cfg"], "fact_memory": True}, "state": model.state_dict()}, Path(a.out, "model.pt"))
    Path(a.out, "result.json").write_text(json.dumps({"args": vars(a), "result": res, "log": log}, indent=1))


if __name__ == "__main__":
    main()
