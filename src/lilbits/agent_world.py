"""The shared world of the micro agent pipeline (examples/22_agent_pipeline.py): every stage reads from here.

Four Reasoning Gym logic tasks at four levels (lilbits.rg_tasks: logic = L0 ... logic3 = L3; L3 is never trained
on). For each problem this module derives, from Reasoning Gym's own metadata:

    prose(e)        world prose for pretraining: the problem's setup as statements, no question, no answer
    solution(e)     (trace, witness, answer): a solver-written worked solution in computable order, the witness the
                    tool checks, and the final answer in Reasoning Gym's own format
    check(e, w)     the tool: "ok" or "<n> broken" for a witness (an assignment of roles, a filled grid, a course
                    order or cycle, the circuit's term values). It checks the witness, never the final answer, so
                    it cannot be used as an answer oracle on yes/no tasks.
    wrong_witness   a plausible wrong witness (for SFT episodes that fix a first attempt after `check`)
    episode(e)      a chat episode as (bytes, trained mask): user question, assistant trace + tool call, tool
                    result, assistant answer; optionally a wrong first attempt that `check` catches
    midtrain(e)     the plain worked-solution format of stage 2 (no chat bytes)
    score(e, text)  the Reasoning Gym verifier on a final answer

Chat bytes: USER 0x01, ASSISTANT 0x02, CALL 0x03 (an assistant turn that ends in a tool call), RESULT 0x04,
END 0x05 (end of every turn). The model is trained on assistant bytes only.
"""

from __future__ import annotations

import itertools
import random
import re
import warnings
from dataclasses import dataclass
from functools import cache

USER, ASSISTANT, CALL, RESULT, END = "\x01", "\x02", "\x03", "\x04", "\x05"
LEVELS = ("logic", "logic1", "logic2", "logic3")  # L0 .. L3
TASKS = ("knights_knaves", "circuit_logic", "mini_sudoku", "course_schedule", "needle_haystack")
# the four logic tasks every run before 2026-12-09 trained on (needle_haystack was added after them: same seeds)
LOGIC_TASKS = TASKS[:4]
if __import__("os").environ.get("LILBITS_TASKS") == "logic":  # the four logic tasks only (runs before the needle task)
    TASKS = LOGIC_TASKS
SEED = {"prose": 100, "train": 200, "test": 300}  # disjoint generator seeds per use (x 1000 + level x 10 + task)


@dataclass(frozen=True)
class Problem:
    task: str
    level: int
    question: str
    answer: str  # Reasoning Gym's answer, one line (sudoku rows joined by " | " -> see rg_tasks.ROW)
    entry: dict


# the 14-task direct-answer benchmark: the 4 world tasks + 10 more (rg_tasks.WIDE_LEVELS), levels "wide0".."wide3"
WIDE_TASKS = LOGIC_TASKS + ("spell_backward", "chain_sum", "word_sequence_reversal", "letter_counting", "word_sorting",
                      "family_relationships", "path_star", "shortest_path", "maze", "base_conversion")  # fmt: skip


def _make(task: str, level: int, n: int, seed: int):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import reasoning_gym as rg

        from lilbits.rg_tasks import TASK_SETS

        name = LEVELS[level] if task in TASKS else f"wide{level}"
        return rg.create_dataset(task, size=n, seed=seed, **TASK_SETS[name][task])


def problems(use: str, level: int, n_per_task: int, block: int = 0, tasks: tuple = TASKS) -> list[Problem]:
    """n_per_task problems per task at one level. `use` picks the seed range (prose / train / test); `block` gives
    fresh disjoint batches for the same use (stage 4 draws a new block every step)."""
    out = []
    for task in tasks:
        # a task's seed index is fixed (its place in WIDE_TASKS or TASKS), whatever subset `tasks` is
        t_i = WIDE_TASKS.index(task) if task in WIDE_TASKS else TASKS.index(task)
        seed = SEED[use] * 1000 + level * 10 + t_i + 1_000_000 * block + (100_000 * t_i if t_i >= len(LOGIC_TASKS) else 0)
        ds = _make(task, level, n_per_task, seed)
        for i in range(len(ds)):
            try:
                e = ds[i]
            except RuntimeError:
                continue
            out.append(Problem(task, level, e["question"].strip(), str(e["answer"]).replace("\n", " | "), e))
    return out


@cache
def test_set(level: int, n_per_task: int = 100, tasks: tuple = TASKS) -> tuple[Problem, ...]:
    return tuple(problems("test", level, n_per_task, tasks=tasks))


# --- the problem ledger: SFT and GRPO never train on the same problem, and neither trains on a test problem -------
#
# Seeds already keep the uses apart (SFT draws train blocks 0-2, GRPO blocks 100+), but different seeds can still
# generate the same question (small L0 spaces), so the guard is on content: every stage records the questions it
# trained on next to its checkpoint (<ckpt>.qkeys, "sft <key>" / "grpo <key>" lines, the parent's lines carried
# forward), and each stage drops any problem the other kind of stage (or the test set) already has.


def qkey(p: Problem) -> str:
    """A content key for a problem: its task and its question, whitespace-normalized."""
    import hashlib

    return hashlib.sha1(f"{p.task}\0{' '.join(p.question.split())}".encode()).hexdigest()[:16]


@cache
def test_keys(n_per_task: int = 100) -> frozenset:
    """Keys of every test problem (all four levels) the evals use."""
    return frozenset(qkey(p) for lv in range(4) for p in test_set(lv, n_per_task))


def _ledger_path(ckpt: str):
    from pathlib import Path

    return Path(ckpt).with_suffix(".qkeys")


def load_ledger(ckpt: str | None) -> dict[str, set]:
    """{"sft": keys, "grpo": keys} trained on by `ckpt` and its ancestors. A checkpoint from before the ledger has no
    file: its SFT problems are regenerated from the standard SFT blocks (0-2 at L0-L2, its n_per_task)."""
    led = {"sft": set(), "grpo": set()}
    if not ckpt:
        return led
    f = _ledger_path(ckpt)
    if f.exists():
        for line in f.read_text().split("\n"):
            kind, _, key = line.partition(" ")
            if key:
                led[kind].add(key)
        return led
    import torch

    sft = torch.load(ckpt, map_location="cpu", weights_only=False)["cfg"].get("sft")
    if sft and sft.get("n_per_task"):
        led["sft"] = {qkey(p) for blk in (0, 1, 2) for lv in range(3)
                      for p in problems("train", lv, sft["n_per_task"], block=blk)}  # fmt: skip
    return led


def save_ledger(ckpt: str, led: dict[str, set]) -> None:
    """Write `ckpt`'s ledger; refuses one where a problem was trained on by both SFT and GRPO."""
    both = led["sft"] & led["grpo"]
    if both:
        raise RuntimeError(f"{len(both)} problems were trained on by both SFT and GRPO")
    lines = [f"{k} {x}" for k in ("sft", "grpo") for x in sorted(led[k])]
    _ledger_path(ckpt).write_text("\n".join(lines) + "\n")


class Guard:
    """Filters a stage's problems against its parent's ledger and the test set, and records what it used.
    kind: "sft" or "grpo" (a stage never reuses its own kind's earlier problems either: they are allowed, but the
    other kind's are not)."""

    def __init__(self, kind: str, parent: str | None):
        self.kind, self.led = kind, load_ledger(parent)
        other = "grpo" if kind == "sft" else "sft"
        self.block = set(self.led[other]) | set(test_keys())
        self.used, self.dropped = set(), 0

    def __call__(self, probs: list[Problem]) -> list[Problem]:
        out = []
        for p in probs:
            k = qkey(p)
            if k in self.block:
                self.dropped += 1
                continue
            self.used.add(k)
            out.append(p)
        return out

    def save(self, ckpt: str) -> None:
        self.led[self.kind] |= self.used
        save_ledger(ckpt, self.led)
        print(f"ledger: {len(self.used)} {self.kind} problems recorded, {self.dropped} dropped (seen by "
              f"{'GRPO' if self.kind == 'sft' else 'SFT'} or in the test set)", flush=True)


# --- per-task logic ---------------------------------------------------------------------------------------------


def _kk_eval(st, roles) -> bool:
    op = st[0]
    if op == "telling-truth":
        return roles[st[1]]
    if op == "lying":
        return not roles[st[1]]
    if op == "not":
        return not _kk_eval(st[1], roles)
    if op == "and":
        return all(_kk_eval(s, roles) for s in st[1:])
    if op == "or":
        return any(_kk_eval(s, roles) for s in st[1:])
    if op == "->":
        return (not _kk_eval(st[1], roles)) or _kk_eval(st[2], roles)
    if op == "<=>":
        return _kk_eval(st[1], roles) == _kk_eval(st[2], roles)
    raise KeyError(op)


def _kk_broken(md, roles) -> int:
    """People whose statement's truth does not match their role (a knight lying or a knave telling the truth)."""
    return sum(_kk_eval(st, roles) != roles[i] for i, st in enumerate(md["statements"]))


def _kk_witness(md, roles) -> str:
    t = md["knight_knave_terms"]
    return ", ".join(f"{n} {t['knight'] if r else t['knave']}" for n, r in zip(md["names"], roles, strict=True))


def _kk_parse(md, w: str):
    t = md["knight_knave_terms"]
    roles = []
    for n in md["names"]:
        m = re.search(re.escape(n) + r"\s+(?:is\s+)?(?:an?\s+)?(\w+)", w)
        if not m or m.group(1) not in (t["knight"], t["knave"]):
            return None
        roles.append(m.group(1) == t["knight"])
    return roles


def _circ_terms(md):
    """[(op, [(input, negated), ...])] from the term strings (every term has at least 2 inputs here)."""
    out = []
    for s in md["term_strings"]:
        op = next(o for o in ("&", "↑", "⊕") if o in s)
        out.append((op, [(p.rstrip("'"), p.endswith("'")) for p in s.split(op)]))
    return out


def _circ_values(md) -> list[int]:
    a, vals = md["assignments"], []
    for op, lits in _circ_terms(md):
        v = [a[x] ^ int(neg) for x, neg in lits]
        vals.append(int(all(v)) if op == "&" else int(not all(v)) if op == "↑" else sum(v) % 2)
    return vals


def _sudoku_grid(text: str):
    rows = [r.split() for r in text.replace("\n", "|").split("|") if r.strip()]
    if len(rows) != 4 or any(len(r) != 4 or not all(c in "1234" for c in r) for r in rows):
        return None
    return [[int(c) for c in r] for r in rows]


def _sudoku_broken(md, g) -> int:
    """Wrong given cells + duplicate pairs in rows, columns and 2x2 boxes."""
    bad = sum(md["puzzle"][r][c] not in (0, g[r][c]) for r in range(4) for c in range(4))
    groups = [[(r, c) for c in range(4)] for r in range(4)] + [[(r, c) for r in range(4)] for c in range(4)]
    groups += [[(r, c) for r in (br, br + 1) for c in (bc, bc + 1)] for br in (0, 2) for bc in (0, 2)]
    for grp in groups:
        vals = [g[r][c] for r, c in grp]
        bad += len(vals) - len(set(vals))
    return bad


def _course_order(md):
    """Kahn's algorithm: the order it takes courses in, and the courses left stuck (a cycle) when it cannot finish."""
    n = len(md["courses"])
    need = {c: set() for c in range(n)}
    for a, b in md["prerequisites"]:
        need[a].add(b)
    order, done = [], set()
    while True:
        ready = sorted(c for c in range(n) if c not in done and need[c] <= done)
        if not ready:
            break
        order.append(ready[0])
        done.add(ready[0])
    return order, sorted(set(range(n)) - done)


def _course_cycle(md, stuck: list[int]) -> list[int]:
    need = {}
    for a, b in md["prerequisites"]:
        need.setdefault(a, []).append(b)
    cur, path = stuck[0], []
    while cur not in path:
        path.append(cur)
        cur = next(b for b in need.get(cur, []) if b in stuck)
    return [*path[path.index(cur) :], cur]


def _needle(p: Problem) -> tuple[list[str], str, str]:
    """(the haystack's statements without their periods, the asked predicate, the needle statement)."""
    hay, _, ask = p.question.partition("\nWho ")
    pred = ask.split("?")[0].strip()
    stmts = [x.strip() for x in hay.split(". ") if x.strip()]
    stmts = [x[:-1] if x.endswith(".") else x for x in stmts]
    need = next((x for x in stmts if x == f"{p.answer} {pred}"), f"{p.answer} {pred}")
    return stmts, pred, need


# --- the interface ----------------------------------------------------------------------------------------------


def prose(p: Problem) -> str:
    """The setup as statements: the question text without its asking and formatting sentences."""
    q = p.question
    if p.task == "knights_knaves":
        return q.split(" So who is")[0]
    if p.task == "circuit_logic":
        return q.split("What is the final output?")[0].strip()
    if p.task == "mini_sudoku":
        return q.split("Format your response")[0].strip()
    if p.task == "needle_haystack":
        return q.split("\nWho ")[0].strip()
    return q.split("Return True if")[0].strip()


def solution(p: Problem) -> tuple[str, str, str]:
    md = p.entry["metadata"]
    if p.task == "knights_knaves":
        names = md["names"]
        lines = []
        for roles in itertools.product((True, False), repeat=len(names)):
            k = _kk_broken(md, list(roles))
            code = "".join("K" if r else "N" for r in roles)
            lines.append(f"{code} {'ok' if k == 0 else 'x'}")
        roles = list(md["solution"])
        return "cases " + " ".join(lines), _kk_witness(md, roles), p.answer
    if p.task == "circuit_logic":
        vals, a = _circ_values(md), md["assignments"]
        parts = []
        for (op, lits), v in zip(_circ_terms(md), vals, strict=True):
            ins = op.join(f"{a[x] ^ int(neg)}" for x, neg in lits)
            parts.append(f"{op.join(x + (chr(39) if neg else '') for x, neg in lits)}={ins}={v}")
        trace = "; ".join(parts) + f"; {md['final_gate']} of {' '.join(map(str, vals))}"
        witness = " ".join(f"t{i + 1}={v}" for i, v in enumerate(vals))
        return trace, witness, p.answer
    if p.task == "mini_sudoku":
        g = [row[:] for row in md["puzzle"]]
        steps = []
        while any(0 in r for r in g):  # fill the most constrained empty cell next
            best = None
            for r, c in itertools.product(range(4), range(4)):
                if g[r][c]:
                    continue
                box = {g[i][j] for i in range(r // 2 * 2, r // 2 * 2 + 2) for j in range(c // 2 * 2, c // 2 * 2 + 2)}
                opts = {1, 2, 3, 4} - set(g[r]) - {g[i][c] for i in range(4)} - box
                if best is None or len(opts) < len(best[2]):
                    best = (r, c, opts)
            r, c, _ = best
            g[r][c] = md["solution"][r][c]
            steps.append(f"r{r + 1}c{c + 1}={g[r][c]}")
        witness = " | ".join(" ".join(map(str, row)) for row in g)
        return " ".join(steps), witness, p.answer
    if p.task == "needle_haystack":
        _, pred, need = _needle(p)
        return f"find who {pred}", need, p.answer
    order, stuck = _course_order(md)
    if not stuck:
        return "take " + " ".join(map(str, order)), "order " + " ".join(map(str, order)), p.answer
    cyc = _course_cycle(md, stuck)
    return (f"take {' '.join(map(str, order))}; stuck {' '.join(map(str, stuck))}", "cycle " +
            " ".join(map(str, cyc)), p.answer)  # fmt: skip


def check(p: Problem, witness: str, detail: bool | None = None) -> str:
    """The tool. Returns "ok" when the witness satisfies every rule, else "<n> broken" ("bad format" if it does not
    parse); with detail (default: CHECK_DETAIL) "<n> broken: <the first broken rule>", e.g. "1 broken: Mason's
    statement", "2 broken: t3, t5", "1 broken: row 2 repeats 3", "1 broken: 4 is before its prerequisite 1". It
    judges the witness, not the final answer."""
    md, w = p.entry["metadata"], witness.strip()
    if p.task == "knights_knaves":
        roles = _kk_parse(md, w)
        if roles is None:
            return "bad format"
        bad = [f"{md['names'][i]}'s statement" for i, st in enumerate(md["statements"])
               if _kk_eval(st, roles) != roles[i]]  # fmt: skip
        k = len(bad)
    elif p.task == "circuit_logic":
        got = dict(re.findall(r"t(\d+)=([01])", w))
        vals = _circ_values(md)
        if len(got) != len(vals):
            return "bad format"
        bad = [f"t{i + 1}" for i, v in enumerate(vals) if int(got.get(str(i + 1), -1)) != v]
        k, bad = len(bad), [", ".join(bad)]
    elif p.task == "mini_sudoku":
        g = _sudoku_grid(w)
        if g is None:
            return "bad format"
        k, bad = _sudoku_broken(md, g), _sudoku_where(md, g)
    elif p.task == "needle_haystack":
        stmts, pred, _ = _needle(p)
        q = w[:-1] if w.endswith(".") else w
        if len(q.split()) < 2:  # a statement is a name and what they feel about something
            return "bad format"
        if q not in stmts:
            bad = ["not a statement in the text"]
        elif not q.endswith(" " + pred):
            bad = ["it does not say who " + pred]
        else:
            bad = []
        k = len(bad)
    else:
        n, prereq = len(md["courses"]), md["prerequisites"]
        nums = [int(x) for x in re.findall(r"\d+", w)]
        if w.startswith("order"):
            if sorted(nums) != list(range(n)):
                return "bad format"
            pos = {c: i for i, c in enumerate(nums)}
            bad = [f"{a} is before its prerequisite {b}" for a, b in prereq if pos[b] > pos[a]]
        elif w.startswith("cycle"):
            if len(nums) < 3 or nums[0] != nums[-1]:
                return "bad format"
            edges = {(a, b) for a, b in prereq}
            bad = [f"{x} does not need {y}" for x, y in itertools.pairwise(nums) if (x, y) not in edges]
        else:
            return "bad format"
        k = len(bad)
    if k == 0:
        return "ok"
    show = CHECK_DETAIL if detail is None else detail
    return f"{k} broken: {bad[0]}" if show and bad else f"{k} broken"


# a tool call past max_calls ends the episode with no answer (reward 0); False: the old "no calls left" reply
HARD_BUDGET = True
# check() names the first broken rule ("1 broken: Mason's statement") unless this is False (the old "1 broken")
CHECK_DETAIL = True


def _sudoku_where(md, g) -> list[str]:
    """The broken rules of a filled grid, in reading order: a changed given cell, then rows, columns and boxes that
    repeat a number."""
    out = [f"row {r + 1} column {c + 1} is a given {md['puzzle'][r][c]}" for r in range(4) for c in range(4)
           if md["puzzle"][r][c] not in (0, g[r][c])]  # fmt: skip
    for r in range(4):
        out += [f"row {r + 1} repeats {v}" for v in sorted(set(g[r])) if g[r].count(v) > 1]
    for c in range(4):
        col = [g[r][c] for r in range(4)]
        out += [f"column {c + 1} repeats {v}" for v in sorted(set(col)) if col.count(v) > 1]
    for i, (br, bc) in enumerate(((0, 0), (0, 2), (2, 0), (2, 2))):
        box = [g[r][c] for r in (br, br + 1) for c in (bc, bc + 1)]
        out += [f"box {i + 1} repeats {v}" for v in sorted(set(box)) if box.count(v) > 1]
    return out


def wrong_witness(p: Problem, rng: random.Random) -> str | None:
    """A plausible wrong witness that `check` rejects (None if none is found quickly)."""
    md = p.entry["metadata"]
    for _ in range(20):
        if p.task == "knights_knaves":
            roles = list(md["solution"])
            i = rng.randrange(len(roles))
            roles[i] = not roles[i]
            w = _kk_witness(md, roles)
        elif p.task == "circuit_logic":
            vals = _circ_values(md)
            i = rng.randrange(len(vals))
            vals[i] ^= 1
            w = " ".join(f"t{j + 1}={v}" for j, v in enumerate(vals))
        elif p.task == "mini_sudoku":
            g = [row[:] for row in md["solution"]]
            empties = [(r, c) for r in range(4) for c in range(4) if md["puzzle"][r][c] == 0]
            (r1, c1), (r2, c2) = rng.sample(empties, 2) if len(empties) > 1 else (empties[0], empties[0])
            g[r1][c1], g[r2][c2] = g[r2][c2], g[r1][c1]
            w = " | ".join(" ".join(map(str, row)) for row in g)
        elif p.task == "needle_haystack":
            stmts, pred, need = _needle(p)
            if rng.random() < 0.5:  # another statement from the text
                w = rng.choice([x for x in stmts if x != need] or [need])
            else:  # the asked predicate with another name: not in the text
                names = [x.split(" ")[0] for x in stmts if x.split(" ")[0] != p.answer] or ["Nobody"]
                w = f"{rng.choice(names)} {pred}"
        else:
            order, stuck = _course_order(md)
            if stuck:  # claim an order anyway
                w = "order " + " ".join(map(str, rng.sample(range(len(md["courses"])), len(md["courses"]))))
            else:
                o = order[:]
                i = rng.randrange(len(o) - 1)
                o[i], o[i + 1] = o[i + 1], o[i]
                w = "order " + " ".join(map(str, o))
        if check(p, w) not in ("ok", "bad format"):
            return w
    return None


def midtrain(p: Problem) -> tuple[str, str]:
    """Stage 2 format: (prompt, completion) = (question + "\\n", trace + witness + answer)."""
    trace, witness, answer = solution(p)
    return p.question + "\n", f"Work: {trace}\nCheck: {witness}\nAnswer: {answer}\n"


def episode(p: Problem, rng: random.Random | None = None, wrong_first: bool = False) -> tuple[bytes, list[bool]]:
    """A chat episode as bytes and a per-byte mask of the bytes to train on (assistant turns only)."""
    trace, witness, answer = solution(p)
    turns = [(USER + p.question + END, False)]
    bad = wrong_witness(p, rng) if wrong_first and rng is not None else None
    if bad is not None:  # a quick guess without working, which the tool rejects; then the worked fix
        turns += [(ASSISTANT + "Guess" + CALL + bad + END, True), (RESULT + check(p, bad) + END, False)]
    turns += [(ASSISTANT + ("Fix: " if bad is not None else "Work: ") + trace + CALL + witness + END, True),
              (RESULT + check(p, witness) + END, False),
              (ASSISTANT + answer + END, True)]  # fmt: skip
    data, mask = b"", []
    for text, train in turns:
        b = text.encode()
        data += b
        mask += [train] * len(b)
    return data, mask


def fix_episode(p: Problem, attempt: str, witness: str) -> tuple[bytes, list[bool]]:
    """A self-correction episode from a model's own failed attempt (its working `attempt` and `witness`, which
    `check` rejects): the attempt is context, not trained; the worked fix and the answer are trained."""
    trace, right, answer = solution(p)
    turns = [(USER + p.question + END, False), (ASSISTANT + attempt + CALL + witness + END, False),
             (RESULT + check(p, witness) + END, False),
             (ASSISTANT + "Fix: " + trace + CALL + right + END, True), (RESULT + check(p, right) + END, False),
             (ASSISTANT + answer + END, True)]  # fmt: skip
    data, mask = b"", []
    for text, train in turns:
        b = text.encode()
        data += b
        mask += [train] * len(b)
    return data, mask


def first_attempt(lm, p: Problem, max_new: int = 640) -> tuple[str, str] | None:
    """The model's first assistant turn up to its tool call, greedy on the engine: (working, witness), or None."""
    lm.reset()
    logits = lm.prefill(list((USER + p.question + END + ASSISTANT).encode()))
    out = bytearray()
    while len(out) < max_new:
        b = int(logits.argmax())
        if b == ord(END):
            break
        out.append(b)
        logits = lm.prefill([b])
    text = out.decode("utf-8", errors="replace")
    if CALL not in text:
        return None
    work, witness = text.split(CALL, 1)
    return work, witness


# --- tools: every call is "<tool> <args>"; general tools (stage 3a) and the task tool `check` (stage 3b, 4) -----

TOOL_NAMES = ("count", "calc", "line", "check")


def _calc(expr: str) -> str:
    if not re.fullmatch(r"[\d\s+\-*()]{1,64}", expr):
        return "bad format"
    try:
        return str(eval(expr, {"__builtins__": {}}, {}))  # digits, + - * and brackets only (checked above)
    except (SyntaxError, ValueError, TypeError):
        return "bad format"


def run_tool(p: Problem, call: str, user: str) -> str:
    """Run one tool call: `count <text>` (occurrences in the user's message), `calc <expr>` (+ - * on integers),
    `line <k>` (line k of the user's message, from 1), `check <witness>` (the task tool)."""
    name, _, args = call.strip().partition(" ")
    if name == "count":
        return str(user.count(args)) if args else "bad format"
    if name == "calc":
        return _calc(args)
    if name == "line":
        lines = user.split("\n")
        return lines[int(args) - 1] if args.isdigit() and 1 <= int(args) <= len(lines) else "bad format"
    if name == "check":
        return check(p, args)
    return "unknown tool"


def general_tool_pairs(p: Problem) -> list[tuple[str, str, str]]:
    """(request, tool call, final answer) about a problem's setup, each answered with a general tool."""
    md, setup = p.entry["metadata"], prose(p)
    if p.task == "knights_knaves":
        n = md["names"][len(p.question) % len(md["names"])]
        return [(f'{setup}\nHow many times does "{n}" appear in this message? Use a tool.', f"count {n}", None)]
    if p.task == "circuit_logic":
        a = md["assignments"]
        expr = "+".join(str(a[k]) for k in sorted(a))
        return [(f"{setup}\nHow many inputs are set to 1? Use a tool.", f"calc {expr}", None)]
    if p.task == "needle_haystack":
        stmts, _, _ = _needle(p)
        name = stmts[len(p.question) % len(stmts)].split(" ")[0]
        return [(f'{setup}\nHow many times does "{name}" appear in this message? Use a tool.', f"count {name}", None)]
    if p.task == "mini_sudoku":
        lines = setup.split("\n")
        k = next(i for i, ln in enumerate(lines) if ln.startswith("Solve this")) + 2 + len(p.question) % 4
        return [(f'{setup}\nHow many times does "_" appear in this message? Use a tool.', "count _", None),
                (f"{setup}\nWhat is line {k} of this message? Use a tool.", f"line {k}", None)]  # fmt: skip
    return [(f'{setup}\nHow many times does "(" appear in this message? Use a tool.', "count (", None)]


# --- stage 3: instruct + tool-call episodes (the protocol, not the skill) --------------------------------------


def answer_from_witness(p: Problem, witness: str) -> str:
    """The final answer, in the user's format, that a witness implies (whether or not the witness is right)."""
    md, w = p.entry["metadata"], witness.strip()
    if p.task == "knights_knaves":
        roles = _kk_parse(md, w) or [True] * len(md["names"])
        t = md["knight_knave_terms"]
        parts = [f"{n} is {t['a_knight'] if r else t['a_knave']}" for n, r in zip(md["names"], roles, strict=True)]
        return (", ".join(parts[:-1]) + ", and " + parts[-1] + ".") if len(parts) > 1 else parts[0] + "."
    if p.task == "circuit_logic":
        got = dict(re.findall(r"t(\d+)=([01])", w))
        vals = [int(got.get(str(i + 1), 0)) for i in range(len(md["term_strings"]))]
        gate = md["final_gate"]
        v = {"OR": int(any(vals)), "NOR": int(not any(vals)), "XOR": sum(vals) % 2, "AND": int(all(vals))}[gate]
        return str(v)
    if p.task == "mini_sudoku":
        return w
    if p.task == "needle_haystack":
        return w.split(" ")[0].rstrip(".,") if w else ""
    return "False" if w.startswith("cycle") else "True"


def instruct_pairs(p: Problem) -> list[tuple[str, str]]:
    """Instructions about a problem's setup, answered from the prompt alone (no solving)."""
    md = p.entry["metadata"]
    setup = prose(p)
    if p.task == "knights_knaves":
        t = md["knight_knave_terms"]
        return [(f"{setup}\nList the inhabitants in the order they were introduced.", ", ".join(md["names"])),
                (f"{setup}\nHow many inhabitants are there?", str(len(md["names"]))),
                (f"{setup}\nWhat are the two kinds of inhabitant called?",
                 f"{t['knight']}s and {t['knave']}s")]  # fmt: skip
    if p.task == "circuit_logic":
        a = md["assignments"]
        ones = [k for k in sorted(a) if a[k]] or ["none"]
        return [(f"{setup}\nWhich inputs are set to 1?", ", ".join(ones)),
                (f"{setup}\nHow many inputs does the circuit have?", str(len(a)))]  # fmt: skip
    if p.task == "needle_haystack":
        stmts, _, _ = _needle(p)
        i = len(p.question) % len(stmts)
        return [(f"{setup}\nRepeat statement {i + 1} exactly.", stmts[i] + "."),
                (f"{setup}\nWho is mentioned first?", stmts[0].split(" ")[0]),
                (f"{setup}\nHow many statements are there?", str(len(stmts)))]  # fmt: skip
    if p.task == "mini_sudoku":
        g, r = md["puzzle"], len(p.question) % 4
        row = " ".join(str(x) if x else "_" for x in g[r])
        return [(f"{setup}\nRepeat row {r + 1} of the puzzle.", row),
                (f"{setup}\nHow many cells are empty?", str(sum(x == 0 for rw in g for x in rw)))]  # fmt: skip
    return [(f"{setup}\nHow many courses are there?", str(len(md["courses"]))),
            (f"{setup}\nHow many prerequisite pairs are listed?", str(len(md["prerequisites"])))]  # fmt: skip


def _turns(turns) -> tuple[bytes, list[bool]]:
    data, mask = b"", []
    for text, train in turns:
        b = text.encode()
        data += b
        mask += [train] * len(b)
    return data, mask


def instruct_episode(p: Problem, rng: random.Random) -> tuple[bytes, list[bool]]:
    q, a = rng.choice(instruct_pairs(p))
    return _turns([(USER + q + END, False), (ASSISTANT + a + END, True)])


def general_tool_episode(p: Problem, rng: random.Random) -> tuple[bytes, list[bool]]:
    """Stage 3a: a request about the setup answered with a general tool: call it, read the result, answer with it."""
    q, call, _ = rng.choice(general_tool_pairs(p))
    r = run_tool(p, call, q)
    return _turns([(USER + q + END, False), (ASSISTANT + CALL + call + END, True), (RESULT + r + END, False),
                   (ASSISTANT + r + END, True)])  # fmt: skip


def tool_episode(p: Problem, rng: random.Random, p_right: float = 0.5, max_calls: int = 2,
                 repair: bool = False, first_right: bool | None = None) -> tuple[bytes, list[bool]]:  # fmt: skip
    """The tool protocol with no worked solution: call `check` with a candidate witness (right with p_right, else a
    near miss), read the result; `ok` -> answer in the user's format from that witness; `n broken` -> call again
    with a new candidate; out of calls -> answer from the last witness anyway. Every assistant byte is trained:
    the format and the use of feedback are taught here, finding right witnesses is left to GRPO. first_right fixes
    whether the first candidate is the right witness (else drawn with p_right)."""
    _, right, _ = solution(p)
    turns = [(USER + p.question + END, False)]
    w = right
    for i in range(max_calls):
        if repair:  # first a near miss (one thing wrong) or the right witness; after "n broken: <what>" usually the
            # repair, sometimes another near miss, after which the answer is given from it anyway (the budget is 2)
            ok = first_right if (i == 0 and first_right is not None) else rng.random() < (0.7 if i > 0 else p_right)
            w = right if ok else (wrong_witness(p, rng) or right)
        else:
            ok = first_right if (i == 0 and first_right is not None) else rng.random() < p_right
            w = right if ok else (wrong_witness(p, rng) or right)
        r = check(p, w)
        turns += [(ASSISTANT + CALL + "check " + w + END, True), (RESULT + r + END, False)]
        if r == "ok":
            break
    turns.append((ASSISTANT + answer_from_witness(p, w) + END, True))
    return _turns(turns)


def _attempt_job(job):
    import os

    import numpy as np

    from lilbits.training.engine_rollouts import _runtime

    npz, cfg, probs, core = job
    os.sched_setaffinity(0, {core})
    lm = _runtime(dict(np.load(npz)), cfg)
    out = []
    for p in probs:
        a = first_attempt(lm, p)
        if a is not None and check(p, a[1]) not in ("ok", "bad format"):
            out.append((p, a[0], a[1]))
    return out


def failed_attempts(npz: str, cfg: dict, probs: list[Problem], workers: int = 16) -> list[tuple]:
    """(problem, working, witness) for every problem whose greedy first attempt by the exported model `npz` gives a
    witness that parses but `check` rejects, run on `workers` CPU cores (the last ones)."""
    import multiprocessing as mp
    import os

    cores = list(range(os.cpu_count() or 1))[-workers:]
    jobs = [(npz, cfg, probs[i::workers], cores[i]) for i in range(workers)]
    with mp.get_context("spawn").Pool(workers) as pool:
        return [x for r in pool.map(_attempt_job, jobs) for x in r]


def score(p: Problem, answer: str) -> float:
    """Reasoning Gym's verifier on a final answer (1.0 = right)."""
    from lilbits.rg_tasks import Example
    from lilbits.rg_tasks import score as rg_score

    return rg_score(Example(p.task, p.question, p.answer, p.entry, p.question), answer.replace(" | ", "|"))


def run_episode(lm, p: Problem, max_calls: int = 2, max_new: int = 640, greedy: bool = True, rng=None,
                user: str | None = None) -> dict:  # fmt: skip
    # rng: a numpy Generator (sampled episodes, greedy=False)
    """Play one episode on the Rust engine (FusedLM / FusedHNet): the user turn, then assistant turns; a turn that
    ends in CALL is a tool call, whose witness goes to `check` and whose result is fed back before the next
    assistant turn. Returns the final answer (None if the episode never gave one), the tool calls made, whether the
    format held, and the bytes generated."""
    import numpy as np

    lm.reset()
    logits = lm.prefill(list((USER + (user or p.question) + END + ASSISTANT).encode()))
    calls, gen, turn, valid = [], 0, b"", True
    while gen < max_new:
        if greedy:
            b = int(logits.argmax())
        else:
            z = logits.astype(np.float64)
            z = np.exp(z - z.max())
            b = int(rng.choice(256, p=z / z.sum()))
        gen += 1
        if b == ord(END):  # a final answer turn
            text = turn.decode("utf-8", errors="replace")
            if CALL in text:
                valid = False
            return {"answer": text, "calls": calls, "valid": valid, "gen_bytes": gen}
        if b == ord(CALL):  # the tool call's witness follows, up to END
            w = b""
            while gen < max_new:
                logits = lm.prefill([ord(CALL)] if not w else [w[-1]])
                c = int(logits.argmax()) if greedy else None
                if c is None:
                    z = logits.astype(np.float64)
                    z = np.exp(z - z.max())
                    c = int(rng.choice(256, p=z / z.sum()))
                gen += 1
                if c == ord(END):
                    break
                w += bytes([c])
            witness = w.decode("utf-8", errors="replace")
            if len(calls) >= max_calls and HARD_BUDGET:  # over the call budget: the episode ends with no answer
                calls.append((witness, "over budget"))
                return {"answer": None, "calls": calls, "valid": False, "gen_bytes": gen}
            result = run_tool(p, witness, user or p.question) if len(calls) < max_calls else "no calls left"
            calls.append((witness, result))
            logits = lm.prefill(list((END + RESULT + result + END + ASSISTANT).encode()))
            turn = b""
            continue
        turn += bytes([b])
        logits = lm.prefill([b])
    return {"answer": None, "calls": calls, "valid": False, "gen_bytes": gen}


RULES = {
    "knights_knaves": "On these islands every inhabitant is one of two kinds. One kind always tells the truth and the "
    "other always lies. A statement made by a truth-teller is true; a statement made by a liar is false. To find who "
    "is which, suppose a kind for each person and keep the case where every statement fits its speaker.",
    "circuit_logic": "A logic circuit combines inputs through gates. AND is 1 only when all its inputs are 1. NAND is "
    "the opposite of AND. XOR is 1 when an odd number of inputs are 1. OR is 1 when any input is 1, and NOR is its "
    "opposite. A mark after an input, like A', negates it. Each term is computed first, then the final gate.",
    "mini_sudoku": "A 4x4 mini sudoku has rows, columns and four 2x2 boxes. Each must contain 1, 2, 3 and 4 exactly "
    "once. A cell is forced when only one number fits its row, column and box.",
    "course_schedule": "A pair (a, b) means course b must be taken before course a. All courses can be finished "
    "exactly when the prerequisites contain no cycle: take any course whose prerequisites are done, and repeat.",
    "needle_haystack": "A list of statements says what each person likes or dislikes. To answer who does something, "
    "find the one statement that says it and read the name at its start.",
}


def prose_corpus(n_per_task: int, levels=(0, 1, 2)) -> str:
    """World prose for pretraining: each task's rules primer, then problem setups as statements (no questions,
    no answers), from the prose seeds at the trained levels (level 3 stays unseen)."""
    parts = []
    for lv in levels:
        for p in problems("prose", lv, n_per_task, tasks=LOGIC_TASKS):  # pretraining data as before the needle task
            parts.append(RULES[p.task])
            parts.append(prose(p))
    return "\n\n".join(parts)


# --- stage 4: sampled agent episodes on the engine (GRPO rollouts) ------------------------------------------------


def rollout(lm, p: Problem, rng, max_calls: int = 2, max_new: int = 400, temperature: float = 1.0,
            user: str | None = None) -> dict:  # fmt: skip
    """One sampled episode on the engine with the real tool. Returns the whole byte sequence, a per-byte mask of the
    bytes the policy generated (user / tool bytes are context), the summed log-prob of the generated bytes under
    the engine's sampling distribution, the final answer (None if it never gave one), the tool calls and whether
    the format held. rng: a numpy Generator."""
    import numpy as np

    seq = list((USER + (user or p.question) + END + ASSISTANT).encode())
    mask = [False] * len(seq)
    lm.reset()
    logits = lm.prefill(seq)
    lp, gen, calls, turn, in_call, wit = 0.0, 0, [], bytearray(), False, bytearray()
    while gen < max_new:
        z = logits.astype(np.float64) / max(temperature, 1e-6)
        z = np.exp(z - z.max())
        z /= z.sum()
        b = int(rng.choice(256, p=z))
        lp += float(np.log(z[b] + 1e-30))
        gen += 1
        seq.append(b)
        mask.append(True)
        if b == ord(END):
            if in_call:  # end of a tool call: run the tool, feed its result and a new assistant turn
                w = wit.decode("utf-8", errors="replace")
                if len(calls) >= max_calls and HARD_BUDGET:  # over the call budget: the episode ends with no answer
                    calls.append((w, "over budget"))
                    return {"seq": bytes(seq), "mask": mask, "lp": lp, "answer": None, "calls": calls, "valid": False, "thoughts": getattr(lm, "thoughts_used", lambda: 0)()}
                r = run_tool(p, w, user or p.question) if len(calls) < max_calls else "no calls left"
                calls.append((w, r))
                ctx = list((RESULT + r + END + ASSISTANT).encode())
                seq += ctx
                mask += [False] * len(ctx)
                logits = lm.prefill([b, *ctx])
                in_call, wit, turn = False, bytearray(), bytearray()
                continue
            text = turn.decode("utf-8", errors="replace")
            return {"seq": bytes(seq), "mask": mask, "lp": lp, "answer": text, "calls": calls, "valid": True, "thoughts": getattr(lm, "thoughts_used", lambda: 0)()}
        if b == ord(CALL) and not in_call:
            in_call = True
        elif in_call:
            wit.append(b)
        else:
            turn.append(b)
        logits = lm.prefill([b])
    return {"seq": bytes(seq), "mask": mask, "lp": lp, "answer": None, "calls": calls, "valid": False, "thoughts": getattr(lm, "thoughts_used", lambda: 0)()}


_AW: dict = {}


def _rollout_init(cfg, cores):
    import multiprocessing as mp
    import os

    ident = mp.current_process()._identity
    os.sched_setaffinity(0, {cores[(ident[0] - 1 if ident else 0) % len(cores)]})
    _AW["cfg"], _AW["ver"] = cfg, -1


def _rollout_job(job):
    import numpy as np

    from lilbits.training.engine_rollouts import _runtime

    ver, arrays, probs, group, seed, kw = job
    if _AW["ver"] != ver:
        _AW["lm"], _AW["ver"] = _runtime(arrays, _AW["cfg"]), ver
    rng = np.random.default_rng(seed)
    return [rollout(_AW["lm"], p, rng, **kw) for p in probs for _ in range(group)]


class AgentSampler:
    """GRPO rollouts on CPU worker processes, each holding the current W8A8 export: `sample(problems, group)` ->
    rollouts in problem order, each problem's group adjacent."""

    def __init__(self, cfg: dict, workers: int = 16):
        import multiprocessing as mp
        import os

        cores = list(range(os.cpu_count() or 1))[-workers:]
        self.n, self.ver, self.arrays = workers, 0, None
        self.pool = mp.get_context("spawn").Pool(workers, initializer=_rollout_init, initargs=(cfg, cores))

    def update(self, arrays: dict) -> None:
        import numpy as np

        self.arrays = {k: np.ascontiguousarray(v) for k, v in arrays.items()}
        self.ver += 1

    def sample(self, probs: list[Problem], group: int, seed: int, **kw) -> list[dict]:
        return self.submit(probs, group, seed, **kw)()

    def submit(self, probs: list[Problem], group: int, seed: int, **kw):
        """Start sampling with the current weights and return at once; calling the result waits for the rollouts.
        The workers run while the caller trains on the GPU."""
        chunks = [probs[i :: self.n] for i in range(self.n)]
        jobs = [(self.ver, self.arrays, c, group, seed * 1000 + i, kw) for i, c in enumerate(chunks) if c]
        pending = self.pool.map_async(_rollout_job, jobs)
        return lambda: self._gather(pending.get(), chunks, len(probs), group)

    def _gather(self, res: list, chunks: list, n_probs: int, group: int) -> list[dict]:
        out: list = [None] * (n_probs * group)
        for i, r in enumerate(res):
            for j in range(len(chunks[i])):
                q = i + j * self.n
                out[q * group : (q + 1) * group] = r[j * group : (j + 1) * group]
        return out

    def close(self) -> None:
        self.pool.close()
        self.pool.join()
