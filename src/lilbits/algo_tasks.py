"""Algorithmic reasoning tasks with one difficulty knob each, in a minimal byte format, with exact solvers.

Example 20's deep round: instead of Reasoning Gym's English prompts (mostly fixed instructions), each problem is the
bare structure, and every task has a size n that sets its difficulty. Train on sizes 1..N, test on unseen problems at
those sizes and on sizes N+1..2N (length generalization).

    task   prompt (n = size)                              answer               size range trained / held out
    rev    "rev:kqzpa="                                   "apzqk"              string length 2-8 / 9-16
    add    "add:4821+390="                                "5211"               digits 1-4 / 5-8 (each operand 1..n)
    star   "star:31>58 12>31 31>77 77>40 58>23|31>23="    "31 58 23"           arm length 2-4 / 5-8 (2 arms)
    grid   "grid:4|S..#|.#..|...#|#.G.="                  "ddrr..."            side 3-5 / 6-8 (shortest path moves)

star is the path-star task (Bachmann & Nagarajan 2024, "The pitfalls of next-token prediction"): two arms leave the
start, the goal is the last node of one arm, edges are shuffled. Predicting the path forward needs the model to plan
(which arm leads to the goal); teacher forcing lets it learn a shortcut for every byte but the first decision.

Each task has an exact solver that reads only the prompt (`solve`), a checker that accepts any correct answer
(`check`: for grid, any shortest path, not one string) and a graded partial credit for RL (`credit`, in [0, 1)).
`trace=True` formats are the positive controls: add answers least-significant digit first (Lee et al. 2023) and
star answers the path goal-first (each node has one parent, so walking back from the goal needs no planning).

    problems(task, sizes, n, seed, trace=False)  [Problem(task, size, prompt, answer)]
    examples(split, n_per_size, tasks="algo")    the train / test / hard splits as Example-like objects
    solve(prompt) / check(prompt, text) / credit(prompt, text)
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field
from functools import cache

END = "\n"
RS = "\x1e"  # between reads of the prompt (as lilbits --reads and rg_tasks)
PAUSE = "\x1f"  # a think slot after the question (Goyal et al. 2023, pause tokens)
TRAIN_SIZES = {"rev": range(2, 9), "add": range(1, 5), "star": range(2, 5), "grid": range(3, 6)}
HARD_SIZES = {"rev": range(9, 17), "add": range(5, 9), "star": range(5, 9), "grid": range(6, 9)}
SEEDS = {"train": 11, "test": 12, "hard": 13}
TASK_SETS = {"algo": ("rev", "add", "star", "grid"), "algo_trace": ("rev", "add", "star", "grid")}
MOVES = {"u": (-1, 0), "d": (1, 0), "l": (0, -1), "r": (0, 1)}


@dataclass(frozen=True)
class Problem:
    task: str
    size: int
    prompt: str  # ends with "="
    answer: str  # without END
    entry: dict = field(default_factory=dict, compare=False)

    @property
    def question(self) -> str:
        return self.prompt[:-1]

    def read(self, n: int = 1, pause: int = 0) -> str:
        """The prompt with the question read n times: q RS q RS ... q=, and `pause` PAUSE bytes before the "="
        (think slots: prefill cost only)."""
        if n <= 1 and not pause:
            return self.prompt
        return RS.join([self.question] * n) + PAUSE * pause + "="


# --- generators ---------------------------------------------------------------------------------------------------


def _rev(n: int, rng: random.Random, trace: bool) -> tuple[str, str]:
    s = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(n))
    return f"rev:{s}=", s[::-1]


def _add(n: int, rng: random.Random, trace: bool) -> tuple[str, str]:
    # the larger operand has exactly n digits, the other 1..n
    a = rng.randint(10 ** (n - 1) if n > 1 else 0, 10**n - 1)
    m = rng.randint(1, n)
    b = rng.randint(10 ** (m - 1) if m > 1 else 0, 10**m - 1)
    if rng.random() < 0.5:
        a, b = b, a
    s = str(a + b)
    return f"add:{a}+{b}=", s[::-1] if trace else s


def _star(n: int, rng: random.Random, trace: bool) -> tuple[str, str]:
    labels = rng.sample(range(10, 100), 2 * n + 1)
    start, arms = labels[0], [labels[1 : n + 1], labels[n + 1 :]]
    edges = []
    for arm in arms:
        prev = start
        for v in arm:
            edges.append(f"{prev}>{v}")
            prev = v
    rng.shuffle(edges)
    arm = arms[rng.randrange(2)]
    path = [start, *arm]
    ans = " ".join(map(str, path[::-1] if trace else path))
    return f"star:{' '.join(edges)}|{start}>{arm[-1]}=", ans


def _grid(n: int, rng: random.Random, trace: bool) -> tuple[str, str]:
    while True:
        cells = [["#" if rng.random() < 0.25 else "." for _ in range(n)] for _ in range(n)]
        free = [(r, c) for r in range(n) for c in range(n) if cells[r][c] == "."]
        if len(free) < 2:
            continue
        (sr, sc), (gr, gc) = rng.sample(free, 2)
        cells[sr][sc], cells[gr][gc] = "S", "G"
        prompt = f"grid:{n}|" + "|".join("".join(row) for row in cells) + "="
        path = _bfs(prompt)
        if path is not None and len(path) >= 2:  # solvable and not trivial
            return prompt, path


GEN = {"rev": _rev, "add": _add, "star": _star, "grid": _grid}


# --- solvers and checkers (read only the prompt) --------------------------------------------------------------------


def _parse_grid(prompt: str):
    rows = prompt[len("grid:") : -1].split("|")[1:]
    find = lambda ch: next((r, c) for r, row in enumerate(rows) for c, x in enumerate(row) if x == ch)
    return rows, find("S"), find("G")


def _bfs(prompt: str) -> str | None:
    """Shortest move string from S to G; ties broken by the move order u, d, l, r (BFS from S)."""
    rows, s, g = _parse_grid(prompt)
    n = len(rows)
    prev = {s: None}
    q = deque([s])
    while q:
        cur = q.popleft()
        if cur == g:
            break
        for m, (dr, dc) in MOVES.items():
            nxt = (cur[0] + dr, cur[1] + dc)
            if 0 <= nxt[0] < n and 0 <= nxt[1] < n and rows[nxt[0]][nxt[1]] != "#" and nxt not in prev:
                prev[nxt] = (cur, m)
                q.append(nxt)
    if g not in prev:
        return None
    out, cur = [], g
    while prev[cur] is not None:
        cur, m = prev[cur]
        out.append(m)
    return "".join(out[::-1])


def _walk(prompt: str, moves: str) -> tuple[int, bool]:
    """(number of legal moves before the first illegal one, whether the walk ends on G after all moves legal)."""
    rows, (r, c), g = _parse_grid(prompt)
    n = len(rows)
    for i, m in enumerate(moves):
        if m not in MOVES:
            return i, False
        r, c = r + MOVES[m][0], c + MOVES[m][1]
        if not (0 <= r < n and 0 <= c < n) or rows[r][c] == "#":
            return i, False
    return len(moves), (r, c) == g


def solve(prompt: str, trace: bool = False) -> str:
    """The reference answer computed from the prompt alone (independent of the generator)."""
    task, body = prompt.split(":", 1)
    body = body[:-1]
    if task == "rev":
        return body[::-1]
    if task == "add":
        a, b = body.split("+")
        s = str(int(a) + int(b))
        return s[::-1] if trace else s
    if task == "star":
        edges, q = body.split("|")
        parent = {int(v): int(u) for u, v in (e.split(">") for e in edges.split())}
        start, goal = map(int, q.split(">"))
        path = [goal]
        while path[-1] != start:
            path.append(parent[path[-1]])
        return " ".join(map(str, path if trace else path[::-1]))
    if task == "grid":
        path = _bfs(prompt)
        assert path is not None
        return path
    raise ValueError(task)


def check(prompt: str, text: str, trace: bool = False) -> bool:
    """Exact correctness of a generated answer (any shortest path counts for grid)."""
    got = text.split(END, 1)[0].strip()
    if prompt.startswith("grid:"):
        ref = _bfs(prompt)
        n_ok, at_goal = _walk(prompt, got)
        return ref is not None and at_goal and n_ok == len(got) == len(ref)
    return got == solve(prompt, trace)


def credit(prompt: str, text: str, trace: bool = False) -> float:
    """Graded partial credit for RL, 1.0 only when `check` passes: the share of the reference's leading bytes /
    tokens / moves that are right (grid: legal moves that keep to a shortest path's length), times 0.9."""
    if check(prompt, text, trace):
        return 1.0
    got = text.split(END, 1)[0].strip()
    if prompt.startswith("grid:"):
        ref = _bfs(prompt) or ""
        n_ok, _ = _walk(prompt, got[: len(ref)])
        return 0.9 * n_ok / max(1, len(ref)) * (len(got) <= len(ref))
    ref = solve(prompt, trace)
    a, b = (got.split(), ref.split()) if prompt.startswith("star:") else (got, ref)
    ok = 0
    for x, y in zip(a, b, strict=False):
        if x != y:
            break
        ok += 1
    return 0.9 * ok / max(len(b), len(a), 1)


# --- datasets -------------------------------------------------------------------------------------------------------


def problems(task: str, sizes, n: int, seed: int, trace: bool = False) -> list[Problem]:
    rng = random.Random(f"{task}/{seed}")
    out = []
    for size in sizes:
        for _ in range(n):
            p, a = GEN[task](size, rng, trace)
            out.append(Problem(task, size, p, a, {"trace": trace}))
    return out


@cache
def examples(split: str, n_per_size: int, n_test: int = 50, tasks: str = "algo") -> list[Problem]:
    """split train / test: TRAIN_SIZES (train drops every prompt in a test split of n_test per size); hard:
    HARD_SIZES. tasks "algo_trace": the positive-control answer formats (add reversed, star goal-first)."""
    trace = tasks == "algo_trace"
    sizes = HARD_SIZES if split == "hard" else TRAIN_SIZES
    out = []
    for t in TASK_SETS[tasks]:
        out += problems(t, sizes[t], n_per_size, SEEDS[split], trace)
    if split == "train":
        seen = {p.prompt for p in examples("test", n_test, tasks=tasks)}
        out = [p for p in out if p.prompt not in seen]
    return out


def score(ex: Problem, text: str) -> float:
    return float(check(ex.prompt, text, ex.entry.get("trace", False)))


def reward(ex: Problem, text: str, shaping: bool = True) -> float:
    return credit(ex.prompt, text, ex.entry.get("trace", False)) if shaping else score(ex, text)


def fresh(n: int, seed: int, tasks: str = "algo", sizes: dict | None = None, exclude: frozenset = frozenset()):
    """n new problems (task and size uniform over the set's tasks and `sizes`, TRAIN_SIZES by default) from a seed
    that no split uses, skipping any prompt in `exclude`: unlimited training data for RL and large eval sets."""
    trace = tasks == "algo_trace"
    sizes = sizes or TRAIN_SIZES
    rng = random.Random(f"fresh/{tasks}/{seed}")
    out: list[Problem] = []
    while len(out) < n:
        t = rng.choice(TASK_SETS[tasks])
        size = rng.choice(list(sizes[t]))
        p, a = GEN[t](size, rng, trace)
        if p not in exclude:
            out.append(Problem(t, size, p, a, {"trace": trace}))
    return out
