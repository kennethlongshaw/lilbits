"""Synthetic (name, verb) -> answer facts split into group k-folds, for table-SFT rounds.

Every fold has its own names AND its own answer words (both are groups: no name and no answer word is shared between
folds); verbs are the relations and are shared. So fold k + 1 is new in both ways to a model fine-tuned on folds <= k:
"clear the table, load fold k + 1, ask" tests reading the table, not a closed answer set learned in SFT.

Names: reasoning_gym's needle names. Answer words: ordinary WikiText words (lowercase, alphabetic, from the n-gram
pretraining unigram table, skipping the most common function words), each tagged with a frequency band
(0 = most frequent quarter of the pool .. 3 = least) so evaluation can be stratified by fold and band.

Inside a fold, names are split again into `train` and `holdout` (new names, the fold's answer words): a round trains
on a fold's train names, its holdout names measure new names with seen answers.

    from lilbits.fact_folds import FactFolds
    ff = FactFolds.build(k=5, seed=0)          # or FactFolds.load("datasets/factfolds/k5_s0.json")
    ff.fold(0).train / .holdout / .answers   # one fold
    ff.split(2)                              # (train folds, test fold), the usual k-fold use
    ff.stratified(300, folds=[0, 1])         # equal facts per (fold, band) cell
    ff.whole()                               # every fact
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import NamedTuple


class Fact(NamedTuple):
    name: str
    verb: str
    answer: str
    fold: int
    band: int  # answer frequency band, 0 (common) .. 3 (rare)
    holdout: bool  # name held out of SFT inside its fold


@dataclass
class Fold:
    k: int
    names: list[str]
    answers: list[str]  # this fold's answer pool (redraw answers from here during SFT)
    facts: list[Fact] = field(default_factory=list)

    @property
    def train(self) -> list[Fact]:
        return [f for f in self.facts if not f.holdout]

    @property
    def holdout(self) -> list[Fact]:
        return [f for f in self.facts if f.holdout]


@dataclass
class FactFolds:
    folds: list[Fold]
    verbs: list[str]
    band_of: dict[str, int]  # answer word -> frequency band
    meta: dict

    # ---------------------------------------------------------------- build / io
    @classmethod
    def build(cls, k: int = 5, seed: int = 0, per_name: int = 3, n_answers: int = 4000, skip_top: int = 150,
              holdout: float = 0.2, table: str = "runs/ngram/table.pt") -> FactFolds:  # fmt: skip
        import torch
        from reasoning_gym.cognition import needle_data as d

        rng = random.Random(seed)
        names = sorted({n for n in d.NAMES if " " not in n and n.isalpha()})
        verbs = sorted({v for v in d.VERBS if " " not in v})
        low_names = {n.lower() for n in names}
        t1 = torch.load(table, weights_only=False)["t1"]  # keys sorted by frequency
        words = []
        for (w,) in t1.keys[skip_top:]:
            s = w.decode("utf-8", "replace")
            if s.isascii() and s.isalpha() and s.islower() and 3 <= len(s) <= 12 and s not in low_names:
                words.append(s)
            if len(words) == n_answers:
                break
        band_of = {w: 4 * i // len(words) for i, w in enumerate(words)}  # rank quartiles of the pool

        rng.shuffle(names)
        # answers: deal each band round-robin into folds, so every fold has the same band mix
        by_band = [[w for w in words if band_of[w] == b] for b in range(4)]
        fold_ans: list[list[str]] = [[] for _ in range(k)]
        for ws in by_band:
            ws = ws[:]
            rng.shuffle(ws)
            for i, w in enumerate(ws):
                fold_ans[i % k].append(w)
        folds = []
        for j in range(k):
            ns = names[j::k]
            n_hold = round(len(ns) * holdout)
            fold = Fold(j, ns, sorted(fold_ans[j]))
            for i, nm in enumerate(ns):
                for v in rng.sample(verbs, per_name):
                    a = rng.choice(fold.answers)
                    fold.facts.append(Fact(nm, v, a, j, band_of[a], i < n_hold))
            folds.append(fold)
        meta = {"k": k, "seed": seed, "per_name": per_name, "n_answers": len(words), "skip_top": skip_top,
                "holdout": holdout, "table": table}
        return cls(folds, verbs, band_of, meta)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        out = {"meta": self.meta, "verbs": self.verbs, "band_of": self.band_of,
               "folds": [{"k": f.k, "names": f.names, "answers": f.answers, "facts": [list(x) for x in f.facts]}
                         for f in self.folds]}
        path.write_text(json.dumps(out))

    @classmethod
    def load(cls, path: str | Path) -> FactFolds:
        d = json.loads(Path(path).read_text())
        folds = [Fold(f["k"], f["names"], f["answers"], [Fact(*x) for x in f["facts"]]) for f in d["folds"]]
        return cls(folds, d["verbs"], d["band_of"], d["meta"])

    # ---------------------------------------------------------------- views
    def fold(self, k: int) -> Fold:
        return self.folds[k]

    def split(self, k: int) -> tuple[list[Fact], list[Fact]]:
        """Group k-fold: (facts of every other fold, facts of fold k). No name or answer word crosses the split."""
        return [f for x in self.folds if x.k != k for f in x.facts], self.folds[k].facts

    def whole(self, folds: list[int] | None = None, holdout: bool | None = None) -> list[Fact]:
        ks = range(len(self.folds)) if folds is None else folds
        return [f for k in ks for f in self.folds[k].facts if holdout is None or f.holdout == holdout]

    def stratified(self, n: int, folds: list[int] | None = None, holdout: bool | None = None,
                   seed: int = 0) -> list[Fact]:  # fmt: skip
        """About n facts, the same number from every (fold, band) cell (fewer if a cell runs out)."""
        rng = random.Random(seed)
        cells: dict[tuple[int, int], list[Fact]] = {}
        for f in self.whole(folds, holdout):
            cells.setdefault((f.fold, f.band), []).append(f)
        per = max(1, n // max(1, len(cells)))
        return [f for key in sorted(cells) for f in rng.sample(cells[key], min(per, len(cells[key])))]

    def summary(self) -> dict:
        return {"meta": self.meta, "verbs": len(self.verbs),
                "folds": [{"k": f.k, "names": len(f.names), "answers": len(f.answers), "facts": len(f.facts),
                           "train": len(f.train), "holdout": len(f.holdout),
                           "bands": [sum(self.band_of[a] == b for a in f.answers) for b in range(4)]}
                          for f in self.folds]}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="build and save fact folds")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ff = FactFolds.build(a.k, a.seed)
    out = a.out or f"datasets/factfolds/k{a.k}_s{a.seed}.json"
    ff.save(out)
    s = ff.summary()
    print(json.dumps(s, indent=1))
    # sanity: folds disjoint in names and answers
    for i in range(a.k):
        for j in range(i + 1, a.k):
            assert not set(ff.folds[i].names) & set(ff.folds[j].names)
            assert not set(ff.folds[i].answers) & set(ff.folds[j].answers)
    print("saved", out, "| words e.g.", ff.folds[0].answers[:12])
