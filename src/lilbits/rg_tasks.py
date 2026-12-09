"""A small, easy subset of Reasoning Gym (open-thought/reasoning-gym) as byte-level prompt / answer pairs.

Reasoning Gym generates tasks procedurally from a seed and scores answers with each task's own verifier. Byte models of
~0.5M params cannot do most of its 100+ tasks, so this keeps four short ones at their easiest settings:

    spell_backward          "Spell this word backward (example: sun -> nus): splat"         -> "talps"   (3-6 letters)
    chain_sum               "... arithmetic problem: 4 + 13 =" -> "17"                         (2 terms, 1-2 digits)
    word_sequence_reversal  "... Reverse this list of words: hundred, go, acute"  -> "acute, go, hundred" (2-3 words)
    letter_counting         'How many times does the letter "h" appear in the text: "..."?' -> "3"       (1-3 words)

`TASK_SETS["plan"]` is a second set of small graph / planning problems (prompts of 250-700 bytes, mostly fixed
instruction text):

    path_star        path from the center of a 2-arm star graph to a goal leaf ("|17 32|17 63|32 15|63 97/17 97 = ")
                     -> "17 63 97" (random labels < 100, arms of 2-3 edges); the goal comes after the edges, so a model
                     that reads once must keep every edge until it learns which arm matters
    shortest_path    shortest up / down / left / right moves on a 3x3-4x4 grid with walls, or "infeasible"
    maze             fewest steps to the goal in a 5x5-6x6 maze (2-4 steps)
    course_schedule  can 3-5 courses with prerequisites all be taken (cycle detection) -> True / False

Each example is formatted as `question` + "\\nAnswer: " (the prompt) and `answer` + "\\n" (the completion; generation
stops at the newline). Train and test come from different seeds, and train drops every prompt that is also in test
(the word tasks draw from a fixed word list, so repeats happen).

    examples("train", n_per_task=5000, tasks="easy")  [Example(task, prompt, answer, entry, question)]
                                        (splits: train, test = same settings, hard = HARD settings, out of
                                        distribution)
    ex.read(n)                          the prompt with the question read n times: q RS q RS ... q + "\\nAnswer: "
                                        (RS = 0x1E, the separator of example 19 and `lilbits --reads`)
    score(ex, text)                     the task's own verifier on a generated answer (1.0 = right)
    reward(ex, text)                    partial credit for RL: 1 if exact, else the verifier's partial score (capped at
                                        0.9) or 0.5 x the character similarity to the answer, whichever is higher

Needs the `rg` extra: `uv sync --extra rg`.
"""

from __future__ import annotations

import difflib
import warnings
from dataclasses import dataclass
from functools import cache

TASKS: dict[str, dict] = {
    "spell_backward": {"min_word_len": 3, "max_word_len": 6},
    "chain_sum": {"min_terms": 2, "max_terms": 2, "min_digits": 1, "max_digits": 2, "allow_negation": False},
    "word_sequence_reversal": {"min_words": 2, "max_words": 3},
    "letter_counting": {"min_words": 1, "max_words": 3},
}
PLAN: dict[str, dict] = {
    "path_star": {"degree": 2, "node_range": 100, "min_path_length": 2, "max_path_length": 3},
    "shortest_path": {"min_rows": 3, "max_rows": 4, "min_cols": 3, "max_cols": 4, "p_blocked": 0.3},
    "maze": {"min_dist": 2, "max_dist": 4, "min_grid_size": 5, "max_grid_size": 6},
    "course_schedule": {"min_num_courses": 3, "max_num_courses": 5, "min_num_prerequisites": 1,
                        "max_num_prerequisites": 2, "min_cycle_length": 3, "max_cycle_length": 3},
}  # fmt: skip
# The 10-task target set: the easy and planning tasks above plus word sorting and family relations, one fixed
# benchmark for every run (letter_counting at 2-3 words so "1" is not most of the answers).
TARGET: dict[str, dict] = {
    **{k: v for k, v in TASKS.items() if k != "letter_counting"},
    "letter_counting": {"min_words": 2, "max_words": 3},
    "word_sorting": {"min_words": 3, "max_words": 4, "min_word_length": 3, "max_word_length": 6},
    "family_relationships": {"min_family_size": 3, "max_family_size": 4},
    **PLAN,
}
# Logic set for the deep benchmark (examples/21_deep_reasoning.py): tasks with a real size knob.
LOGIC: dict[str, dict] = {  # level 0 (easy)
    "knights_knaves": {"n_people": 2, "depth_constraint": 2, "width_constraint": 2},
    "circuit_logic": {"min_terms": 2, "max_terms": 3, "min_inputs": 2, "max_inputs": 3},
    "mini_sudoku": {"min_empty": 3, "max_empty": 5},
    "course_schedule": PLAN["course_schedule"],
    # recall over a haystack of ~30-byte statements: ~0.3-0.6 KB at L0, ~1-1.5 KB, ~2-3 KB, held-out L3 ~5-8 KB
    "needle_haystack": {"min_num_statements": 10, "max_num_statements": 20},
}
# Harder levels of the logic set: logic1 (medium) and logic2 (hard) are the curriculum ladder, logic3 is held out.
_CS = PLAN["course_schedule"]
LOGIC1: dict[str, dict] = {
    "knights_knaves": {"n_people": 3, "depth_constraint": 2, "width_constraint": 2},
    "circuit_logic": {"min_terms": 4, "max_terms": 4, "min_inputs": 3, "max_inputs": 3},
    "mini_sudoku": {"min_empty": 6, "max_empty": 8},
    "course_schedule": {**_CS, "min_num_courses": 6, "max_num_courses": 7, "max_cycle_length": 4},
    "needle_haystack": {"min_num_statements": 30, "max_num_statements": 50},
}
LOGIC2: dict[str, dict] = {
    "knights_knaves": {"n_people": 4, "depth_constraint": 2, "width_constraint": 2},
    "circuit_logic": {"min_terms": 5, "max_terms": 5, "min_inputs": 4, "max_inputs": 4},
    "mini_sudoku": {"min_empty": 9, "max_empty": 10},
    "course_schedule": {**_CS, "min_num_courses": 8, "max_num_courses": 10, "max_cycle_length": 5},
    "needle_haystack": {"min_num_statements": 60, "max_num_statements": 100},
}
LOGIC3: dict[str, dict] = {
    "knights_knaves": {"n_people": 5, "depth_constraint": 2, "width_constraint": 2},
    "circuit_logic": {"min_terms": 6, "max_terms": 6, "min_inputs": 4, "max_inputs": 4},
    "mini_sudoku": {"min_empty": 11, "max_empty": 12},
    "course_schedule": {**_CS, "min_num_courses": 11, "max_num_courses": 13, "max_cycle_length": 6},
    "needle_haystack": {"min_num_statements": 150, "max_num_statements": 250},
}
# Ten more tasks with the same four-level ladder (L0 trained ... L2 trained, L3 held out): the target set's tasks
# plus base conversion, so the world's direct-answer benchmark covers 14 tasks (graph_color and propositional_logic
# stay out, kept for an unseen-task test).
_W = "min_word_length", "max_word_length"
WIDE_LEVELS: list[dict[str, dict]] = [
    {"spell_backward": {"min_word_len": 3, "max_word_len": 6},
     "chain_sum": {"min_terms": 2, "max_terms": 2, "min_digits": 1, "max_digits": 2, "allow_negation": False},
     "word_sequence_reversal": {"min_words": 2, "max_words": 3},
     "letter_counting": {"min_words": 2, "max_words": 3},
     "word_sorting": {"min_words": 3, "max_words": 4, _W[0]: 3, _W[1]: 6},
     "family_relationships": {"min_family_size": 3, "max_family_size": 4},
     "path_star": {"degree": 2, "node_range": 100, "min_path_length": 2, "max_path_length": 3},
     "shortest_path": {"min_rows": 3, "max_rows": 4, "min_cols": 3, "max_cols": 4, "p_blocked": 0.3},
     "maze": {"min_dist": 2, "max_dist": 4, "min_grid_size": 5, "max_grid_size": 6},
     "base_conversion": {"min_base": 2, "max_base": 10, "min_value": 0, "max_value": 100}},
    {"spell_backward": {"min_word_len": 5, "max_word_len": 7},
     "chain_sum": {"min_terms": 2, "max_terms": 3, "min_digits": 2, "max_digits": 2, "allow_negation": False},
     "word_sequence_reversal": {"min_words": 3, "max_words": 4},
     "letter_counting": {"min_words": 3, "max_words": 4},
     "word_sorting": {"min_words": 4, "max_words": 5, _W[0]: 3, _W[1]: 6},
     "family_relationships": {"min_family_size": 4, "max_family_size": 5},
     "path_star": {"degree": 2, "node_range": 100, "min_path_length": 3, "max_path_length": 4},
     "shortest_path": {"min_rows": 4, "max_rows": 4, "min_cols": 4, "max_cols": 4, "p_blocked": 0.3},
     "maze": {"min_dist": 3, "max_dist": 5, "min_grid_size": 6, "max_grid_size": 7},
     "base_conversion": {"min_base": 2, "max_base": 12, "min_value": 0, "max_value": 1000}},
    {"spell_backward": {"min_word_len": 7, "max_word_len": 9},
     "chain_sum": {"min_terms": 3, "max_terms": 3, "min_digits": 2, "max_digits": 3, "allow_negation": False},
     "word_sequence_reversal": {"min_words": 4, "max_words": 5},
     "letter_counting": {"min_words": 4, "max_words": 6},
     "word_sorting": {"min_words": 5, "max_words": 6, _W[0]: 3, _W[1]: 6},
     "family_relationships": {"min_family_size": 5, "max_family_size": 6},
     "path_star": {"degree": 2, "node_range": 100, "min_path_length": 4, "max_path_length": 5},
     "shortest_path": {"min_rows": 5, "max_rows": 5, "min_cols": 5, "max_cols": 5, "p_blocked": 0.3},
     "maze": {"min_dist": 5, "max_dist": 6, "min_grid_size": 7, "max_grid_size": 8},
     "base_conversion": {"min_base": 2, "max_base": 16, "min_value": 0, "max_value": 10000}},
    {"spell_backward": {"min_word_len": 9, "max_word_len": 11},
     "chain_sum": {"min_terms": 4, "max_terms": 4, "min_digits": 3, "max_digits": 3, "allow_negation": False},
     "word_sequence_reversal": {"min_words": 6, "max_words": 7},
     "letter_counting": {"min_words": 6, "max_words": 8},
     "word_sorting": {"min_words": 7, "max_words": 8, _W[0]: 3, _W[1]: 6},
     "family_relationships": {"min_family_size": 7, "max_family_size": 8},
     "path_star": {"degree": 2, "node_range": 100, "min_path_length": 6, "max_path_length": 7},
     "shortest_path": {"min_rows": 6, "max_rows": 6, "min_cols": 6, "max_cols": 6, "p_blocked": 0.3},
     "maze": {"min_dist": 7, "max_dist": 8, "min_grid_size": 9, "max_grid_size": 10},
     "base_conversion": {"min_base": 2, "max_base": 16, "min_value": 0, "max_value": 100000}},
]  # fmt: skip
TASK_SETS = {"easy": TASKS, "plan": PLAN, "target": TARGET, "logic": LOGIC, "logic1": LOGIC1, "logic2": LOGIC2,
             "logic3": LOGIC3, **{f"wide{i}": {**[LOGIC, LOGIC1, LOGIC2, LOGIC3][i], **lv}
                                 for i, lv in enumerate(WIDE_LEVELS)}}  # fmt: skip
ROW = "|"  # multi-line answers (mini_sudoku) are kept on one line, rows joined by ROW, so END can stop generation
# The "hard" split: every task one notch past its training settings (longer words / numbers / lists, bigger graphs,
# longer paths), to see whether a model learned the procedure or only the training sizes.
HARD: dict[str, dict] = {
    "spell_backward": {"min_word_len": 7, "max_word_len": 9},
    "chain_sum": {"min_digits": 3, "max_digits": 3},
    "word_sequence_reversal": {"min_words": 4, "max_words": 5},
    "letter_counting": {"min_words": 4, "max_words": 6},
    "path_star": {"min_path_length": 4, "max_path_length": 5},
    "shortest_path": {"min_rows": 5, "max_rows": 5, "min_cols": 5, "max_cols": 5},
    "maze": {"min_dist": 5, "max_dist": 6, "min_grid_size": 7, "max_grid_size": 8},
    "course_schedule": {"min_num_courses": 6, "max_num_courses": 7, "max_cycle_length": 4},
    "knights_knaves": {"n_people": 3},
    "circuit_logic": {"min_terms": 4, "max_terms": 4, "min_inputs": 3, "max_inputs": 3},
    "mini_sudoku": {"min_empty": 6, "max_empty": 8},
    "word_sorting": {"min_words": 5, "max_words": 6},
    "family_relationships": {"min_family_size": 5, "max_family_size": 6},
}
RS = "\x1e"  # between reads of the question
SEEDS = {"train": 1, "test": 2, "hard": 3}
SEP = "\nAnswer: "
END = "\n"


@dataclass(frozen=True)
class Example:
    task: str
    prompt: str  # question + SEP
    answer: str  # without END
    entry: dict
    question: str = ""

    def read(self, n: int = 1, pause: int = 0) -> str:
        """The prompt with the question read n times (n = 1: self.prompt), and `pause` think bytes before SEP."""
        if n <= 1 and not pause:
            return self.prompt
        return RS.join([self.question] * n) + "\x1f" * pause + SEP


@cache
def _datasets(split: str, n_per_task: int, tasks: str = "easy"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import reasoning_gym as rg

        return {t: rg.create_dataset(t, size=n_per_task, seed=SEEDS[split] * 1000 + i,
                                     **{**cfg, **(HARD[t] if split == "hard" else {})})
                for i, (t, cfg) in enumerate(TASK_SETS[tasks].items())}  # fmt: skip


@cache
def examples(split: str, n_per_task: int, n_test: int = 200, tasks: str = "easy") -> list[Example]:
    """n_per_task examples of every task in the set (the train split drops prompts that appear in a test split of
    n_test). split "hard": the HARD settings (never trained on)."""
    if split not in SEEDS:
        raise ValueError(f"split must be train or test, not {split!r}")
    seen = {e.prompt for e in examples("test", n_test, tasks=tasks)} if split == "train" else set()
    out = []
    for t, ds in _datasets(split, n_per_task, tasks).items():
        for i in range(len(ds)):
            try:
                e = ds[i]
            except RuntimeError:  # maze's generator gives up on a few seeds of small grids
                continue
            q = e["question"].strip()
            ex = Example(t, q + SEP, str(e["answer"]).replace("\n", ROW), e, q)
            if ex.prompt not in seen:
                out.append(ex)
    return out


def score(ex: Example, text: str) -> float:
    """The task's verifier on the generated text up to the first newline (1.0 = right)."""
    tasks = next(k for k, v in TASK_SETS.items() if ex.task in v)
    ds = _datasets("test", 1, tasks)[ex.task]  # score_answer depends only on the entry, not on the dataset
    return float(ds.score_answer(text.split(END, 1)[0].strip().replace(ROW, "\n"), ex.entry))


def reward(ex: Example, text: str, shaping: bool = True) -> float:
    """GRPO reward with partial credit: 1 for the exact answer; otherwise the task verifier's own partial score
    (Reasoning Gym's default gives len(answer) / len(output) when the output contains the answer, spell_backward
    grades near misses; capped at 0.9 because spell_backward gives "talps extra" 0.9999) or 0.5 x difflib similarity
    to the reference, whichever is higher ("3x" for 37 earns 0.25). shaping=False: the plain verifier score."""
    got = text.split(END, 1)[0].strip()
    v = score(ex, text)
    if not shaping:
        return v
    if got == ex.answer.strip():
        return 1.0
    return max(min(v, 0.9), 0.5 * difflib.SequenceMatcher(None, got, ex.answer.strip()).ratio())
