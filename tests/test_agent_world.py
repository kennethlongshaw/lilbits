import random

import numpy as np
import pytest

pytest.importorskip("reasoning_gym")

from lilbits import agent_world as W


@pytest.fixture(scope="module")
def probs():
    return W.problems("test", 0, 5) + W.problems("test", 2, 3)


def test_solutions_check_and_score(probs):
    rng = random.Random(0)
    for p in probs:
        _, witness, answer = W.solution(p)
        assert W.check(p, witness) == "ok", (p.task, witness)
        assert W.score(p, answer) == 1.0
        bad = W.wrong_witness(p, rng)
        assert bad is not None and W.check(p, bad) not in ("ok", "bad format")
        assert W.check(p, "nonsense") == "bad format"


def test_seeds_are_disjoint():
    a = {p.question for p in W.problems("train", 0, 20)}
    b = {p.question for p in W.problems("test", 0, 20)}
    c = {p.question for p in W.problems("train", 0, 20, block=1)}
    assert not a & b and not a & c


def test_episode_masks_only_assistant_bytes(probs):
    p = probs[0]
    data, mask = W.episode(p, random.Random(1), wrong_first=True)
    assert len(data) == len(mask)
    text = data.decode()
    user = (W.USER + p.question + W.END).encode()
    assert data.startswith(user) and not any(mask[: len(user)])
    trained = bytes(b for b, m in zip(data, mask) if m).decode()
    assert "Guess" in trained and p.answer in trained and W.RESULT not in trained
    assert text.count(W.RESULT) == 2


class ScriptLM:
    """Emits a fixed byte script, one byte per prefill call, whatever it is fed."""

    def __init__(self, script: bytes):
        self.script, self.i = script, 0

    def reset(self):
        pass

    def prefill(self, toks):
        lg = np.zeros(256, np.float32)
        lg[self.script[min(self.i, len(self.script) - 1)]] = 1
        self.i += 1
        return lg


def test_run_episode_executes_the_tool(probs):
    p = probs[0]
    _, witness, answer = W.solution(p)
    lm = ScriptLM((W.CALL + "check " + witness + W.END + answer + W.END).encode())
    out = W.run_episode(lm, p)
    assert out["answer"] == answer and out["valid"]
    assert out["calls"] == [("check " + witness, "ok")]


def test_rollout_records_generated_bytes_and_runs_the_tool(probs):
    p = probs[0]
    _, witness, answer = W.solution(p)
    script = (W.CALL + "check " + witness + W.END + answer + W.END).encode()
    lm = ScriptLM(script)
    lm.prefill = lambda toks, lm=lm: _peaked(lm)
    out = W.rollout(lm, p, np.random.default_rng(0))
    assert out["answer"] == answer and out["calls"] == [("check " + witness, "ok")] and out["valid"]
    gen = bytes(b for b, m in zip(out["seq"], out["mask"]) if m)
    assert gen == script and out["lp"] > -1e-3
    assert (W.RESULT + "ok" + W.END + W.ASSISTANT).encode() in out["seq"]


def _peaked(lm):
    lg = np.full(256, -50.0, np.float32)
    lg[lm.script[min(lm.i, len(lm.script) - 1)]] = 50.0
    lm.i += 1
    return lg


def test_general_tools(probs):
    import random

    rng = random.Random(0)
    for p in probs:
        for q, call, _ in W.general_tool_pairs(p):
            r = W.run_tool(p, call, q)
            assert r.isdigit() or (call.startswith("line") and r.strip()), (call, r)
        data, mask = W.general_tool_episode(p, rng)
        assert W.CALL in data.decode() and any(mask)
    assert W.run_tool(probs[0], "calc 1+2*3", "") == "7" and W.run_tool(probs[0], "calc __import__", "") == "bad format"
    assert W.run_tool(probs[0], "fly away", "") == "unknown tool"
