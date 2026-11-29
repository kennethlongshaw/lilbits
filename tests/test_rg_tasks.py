import pytest

pytest.importorskip("reasoning_gym")

from lilbits import rg_tasks


def test_examples_splits_and_reads():
    test = rg_tasks.examples("test", 5)
    train = rg_tasks.examples("train", 50, 5)
    assert {e.task for e in test} == set(rg_tasks.TASKS)
    assert not {e.prompt for e in train} & {e.prompt for e in test}
    e = test[0]
    assert e.read(1) == e.prompt and e.prompt.endswith(rg_tasks.SEP)
    assert e.read(2) == e.question + rg_tasks.RS + e.question + rg_tasks.SEP


def test_reward_partial_credit():
    e = next(x for x in rg_tasks.examples("test", 5) if x.task == "chain_sum")
    assert rg_tasks.reward(e, e.answer) == 1.0 == rg_tasks.score(e, e.answer + "\nmore")
    near = e.answer[:-1] + ("1" if e.answer[-1] != "1" else "2")  # last digit wrong
    assert rg_tasks.reward(e, near, shaping=False) == 0.0  # the verifier gives no credit for it
    assert 0 < rg_tasks.reward(e, near) < 1  # similarity credit
    s = next(x for x in rg_tasks.examples("test", 5) if x.task == "spell_backward")
    assert rg_tasks.reward(s, s.answer + " junk") <= 0.9  # the verifier's near-1 score for junk is capped
