import torch

from lilbits.models.looped_moe import LoopedMoELM, LoopMoE, routing_overlap


def _model(**kw):
    torch.manual_seed(0)
    a = {"d": 32, "heads": 2, "n_exp": 4, "exp_hidden": 16, "k": 2, "max_loops": 3, "hyper": 8} | kw
    return LoopedMoELM(**a)


def test_hypernetwork_starts_as_noop():
    m = _model()
    m.eval()
    x = torch.randint(0, 256, (2, 20))
    with torch.no_grad():
        on = m(x)[0]
        m.hyper_on = False
        off = m(x)[0]
    assert torch.equal(on, off)


def test_film_is_bounded():
    moe = LoopMoE(16, 4, 8, 2, 2, hyper=8)
    torch.nn.init.normal_(moe.hyp2.weight, std=100.0)
    s = moe.film(torch.randn(50, 16), 1)
    assert s.abs().max() <= 0.5


def test_decode_matches_parallel_forward():
    for kw in ({}, {"n_exp": 1}, {"recipe": False, "hyper": 0}, {"n_mid": 2, "max_loops": 1}):
        m = _model(**kw)
        m.eval()
        prompt = torch.randint(0, 256, (1, 7))
        gen, _ = m.generate(prompt, 10)
        with torch.no_grad():
            logits = m(gen[:, :-1])[0]
        assert torch.equal(logits[:, prompt.shape[1] - 1 :].argmax(-1), gen[:, prompt.shape[1] :]), kw


def test_truncated_bptt_still_trains_shared_block():
    m = _model()
    m.train()
    x = torch.randint(0, 256, (2, 33))
    loss, _ = m.loss(x, loops=3, bptt=1)
    loss.backward()
    assert m.mids[0].moe.w_up.grad is not None and m.mids[0].moe.w_up.grad.abs().sum() > 0
    assert m.first.mlp.up.weight.grad.abs().sum() > 0  # re-injection carries gradient to the first block


def test_per_loop_bias_moves_toward_balance():
    m = _model()
    m.train()
    x = torch.randint(0, 256, (2, 33))
    m(x[:, :-1], loops=2)
    moe = m.mids[0].moe
    loads = {l: c.clone() for l, c in moe.loads.items()}
    moe.update_bias(0.1)
    for l, c in loads.items():
        hot = c.argmax()
        assert moe.bias[l, hot] < 0
    assert moe.bias[2].abs().sum() == 0  # loop 3 never ran: its bias is untouched


def test_routing_overlap():
    a = torch.tensor([[0, 1], [2, 3]])
    assert routing_overlap([a, a.clone()], 1) == [1.0]
    assert routing_overlap([a, torch.tensor([[2, 3], [0, 1]])], 1) == [0.0]


def test_v2_adapter_and_per_expert_film_start_as_noop_and_decode():
    m = _model(loop_in="adapter", per_expert=True)
    m.eval()
    x = torch.randint(0, 256, (1, 12))
    with torch.no_grad():
        on = m(x)[0]
        m.hyper_on = False
        assert torch.equal(on, m(x)[0])
        m.hyper_on = True
    gen, _ = m.generate(x[:, :5], 8)
    with torch.no_grad():
        logits = m(gen[:, :-1])[0]
    assert torch.equal(logits[:, 4:].argmax(-1), gen[:, 5:])


def test_tie_into_loop_keeps_every_expert():
    from lilbits.models.looped_moe import tie_into_loop

    src = _model(n_exp=2, n_mid=2, max_loops=1, hyper=0)
    dst = _model(n_exp=4, loop_in="adapter", per_expert=True)
    tie_into_loop(src, dst)
    m = dst.mids[0].moe
    assert torch.equal(m.w_up[:2], src.mids[0].moe.w_up) and torch.equal(m.w_up[2:], src.mids[1].moe.w_up)
    assert torch.equal(m.router.weight[2:], src.mids[1].moe.router.weight)
    assert torch.equal(dst.first.mlp.up.weight, src.first.mlp.up.weight)
    avg = (src.mids[0].blk.mixer.q.weight + src.mids[1].blk.mixer.q.weight) / 2
    assert torch.allclose(dst.mids[0].blk.mixer.q.weight, avg)


def test_diversity_loss_reaches_router():
    m = _model(loop_in="adapter", per_expert=True)
    m.train()
    x = torch.randint(0, 256, (2, 33))
    loss, info = m.loss(x, loops=3, div_weight=1.0)
    assert 0 < info["route_agree"] <= 1
    loss.backward()
    assert m.mids[0].moe.router.weight.grad.abs().sum() > 0
    assert m.mids[0].moe.probs == []


def test_unique_mixers_decode_matches_parallel():
    m = _model(unique_mixers=True, hyper=0, recipe=False)
    m.eval()
    assert len(m.mids[0].mixers) == 2
    prompt = torch.randint(0, 256, (1, 6))
    gen, _ = m.generate(prompt, 8)
    with torch.no_grad():
        logits = m(gen[:, :-1])[0]
    assert torch.equal(logits[:, 5:].argmax(-1), gen[:, 6:])
