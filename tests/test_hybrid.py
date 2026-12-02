import torch

from lilbits.models.hybrid import HybridLM


def test_hybrid_decode_cache_matches_full_forward():
    torch.manual_seed(0)
    for branches, layers in ((("gdn", "attn", "conv", "reread"), 2), (("attn",), 2), (("conv",), 1), (("reread",), 1)):
        m = HybridLM(32, layers, branches).eval()
        x = torch.randint(0, 256, (2, 40))
        with torch.no_grad():
            full = m(x)
            c = m.new_cache()
            parts = [m(x[:, :20], c)] + [m(x[:, i : i + 1], c) for i in range(20, 30)] + [m(x[:, 30:], c)]
        assert torch.allclose(full, torch.cat(parts, 1), atol=1e-4)


def test_hybrid_trains_and_reports_gains():
    torch.manual_seed(0)
    m = HybridLM(32, 2)
    x = torch.randint(0, 256, (2, 33))
    loss, _ = m.loss(x, torch.ones(2, 32))
    loss.backward()
    assert all(b.gain.grad is not None for b in m.blocks)
    assert set(m.gains()) == {"gdn", "attn", "conv", "reread"}


def test_gated_reread_skip_matches_full_forward():
    torch.manual_seed(0)
    m = HybridLM(32, 2, gate_reread=True).eval()
    x = torch.randint(0, 256, (1, 30))
    for thr in (0.0, 1.01):  # never skip / always skip: the cached decode must match the full forward either way
        for b in m.blocks:
            b.gate_threshold = thr
        with torch.no_grad():
            full = m(x)
            c = m.new_cache()
            inc = torch.cat([m(x[:, :15], c)] + [m(x[:, i : i + 1], c) for i in range(15, 30)], 1)
        assert torch.allclose(full, inc, atol=1e-4)


def test_gated_reread_gate_target_trains_the_gate():
    torch.manual_seed(0)
    m = HybridLM(32, 2, gate_reread=True)
    x = torch.randint(0, 256, (2, 33))
    target = torch.tensor([[1] * 32, [0] * 32])
    loss, info = m.loss(x, torch.ones(2, 32), gate_target=target, gate_l1=0.01)
    loss.backward()
    assert "gate_bce" in info and m.blocks[0].read_gate.weight.grad.abs().sum() > 0
