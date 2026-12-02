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
