import pytest
import torch

from lilbits.models.context_agg import ContextAggConfig, ContextAggHNet, ContextAggStream

TEXT = b"It was the best of times, it was the worst of times; it was the age of wisdom...  \n\nHAMLET:\nTo be, or not."


def make(agg: str, align: str = "start") -> ContextAggHNet:
    torch.manual_seed(0)
    m = ContextAggHNet(ContextAggConfig(d_outer=32, d_main=48, heads_outer=2, heads_main=2, n_enc=1, n_main=2,
                                        n_dec=1, align=align, max_patch=8, agg=agg, agg_at=1, agg_dim=16,
                                        agg_heads=2))  # fmt: skip
    torch.nn.init.normal_(m.agg.o.weight, std=0.2)  # the block starts as the identity: make it matter
    return m.eval()


@pytest.mark.parametrize("agg", ["sum", "mean", "softmax"])
def test_causal(agg):
    m = make(agg)
    x = torch.tensor([list(TEXT)])
    x2 = x.clone()
    x2[0, 50:] = ord("z")
    with torch.no_grad():
        a, b = m(x)[0], m(x2)[0]
    assert torch.allclose(a[0, :50], b[0, :50], atol=1e-6)
    assert not torch.allclose(a[0, 51:], b[0, 51:], atol=1e-3)


@pytest.mark.parametrize("agg", ["sum", "mean", "softmax"])
@pytest.mark.parametrize("align", ["start", "end"])
def test_stream_matches_forward(agg, align):
    m = make(agg, align)
    x = torch.tensor([list(TEXT)])
    with torch.no_grad():
        full = m(x)[0][0]
    s = ContextAggStream(m)
    step = torch.stack([s.feed(int(b)) for b in TEXT])
    assert torch.allclose(full, step, atol=1e-4)
    assert s.cache_bytes() == 2 * len(TEXT) * 16 * 4


def test_starts_as_identity():
    torch.manual_seed(0)
    m = make("mean")
    torch.nn.init.zeros_(m.agg.o.weight)
    z, r = torch.randn(1, 3, 48), torch.randn(1, 3, 32)
    k, v = m.agg.keys_values(torch.randn(1, 10, 32))
    assert torch.equal(m.agg(z, r, k, v, torch.tensor([[0, 4, 9]])), z)
