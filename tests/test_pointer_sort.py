import pytest
import torch

from lilbits.models.pointer_sort import (
    ORDERS,
    ChunkPointerConfig,
    ChunkPointerLM,
    ChunkPointerStream,
    PointerSortConfig,
    PointerSortLM,
    PointerSortStream,
    greedy_pointer,
    sinkhorn,
)

ARMS = [(o, "mean") for o in ORDERS] + [("ptr", "twopass"), ("softsort", "twopass")]
CHUNK_ARMS = [("none", "mean"), ("reverse", "mean"), ("ptr", "mean"), ("ptr", "twopass"), ("softsort", "twopass")]


def _chunk(order: str, reader: str = "mean") -> ChunkPointerLM:
    torch.manual_seed(0)
    cfg = ChunkPointerConfig(
        d_outer=32,
        d_main=48,
        heads=2,
        n_enc=1,
        n_chunk=1,
        n_enc2=1,
        n_main2=1,
        n_dec=1,
        group=3,
        max_patch=6,
        order=order,
        reader=reader,
    )
    return ChunkPointerLM(cfg).eval()


def _text(n: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    alpha = torch.tensor(list(b"abcdefgh  ,."))
    return alpha[torch.randint(0, len(alpha), (2, n), generator=g)]


def _model(order: str, **kw) -> PointerSortLM:
    torch.manual_seed(0)
    cfg = PointerSortConfig(d_outer=32, d_main=48, heads=2, n_enc=1, n_main=1, n_dec=1, block=4, order=order, **kw)
    return PointerSortLM(cfg).eval()


def test_sinkhorn_doubly_stochastic_and_greedy_is_permutation():
    torch.manual_seed(0)
    logits = torch.randn(5, 6, 6)
    p = sinkhorn(logits, 30).exp()
    assert torch.allclose(p.sum(-1), torch.ones(5, 6), atol=1e-3)
    assert torch.allclose(p.sum(-2), torch.ones(5, 6), atol=1e-3)
    perm = greedy_pointer(logits)
    assert (perm.sort(-1).values == torch.arange(6)).all()


@pytest.mark.parametrize("order,reader", ARMS)
def test_no_future_leak(order, reader):
    m = _model(order, reader=reader)
    x = torch.randint(0, 256, (2, 22))
    base = m(x)[0]
    for t in range(x.shape[1] - 1):
        x2 = x.clone()
        x2[:, t + 1 :] = torch.randint(0, 256, x2[:, t + 1 :].shape)
        assert torch.allclose(m(x2)[0][:, : t + 1], base[:, : t + 1], atol=1e-5), (order, t)


def test_fixed_orders():
    m = _model("sort")
    xb = torch.tensor([[9, 3, 7, 3]])
    _, perm = m.reorder(xb, m.elements(xb))
    assert perm.tolist() == [[1, 3, 2, 0]]
    m = _model("reverse")
    _, perm = m.reorder(xb, m.elements(xb))
    assert perm.tolist() == [[3, 2, 1, 0]]


@pytest.mark.parametrize("order,reader", [("ptr", "mean"), ("ptr", "twopass"), ("softsort", "twopass")])
def test_pointer_gets_gradient_and_hard_forward(order, reader):
    m = _model(order, reader=reader).train()
    x = torch.randint(0, 256, (2, 17))
    loss, st = m.loss(x)
    loss.backward()
    assert m.pointer.key.weight.grad is not None and m.pointer.key.weight.grad.abs().sum() > 0
    with torch.no_grad():  # the training forward uses the same hard order as inference
        a = m(x[:, :-1])[0]
    m.eval()
    with torch.no_grad():
        b = m(x[:, :-1])[0]
    assert torch.allclose(a, b, atol=1e-5)
    assert 0 <= st["identity_frac"] <= 1


@pytest.mark.parametrize("order,reader", ARMS)
def test_stream_matches_forward(order, reader):
    m = _model(order, reader=reader)
    x = torch.randint(0, 256, (1, 19))
    with torch.no_grad():
        ref = m(x)[0][0]
    s = PointerSortStream(m)
    out = torch.stack([s.feed(int(b)) for b in x[0]])
    assert torch.allclose(out, ref, atol=1e-4)
    assert s.main_steps == 19 // 4


@pytest.mark.parametrize("order,reader", CHUNK_ARMS)
def test_chunk_no_future_leak(order, reader):
    m = _chunk(order, reader)
    x = _text(40)
    base = m(x)[0]
    for t in range(x.shape[1] - 1):
        x2 = x.clone()
        x2[:, t + 1 :] = _text(40, seed=t + 1)[:, t + 1 :]
        assert torch.allclose(m(x2)[0][:, : t + 1], base[:, : t + 1], atol=1e-5), (order, t)


@pytest.mark.parametrize("order,reader", CHUNK_ARMS)
def test_chunk_stream_matches_forward(order, reader):
    m = _chunk(order, reader)
    x = _text(45)[:1]
    with torch.no_grad():
        ref = m(x)[0][0]
    s = ChunkPointerStream(m)
    out = torch.stack([s.feed(int(b)) for b in x[0]])
    assert torch.allclose(out, ref, atol=1e-4)
    assert s.groups >= 2


def test_chunk_pointer_gets_gradient():
    m = _chunk("ptr", "twopass").train()
    loss, st = m.loss(_text(41))
    loss.backward()
    assert m.pointer.gdn.q.weight.grad.abs().sum() > 0
    assert "identity_frac" in st
