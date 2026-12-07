import pytest
import torch

from lilbits.mixers.grassmann import GrassmannMixer, plucker
from lilbits.models.grassmann_lm import ByteLM


def _idx(r):
    return torch.triu_indices(r, r, 1)


def test_plucker_is_a_grassmann_invariant():
    """Any other basis of the same plane gives the same Plücker vector up to the determinant of the change of basis,
    so the normalized vector depends only on the subspace (up to sign); swapping u, v flips the sign."""
    torch.manual_seed(0)
    r = 6
    iu, ju = _idx(r)
    u, v = torch.randn(r, dtype=torch.float64), torch.randn(r, dtype=torch.float64)
    a, b, c, d = 1.3, -0.4, 0.7, 2.1
    p = plucker(u, v, iu, ju)
    torch.testing.assert_close(plucker(a * u + b * v, c * u + d * v, iu, ju), (a * d - b * c) * p)
    torch.testing.assert_close(plucker(v, u, iu, ju), -p)
    assert plucker(u, 3 * u, iu, ju).abs().max() < 1e-12  # degenerate pair: not a plane


def test_plucker_relations_hold():
    """Decomposable 2-vectors satisfy the quadratic Plücker relations p_ij p_kl - p_ik p_jl + p_il p_jk = 0."""
    torch.manual_seed(0)
    r = 5
    iu, ju = _idx(r)
    p = plucker(torch.randn(r, dtype=torch.float64), torch.randn(r, dtype=torch.float64), iu, ju)
    P = torch.zeros(r, r, dtype=torch.float64)
    P[iu, ju] = p
    P = P - P.T
    for i, j, k, l in [(0, 1, 2, 3), (0, 1, 2, 4), (1, 2, 3, 4), (0, 2, 3, 4)]:
        assert abs(P[i, j] * P[k, l] - P[i, k] * P[j, l] + P[i, l] * P[j, k]) < 1e-12


@pytest.mark.parametrize("mixer", ["grassmann", "attention"])
def test_lm_is_causal(mixer):
    """Changing bytes from position 20 on leaves every logit before 20 unchanged."""
    torch.manual_seed(0)
    m = ByteLM(mixer, d=32, n_layers=2, rank=8).eval()
    x = torch.randint(0, 256, (2, 40))
    y = x.clone()
    y[:, 20:] = torch.randint(0, 256, (2, 20))
    torch.testing.assert_close(m(x)[0][:, :20], m(y)[0][:, :20])
    assert not torch.allclose(m(x)[0][:, 20:], m(y)[0][:, 20:])


def test_grassmann_gradient_never_reaches_the_future():
    """d logit_t / d embedding_s is exactly zero for every s > t (no leak through any path)."""
    torch.manual_seed(0)
    m = ByteLM("grassmann", d=16, n_layers=3, rank=6, offsets=(1, 2, 3)).eval()
    T = 12
    emb = (m.embed(torch.randint(0, 256, (1, T))) + m.pos(torch.arange(T))).detach().requires_grad_(True)
    h = emb
    for layer in m.layers:
        h, _ = layer(h, None)
    w = torch.randn(16)  # a plain sum of a LayerNorm output is constant, so project on a random direction
    for t in range(T):
        (g,) = torch.autograd.grad(h[0, t] @ w, emb, retain_graph=True)
        assert (g[0, t + 1 :] == 0).all()
        assert g[0, : t + 1].abs().max() > 0  # and it does read its own past


def test_paper_future_pairing_leaks():
    """The paper's (z_t, z_{t+D}) pairing lets position t see t+D: the output before the change moves."""
    torch.manual_seed(0)
    mix = GrassmannMixer(16, rank=6, offsets=(1, 2, 4), future=True)
    x = torch.randn(1, 10, 16)
    y = x.clone()
    y[:, 5] = torch.randn(16)
    assert not torch.allclose(mix(x)[:, :5], mix(y)[:, :5])  # positions 1, 3, 4 read position 5


def test_receptive_field_is_offsets_times_layers():
    torch.manual_seed(0)
    m = ByteLM("grassmann", d=16, n_layers=2, rank=6, offsets=(1, 3)).eval()
    x = torch.randint(0, 256, (1, 30))
    y = x.clone()
    y[:, 0] = (x[:, 0] + 1) % 256
    d = (m(x)[0] - m(y)[0]).abs().amax(-1)[0]
    assert d[6] > 0 and d[7:].max() == 0  # 2 layers x max offset 3 = 6 positions back, no further


@pytest.mark.parametrize("mixer", ["grassmann", "attention"])
def test_cached_decode_matches_full_forward(mixer):
    torch.manual_seed(0)
    m = ByteLM(mixer, d=32, n_layers=2, rank=8, offsets=(1, 2, 4)).eval()
    x = torch.randint(0, 256, (2, 25))
    full, _ = m(x)
    a, st = m(x[:, :7])  # prefill
    outs = [a]
    b, st = m(x[:, 7:12], st)  # a multi-token chunk on top of the state
    outs.append(b)
    for t in range(12, 25):  # then one byte at a time
        c, st = m(x[:, t : t + 1], st)
        outs.append(c)
    torch.testing.assert_close(torch.cat(outs, 1), full, atol=1e-5, rtol=1e-5)


def test_grassmann_state_has_fixed_size():
    m = ByteLM("grassmann", d=32, n_layers=2, rank=8, offsets=(1, 4)).eval()
    _, st = m(torch.randint(0, 256, (1, 50)))
    assert [s[0].shape for s in st[1]] == [torch.Size([1, 4, 8])] * 2


def test_grassmann_learns_a_copy_lag():
    """Next byte = byte 3 back: one Grassmann layer with offset 3 can solve it; loss drops well below uniform."""
    torch.manual_seed(0)
    m = ByteLM("grassmann", d=64, n_layers=2, rank=16, offsets=(1, 2, 3), vocab=16, max_len=64)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(300):
        seed = torch.randint(0, 16, (32, 3))
        x = seed.repeat(1, 11)[:, :33]
        loss = m.loss(x)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5  # uniform = ln 16 = 2.77; the first 3 bytes of each row are unpredictable (~0.25)


@pytest.mark.parametrize("future, per_offset", [(False, False), (True, False), (False, True), (True, True)])
def test_fused_path_equals_explicit_plucker(future, per_offset):
    torch.manual_seed(0)
    kw = dict(rank=7, offsets=(1, 2, 5), future=future, per_offset=per_offset)
    ref = GrassmannMixer(24, reference=True, **kw).double()
    fast = GrassmannMixer(24, **kw).double()
    fast.load_state_dict(ref.state_dict())
    x = torch.randn(2, 13, 24, dtype=torch.float64)
    torch.testing.assert_close(fast(x), ref(x))
    _, st = fast(x[:, :6], return_state=True)  # with a carried state too
    _, st_ref = ref(x[:, :6], return_state=True)
    torch.testing.assert_close(fast(x[:, 6:], st), ref(x[:, 6:], st_ref))


@pytest.mark.parametrize("mixer", ["grassmann", "attention"])
def test_prenorm_layers_are_causal_and_decode_exactly(mixer):
    torch.manual_seed(0)
    m = ByteLM(mixer, d=32, n_layers=2, rank=8, offsets=(1, 3), prenorm=True, per_offset=True).eval()
    x = torch.randint(0, 256, (1, 20))
    y = x.clone()
    y[:, 10:] = (x[:, 10:] + 1) % 256
    torch.testing.assert_close(m(x)[0][:, :10], m(y)[0][:, :10])
    a, st = m(x[:, :9])
    b, _ = m(x[:, 9:], st)
    torch.testing.assert_close(torch.cat([a, b], 1), m(x)[0], atol=1e-5, rtol=1e-5)


def test_cached_bilinear_form_follows_weight_updates():
    torch.manual_seed(0)
    mix = GrassmannMixer(16, rank=5, offsets=(1, 2), per_offset=True).eval()
    x = torch.randn(1, 6, 16)
    with torch.no_grad():
        a = mix(x)
        torch.testing.assert_close(mix(x), a)  # served from the cache
        mix.plu.weight.mul_(2)
        mix.plu_extra.mul_(2)
        b = mix(x)
    assert not torch.allclose(a, b)
    ref = GrassmannMixer(16, rank=5, offsets=(1, 2), per_offset=True, reference=True).eval()
    ref.load_state_dict(mix.state_dict())
    torch.testing.assert_close(b, ref(x).detach())


def test_repeated_tokens_are_well_conditioned():
    """Identical inputs at t - D and t give parallel z: the pair adds nothing, and stepwise decode equals the
    parallel forward (the paper's absolute eps turns rounding noise into a random unit Plücker vector there)."""
    torch.manual_seed(0)
    mix = GrassmannMixer(16, rank=5, offsets=(1, 2), per_offset=True).eval()
    ref = GrassmannMixer(16, rank=5, offsets=(1, 2), per_offset=True, reference=True).eval()
    ref.load_state_dict(mix.state_dict())
    v = torch.randn(16)
    x = torch.stack([v, v, torch.randn(16), v, v, v])[None]
    with torch.no_grad():
        full = mix(x)
        st, outs = None, []
        for t in range(6):
            o, st = mix(x[:, t : t + 1], st, return_state=True)
            outs.append(o)
        torch.testing.assert_close(torch.cat(outs, 1), full, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(ref(x), full, atol=1e-4, rtol=1e-4)
