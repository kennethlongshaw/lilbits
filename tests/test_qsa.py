import torch

from lilbits.models.qsa import QSACore, QSAHybridLoopLM, QwenStackLM


def _core():
    return QSACore(d=32, n_heads=4, n_groups=2, idx_heads=2, d_idx=8, block=4, n_blocks=3, mlp=False)


def test_sparse_mask_budget_and_causality():
    torch.manual_seed(0)
    c = _core()
    T = 50
    x = torch.randn(2, T, 32)
    pos = torch.arange(T)
    _, _, att = c.attn(x, c.cache_entries(x, pos), pos, sparse=True)
    # at most n_blocks x r selected bytes + the own micro-block (<= r)
    assert att.item() <= 3 * 4 + 4
    _, _, att_dense = c.attn(x, c.cache_entries(x, pos), pos, sparse=False)
    assert att_dense.item() == (T + 1) / 2


def test_step_decode_matches_parallel_attention():
    """Gathered decode (pooled block-key cache, written byte by byte) == the parallel masked form."""
    torch.manual_seed(0)
    c = _core().eval()
    T0, T = 7, 40
    h = torch.randn(1, T, 32)
    for sparse in (True, False):
        with torch.no_grad():
            pos = torch.arange(T)
            ref, _, _ = c.attn(h, c.cache_entries(h, pos), pos, sparse)
            cache = c.new_cache(T)
            c.prefill_cache(cache, h[:, :T0])
            for t in range(T0, T):
                c.write(cache, h[:, t : t + 1], t)
                y, m = c.step_attn(h[:, t : t + 1], cache, t, sparse)
                assert torch.allclose(y, ref[:, t : t + 1], atol=1e-5), (sparse, t)
                if sparse:
                    assert m <= 3 * 4 + 4


def test_kl_reaches_only_the_indexer():
    torch.manual_seed(0)
    m = QwenStackLM(d=32, gdn_heads=2, gdn_per_attn=1, kind="qsa", d_idx=8, qsa_blocks=2, conv_size=1)
    x = torch.randint(0, 256, (2, 41))
    _, kl, _ = m(x[:, :-1], kl=True)
    kl.backward()
    a = m.layers[1]
    assert a.q_idx.weight.grad is not None and a.k_idx.weight.grad is not None
    assert a.q.weight.grad is None and m.embed.weight.grad is None
    loss, info = m.loss(x)
    loss.backward()
    assert info["index_kl"] >= 0


def test_stack_decode_matches_parallel():
    torch.manual_seed(0)
    for kind in ("qsa", "msa", "dense"):
        m = QwenStackLM(d=32, gdn_heads=2, gdn_per_attn=1, n_groups=2, kind=kind, d_idx=8, msa_block=4,
                        msa_topk=2, qsa_blocks=2, conv_size=1).eval()  # fmt: skip
        prompt = torch.randint(0, 256, (1, 11))
        gen, _ = m.generate(prompt, 20)
        full = torch.cat([prompt, gen], 1)
        logits, _, _ = m(full[:, :-1])
        assert torch.equal(logits[:, prompt.shape[1] - 1 :].argmax(-1), gen), kind


def test_hybrid_decode_matches_parallel():
    torch.manual_seed(0)
    for sparse in (True, False):
        m = QSAHybridLoopLM(d=32, gdn_heads=2, loops=3, attn_heads=4, groups=2, d_idx=8, n_blocks=2)
        m.sparse = sparse
        torch.nn.init.normal_(m.inject.weight, std=0.05)
        m.eval()
        prompt = torch.randint(0, 256, (1, 13))
        for loops in (1, 3):
            gen, _ = m.generate(prompt, 16, loops=loops)
            full = torch.cat([prompt, gen], 1)
            logits, _, _ = m(full[:, :-1], loops=loops)
            assert torch.equal(logits[:, prompt.shape[1] - 1 :].argmax(-1), gen), (sparse, loops)
