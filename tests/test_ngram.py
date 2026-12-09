import torch

from lilbits.models.ngram import NgramMemory, build_tables, pair_hash, pair_hashes, patch_word_hashes, word_hash
from lilbits.models.space_hnet import boundaries

TXT = b"the cat sat on the mat. the cat ate the rat. a dog sat on the log. the cat sat on the hat. " * 20


def _setup():
    x = torch.tensor([list(TXT)])
    bfn = lambda z: boundaries(z, "start", 16)
    pid = bfn(x).long().cumsum(1) - 1
    return x, bfn, pid, int(pid.max()) + 1


def test_hashes_agree_between_torch_and_python():
    x, _, pid, n = _setup()
    h = patch_word_hashes(x, pid, n)[0].tolist()
    assert h[0] == word_hash(b"the") and h[1] == word_hash(b"cat")
    assert pair_hashes(torch.tensor([h[0]]), torch.tensor([h[1]])).item() == pair_hash(h[0], h[1])


def test_tables_decode_and_draft():
    x, bfn, pid, n = _setup()
    t1, t2 = build_tables(torch.tensor(list(TXT), dtype=torch.uint8), bfn, 20, 20, chunk=500)
    assert t1.keys[0] == (b"the",)
    assert t1.next_word[t1.index()[(b"the",)] - 1] == b"cat"
    m = NgramMemory(t1, t2, 32, 8)
    assert m.draft([b"the", b"cat"]) == b"sat"
    i1, i2 = m.ids(patch_word_hashes(x, pid, n))
    assert i1[0, 0] == 0 and i1[0, 1] == t1.index()[(b"the",)] and i2[0, 2] == t2.index()[(b"the", b"cat")]


def test_edit_adds_a_matching_entry():
    _, bfn, _, _ = _setup()
    t1, t2 = build_tables(torch.tensor(list(TXT), dtype=torch.uint8), bfn, 20, 20, chunk=500)
    m = NgramMemory(t1, t2, 32, 8)
    k = t2.set((b"zebra", b"crossing"), b"light", 1)
    m.sync()
    key = torch.tensor([pair_hash(word_hash(b"zebra"), word_hash(b"crossing"))])
    assert m._lookup(key, m.k2_sorted, m.k2_ids).item() == k
    assert m.e2.num_embeddings == len(t2.keys) + 1
    assert m.draft([b"zebra", b"crossing"]) == b"light"
    t2.remove((b"zebra", b"crossing"))
    m.sync()
    assert m._lookup(key, m.k2_sorted, m.k2_ids).item() == 0
