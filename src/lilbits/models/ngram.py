"""Exact-key word n-gram memory for the space H-Net (after DeepSeek's Engram-style n-gram embeddings), kept decodable.

A "word" is the core of a space-rule patch: its letters, digits and UTF-8 continuation bytes (lilbits.models.
space_hnet.boundaries decides the patches). Every word gets a 64-bit integer hash computed the same way on the GPU
(during training / inference) and in Python (building and editing the table), so a key is an exact byte string, not
a hash bucket shared by unrelated n-grams:

    unigram key   (w_{-1})          bigram key   (w_{-2}, w_{-1})

The table stores, per entry: the key's bytes (so every entry decodes back to text), a learned embedding (the model's
input), and the most frequent next word seen after it in the corpus with its count (a draft for speculative
decoding). Entries can be added, changed or removed by key (NgramTable.set / remove), since nothing depends on a
hash bucket layout: lookups go through sorted key hashes and searchsorted.

The model side (NgramMemory) looks up the two keys that end at each patch boundary (the words just completed) and adds
a gated projection of their embeddings to the main network's input for the next patch. Unknown keys (id 0) add zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn

_MASK = (1 << 64) - 1
# per-position odd multipliers (fixed: the hashes must agree between torch and Python)
_g = torch.Generator().manual_seed(0x5EED)
_MULT = [int(v) | 1 for v in torch.randint(1, 1 << 62, (64,), generator=_g, dtype=torch.long).tolist()]
_PAIR = 0x9E3779B97F4A7C15  # golden-ratio multiplier for combining two word hashes


def _to_signed(v: int) -> int:
    v &= _MASK
    return v - (1 << 64) if v >= 1 << 63 else v


def word_hash(word: bytes) -> int:
    """The hash of a word core (Python side, same as patch_word_hashes): sum of (byte + 1) * MULT[position], mod 2^64."""
    return _to_signed(sum((b + 1) * _MULT[min(i, 63)] for i, b in enumerate(word)))


def pair_hash(h1: int, h2: int) -> int:
    """The bigram key of (w_{-2}, w_{-1}) from their word hashes."""
    return _to_signed((h1 & _MASK) * _PAIR + (h2 & _MASK) + 1)


def is_core(x: torch.Tensor) -> torch.Tensor:
    """Word-core bytes: ASCII letters / digits and UTF-8 continuation bytes (the space rule's non-space-like bytes)."""
    x = x.long()
    return (((x >= 48) & (x <= 57)) | ((x >= 65) & (x <= 90)) | ((x >= 97) & (x <= 122))
            | ((x >= 0x80) & (x < 0xC0)))  # fmt: skip


def patch_word_hashes(x: torch.Tensor, pid: torch.Tensor, n: int) -> torch.Tensor:
    """(B, T) bytes and their patch ids -> (B, n) int64 word hash of every patch's core (0 = no core). Integer
    arithmetic wraps mod 2^64, so the sum does not depend on the order of the scatter."""
    B, T = x.shape
    core = is_core(x)
    cf = core.long()
    cum = cf.cumsum(1)
    p = pid.clamp_max(n)
    start = torch.zeros(B, n + 1, dtype=torch.long, device=x.device).scatter_reduce(
        1, p, cum - cf, reduce="amin", include_self=False)
    pos = (cum - cf - start.gather(1, p)).clamp(0, 63)
    mult = torch.tensor(_MULT, dtype=torch.long, device=x.device)
    val = (x.long() + 1) * mult[pos] * cf
    return torch.zeros(B, n + 1, dtype=torch.long, device=x.device).scatter_add(1, p, val)[:, :n]


def pair_hashes(h1: torch.Tensor, h2: torch.Tensor) -> torch.Tensor:
    return h1 * _to_signed(_PAIR) + h2 + 1  # int64 wraps like the Python version


@dataclass
class NgramTable:
    """Keys (bytes) and next-word drafts for one order; ids start at 1 (0 = unknown)."""

    order: int  # 1 or 2
    keys: list[tuple[bytes, ...]] = field(default_factory=list)
    next_word: list[bytes] = field(default_factory=list)  # most frequent next word after the key ("" = none)
    next_count: list[int] = field(default_factory=list)

    def hashes(self) -> list[int]:
        return [word_hash(k[0]) if self.order == 1 else pair_hash(word_hash(k[0]), word_hash(k[1]))
                for k in self.keys]  # fmt: skip

    def index(self) -> dict[tuple[bytes, ...], int]:
        return {k: i + 1 for i, k in enumerate(self.keys)}

    def set(self, key: tuple[bytes, ...], next_word: bytes = b"", count: int = 0) -> int:
        """Add an entry (or change its draft): returns its id. New ids need a new embedding row (NgramMemory.sync)."""
        idx = self.index()
        if key in idx:
            i = idx[key]
            self.next_word[i - 1], self.next_count[i - 1] = next_word, count
            return i
        self.keys.append(key)
        self.next_word.append(next_word)
        self.next_count.append(count)
        return len(self.keys)

    def remove(self, key: tuple[bytes, ...]) -> None:
        """Remove an entry: its id stops matching (the key decodes to nothing); ids of other entries are kept."""
        i = self.index().get(key)
        if i is not None:
            self.keys[i - 1] = (b"\x00<removed>",) * self.order
            self.next_word[i - 1], self.next_count[i - 1] = b"", 0


@torch.no_grad()
def build_tables(data: torch.Tensor, boundaries, k1: int, k2: int, chunk: int = 1 << 20,
                 max_bytes: int = 64 << 20) -> tuple[NgramTable, NgramTable]:  # fmt: skip
    """The k1 most frequent words and k2 most frequent word pairs in (the first max_bytes of) a byte corpus, with
    each key's most frequent next word. `boundaries`: (1, T) bytes -> (1, T) bool, the model's patch rule."""
    uni_h, bi_h, tri_h, starts_l, ends_l = [], [], [], [], []
    stop = min(len(data), max_bytes)
    for s in range(0, stop, chunk):
        x = data[s : min(stop, s + chunk)][None].long()
        b = boundaries(x)
        pid = b.long().cumsum(1) - 1
        n = int(pid.max()) + 1
        h = patch_word_hashes(x, pid, n)[0]
        st = torch.nonzero(b[0]).flatten()
        en = torch.cat([st[1:], st.new_tensor([x.shape[1]])])
        keep = h != 0  # patches with no word core (pure punctuation / space) are skipped
        h, st, en = h[keep], st[keep] + s, en[keep] + s
        uni_h.append(h)
        starts_l.append(st)
        ends_l.append(en)
        bi_h.append(torch.stack([h[:-1], h[1:]], 1))
        tri_h.append(torch.stack([h[:-2], h[1:-1], h[2:]], 1))
    all_st, all_en = torch.cat(starts_l), torch.cat(ends_l)
    cpu = data[:stop].cpu().numpy().tobytes()

    def words_of(hashes: list[int]) -> dict[int, bytes]:
        """One occurrence's core bytes for each hash."""
        want = torch.tensor(sorted(set(hashes)), dtype=torch.long, device=uni.device)
        m = torch.isin(uni, want)
        hs, ix = uni[m], torch.nonzero(m).flatten()
        o = hs.argsort(stable=True)
        hs, ix = hs[o], ix[o]
        first = torch.ones_like(hs, dtype=torch.bool)
        first[1:] = hs[1:] != hs[:-1]
        out = {}
        for h_, i_ in zip(hs[first].tolist(), ix[first].tolist()):
            raw = cpu[int(all_st[i_]) : int(all_en[i_])]
            out[h_] = bytes(c for c in raw if (48 <= c <= 57) or (65 <= c <= 90) or (97 <= c <= 122) or (0x80 <= c < 0xC0))
        return out

    uni = torch.cat(uni_h)
    bi = torch.cat(bi_h)
    tri = torch.cat(tri_h)
    vals, cnt = uni.unique(return_counts=True)
    top1 = vals[cnt.argsort(descending=True)[:k1]].tolist()
    bh = pair_hashes(bi[:, 0], bi[:, 1])
    bvals, bcnt = bh.unique(return_counts=True)
    top2 = bvals[bcnt.argsort(descending=True)[:k2]].tolist()  # most frequent first
    # pairs -> their two word hashes (one representative row per pair hash)
    order = bh.argsort()
    bh_s, bi_s = bh[order], bi[order]
    first = torch.ones_like(bh_s, dtype=torch.bool)
    first[1:] = bh_s[1:] != bh_s[:-1]
    pair_words = dict(zip(bh_s[first].tolist(), map(tuple, bi_s[first].tolist())))
    # next-word drafts: most frequent word after each unigram / bigram key
    def best_next(keys: torch.Tensor, nxt: torch.Tensor) -> dict[int, tuple[int, int]]:
        kn = torch.stack([keys, nxt], 1)
        u, c = kn.unique(dim=0, return_counts=True)
        o = torch.argsort(c, descending=True)
        u, c = u[o], c[o]
        out: dict[int, tuple[int, int]] = {}
        for (k, w), cc in zip(u.tolist(), c.tolist()):
            if k not in out:
                out[k] = (w, cc)
        return out

    nxt1 = best_next(bi[:, 0], bi[:, 1])
    nxt2 = best_next(pair_hashes(tri[:, 0], tri[:, 1]), tri[:, 2])
    need = list(top1) + [w for h in top2 for w in pair_words[h]]
    need += [nxt1[h][0] for h in top1 if h in nxt1] + [nxt2[h][0] for h in top2 if h in nxt2]
    sample = words_of(need)
    t1 = NgramTable(1)
    for h in top1:
        w = sample.get(h)
        if w is None:
            continue
        nw, nc = nxt1.get(h, (0, 0))
        t1.keys.append((w,)), t1.next_word.append(sample.get(nw, b"")), t1.next_count.append(nc)
    t2 = NgramTable(2)
    for h in top2:
        h1, h2 = pair_words[h]
        w1, w2 = sample.get(h1), sample.get(h2)
        if w1 is None or w2 is None:
            continue
        nw, nc = nxt2.get(h, (0, 0))
        t2.keys.append((w1, w2)), t2.next_word.append(sample.get(nw, b"")), t2.next_count.append(nc)
    return t1, t2


class NgramMemory(nn.Module):
    """Learned embeddings for the unigram and bigram tables, read at each patch boundary for the two words just
    completed, gated and projected to the main network's width."""

    def __init__(self, t1: NgramTable, t2: NgramTable, d_main: int, d_emb: int = 64, text: bool = False,
                 delta: bool = False):
        super().__init__()
        self.t1, self.t2 = t1, t2
        # text=True: no learned values. Each entry's value is the model's own encoding of its stored next-word text
        # (buffers v1 / v2, filled by refresh(encode) from the current weights), so every value decodes to text and
        # an edit is NgramTable.set + refresh
        self.text = text
        if text:
            self.register_buffer("v1", torch.zeros(len(t1.keys) + 1, d_main))
            self.register_buffer("v2", torch.zeros(len(t2.keys) + 1, d_main))
            d_emb = d_main
        else:
            self.e1 = nn.Embedding(len(t1.keys) + 1, d_emb)
            self.e2 = nn.Embedding(len(t2.keys) + 1, d_emb)
            for e in (self.e1, self.e2):
                nn.init.normal_(e.weight, std=0.02)
                with torch.no_grad():
                    e.weight[0].zero_()
        # delta=True (text mode): "prefill and adjust": value = encoded text + a learned correction (zero-init,
        # penalized in SpaceHNet.loss by ngram_delta); an edit re-encodes the text and zeroes that row's correction
        self.d1 = nn.Parameter(torch.zeros(len(t1.keys) + 1, d_main)) if text and delta else None
        self.d2 = nn.Parameter(torch.zeros(len(t2.keys) + 1, d_main)) if text and delta else None
        self.aux = None
        self.drop = 0.0  # set by SpaceHNet from ngram_delta_drop
        self.override = None  # text mode: (bigram rows, values) used instead of v2 for those rows (example 34)
        self.n = nn.RMSNorm(d_main)
        self.proj = nn.Linear(2 * d_emb, d_main, bias=False)
        nn.init.zeros_(self.proj.weight)  # starts as a no-op
        self.gate = nn.Linear(d_main, 1)
        self._load_keys()

    def _load_keys(self):
        for name, t in (("k1", self.t1), ("k2", self.t2)):
            h = torch.tensor(t.hashes(), dtype=torch.long)
            o = h.argsort()
            self.register_buffer(f"{name}_sorted", h[o], persistent=False)
            self.register_buffer(f"{name}_ids", o + 1, persistent=False)

    def sync(self) -> None:
        """After NgramTable.set added entries: grow the embeddings (new rows zero) and rebuild the key index."""
        dev = self.proj.weight.device
        if self.text:  # grow the value buffers and corrections (new rows zero; fill values with refresh)
            for vn, dn, t in (("v1", "d1", self.t1), ("v2", "d2", self.t2)):
                n, v = len(t.keys) + 1, getattr(self, vn)
                if len(v) < n:
                    setattr(self, vn, torch.cat([v, v.new_zeros(n - len(v), v.shape[1])]))
                d = getattr(self, dn)
                if d is not None and len(d) < n:
                    setattr(self, dn, nn.Parameter(torch.cat([d.data, d.new_zeros(n - len(d), d.shape[1])])))
        else:
            for e, t in ((self.e1, self.t1), (self.e2, self.t2)):
                n = len(t.keys) + 1
                if e.num_embeddings < n:
                    w = e.weight.data
                    e.weight = nn.Parameter(torch.cat([w, w.new_zeros(n - len(w), w.shape[1])]))
                    e.num_embeddings = n
        self._load_keys()
        for name in ("k1_sorted", "k1_ids", "k2_sorted", "k2_ids"):
            setattr(self, name, getattr(self, name).to(dev))

    @staticmethod
    def _lookup(keys: torch.Tensor, sorted_h: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        if sorted_h.numel() == 0:
            return torch.zeros_like(keys)
        i = torch.searchsorted(sorted_h, keys).clamp_max(len(sorted_h) - 1)
        return torch.where(sorted_h[i] == keys, ids[i], torch.zeros_like(keys))

    def ids(self, wh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(B, n) patch word hashes -> unigram and bigram ids of the words completed before each patch: patch p
        reads w_{p-1} and (w_{p-2}, w_{p-1})."""
        prev1 = torch.nn.functional.pad(wh, (1, 0))[:, :-1]
        prev2 = torch.nn.functional.pad(wh, (2, 0))[:, :-2]
        u = self._lookup(prev1, self.k1_sorted, self.k1_ids) * (prev1 != 0)
        b = self._lookup(pair_hashes(prev2, prev1), self.k2_sorted, self.k2_ids) * ((prev1 != 0) & (prev2 != 0))
        return u, b

    @torch.no_grad()
    def refresh(self, encode, chunk: int = 4096) -> None:
        """text mode: v1 / v2 rows = encode(list of bytes) -> (N, d_main) of each entry's next word (row 0 and entries
        without a next word stay zero)."""
        for v, t in ((self.v1, self.t1), (self.v2, self.t2)):
            rows = [i + 1 for i, w in enumerate(t.next_word) if w]
            if len(v) < len(t.keys) + 1:  # entries added since: grow
                v.data = torch.cat([v, v.new_zeros(len(t.keys) + 1 - len(v), v.shape[1])])
            for j in range(0, len(rows), chunk):
                r = rows[j : j + chunk]
                v[torch.tensor(r, device=v.device)] = encode([t.next_word[i - 1] for i in r]).float()

    def forward(self, u_in: torch.Tensor, wh: torch.Tensor) -> torch.Tensor:
        """Main-network input u_in (B, n, d_main) + gate * proj([e1(w_{-1}); e2(w_{-2}, w_{-1})])."""
        i1, i2 = self.ids(wh)
        if self.text:
            v2 = self.v2
            if self.override is not None:  # (rows, values with grad): train the encoder through these entries
                v2 = v2.index_put((self.override[0],), self.override[1].float())
            a, b = self.v1[i1], v2[i2]
            if self.d1 is not None:
                c1, c2 = self.d1[i1], self.d2[i2]
                # relative size of the corrections actually read (entries hit this batch)
                self.aux = ((c1**2).sum(-1).mean() / (a**2).sum(-1).mean().clamp_min(1e-6)
                            + (c2**2).sum(-1).mean() / (b**2).sum(-1).mean().clamp_min(1e-6))
                if self.training and self.drop > 0:  # correction dropout: the text value alone must also work
                    c1 = c1 * (torch.rand(c1.shape[:-1], device=c1.device) >= self.drop)[..., None]
                    c2 = c2 * (torch.rand(c2.shape[:-1], device=c2.device) >= self.drop)[..., None]
                a, b = a + c1, b + c2
            e = torch.cat([a, b], -1).to(u_in.dtype)
        else:
            e = torch.cat([self.e1(i1), self.e2(i2)], -1).to(u_in.dtype)
        g = torch.sigmoid(self.gate(self.n(u_in)))
        return u_in + g * self.proj(e)

    def draft(self, words: list[bytes]) -> bytes:
        """The table's next-word guess after the given words (bigram first, then unigram), b"" if none."""
        if len(words) >= 2:
            i = self.t2.index().get((words[-2], words[-1]))
            if i and self.t2.next_word[i - 1]:
                return self.t2.next_word[i - 1]
        if words:
            i = self.t1.index().get((words[-1],))
            if i and self.t1.next_word[i - 1]:
                return self.t1.next_word[i - 1]
        return b""
