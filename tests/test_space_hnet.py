import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from lilbits.inference import bundle, fused, fused_hnet
from lilbits.models.lean_lm import LeanLM
from lilbits.models.space_hnet import SpaceHNet, SpaceHNetConfig, SpaceHNetStream, boundaries

TEXT = b"It was the best of times, it was the worst of times; it was the age of wisdom...  \n\nHAMLET:\nTo be, or not."
BIN = Path(__file__).resolve().parents[1] / "rust" / "lilbits_fused" / "target" / "release" / "lilbits"


def make(align="end", seed=0):
    torch.manual_seed(seed)
    m = SpaceHNet(SpaceHNetConfig(d_outer=64, d_main=96, heads_outer=2, heads_main=3, n_enc=1, n_main=2, n_dec=2,
                                  align=align, max_patch=8))  # fmt: skip
    with torch.no_grad():  # non-trivial norm gains / conv scales, so every fold in the export is exercised
        for n, p in m.named_parameters():
            if "norm" in n or "conv" in n or n.startswith(("n_up", "n_down")):
                p.mul_(1 + 0.3 * torch.randn_like(p))
    return m.eval()


def toks(n=None):
    x = torch.tensor(list(TEXT))[None]
    return x if n is None else x[:, :n]


def test_boundaries_rule():
    x = torch.tensor([list(b"ab cd,  ef")])
    end = boundaries(x, "end", None)[0].tolist()
    start = boundaries(x, "start", None)[0].tolist()
    #                  a  b  _  c  d  ,  _  _  e  f
    assert end == [1, 0, 1, 0, 0, 1, 0, 0, 0, 0]
    assert start == [1, 0, 0, 1, 0, 0, 1, 0, 0, 0]
    capped = boundaries(torch.tensor([list(b"abcdefghij")]), "end", 4)[0].tolist()
    assert capped == [1, 0, 0, 0, 1, 0, 0, 0, 1, 0]


@pytest.mark.parametrize("align", ["end", "start"])
def test_stream_matches_parallel(align):
    m = make(align)
    x = toks()
    with torch.no_grad():
        ref, _ = m(x)
    s = SpaceHNetStream(m)
    out = torch.stack([s.feed(int(b)) for b in x[0]])
    assert (out - ref[0]).abs().max() < 1e-4
    assert s.main_steps == int(m.boundaries(x).sum())


@pytest.mark.parametrize("align", ["end", "start"])
def test_fused_f32_matches_torch(align):
    m = make(align)
    x = toks()
    with torch.no_grad():
        ref, _ = m(x)
    lm = fused_hnet.FusedHNet(fused_hnet.export(m, "f32"), block=16)
    assert np.abs(lm.logits_all(x[0].numpy()) - ref[0].numpy()).max() < 1e-4
    lm.reset()  # state carries over a split prefill
    lm.prefill(x[0, :37].numpy())
    assert np.abs(lm.logits_all(x[0, 37:].numpy()) - ref[0, 37:].numpy()).max() < 1e-4


def test_fused_greedy_matches_stream():
    m = make()
    lm = fused_hnet.FusedHNet(fused_hnet.export(m, "f32"))
    lm.prefill(toks(40)[0].numpy())
    got = lm.generate(30)
    s = SpaceHNetStream(m)
    for b in toks(40)[0]:
        lg = s.feed(int(b))
    ref = []
    for _ in range(30):
        ref.append(int(lg.argmax()))
        lg = s.feed(ref[-1])
    assert got == ref


def test_w8a8_close():
    m = make()
    x = toks()[0].numpy()
    a = fused_hnet.FusedHNet(fused_hnet.export(m, "f32")).logits_all(x)
    b = fused_hnet.FusedHNet(fused_hnet.export(m, "w8a8")).logits_all(x)
    pa, pb = (np.exp(v - v.max(1, keepdims=True)) for v in (a, b))
    pa, pb = pa / pa.sum(1, keepdims=True), pb / pb.sum(1, keepdims=True)
    assert (pa * (np.log(pa) - np.log(pb))).sum(1).mean() < 0.02  # mean KL in nats


def test_bundle_roundtrip(tmp_path):
    arr = fused_hnet.export(make(), "w8a8")
    bundle.write(tmp_path / "m.lbm", arr)
    back = bundle.read(tmp_path / "m.lbm")
    assert set(back) == set(arr)
    assert all(back[k].tobytes() == np.ascontiguousarray(arr[k]).tobytes() for k in arr)


@pytest.mark.skipif(shutil.which("cargo") is None and not BIN.exists(), reason="needs cargo or a built CLI")
@pytest.mark.parametrize("kind", ["hnet", "plain"])
def test_cli_greedy_matches_python(tmp_path, kind):
    if not BIN.exists():
        subprocess.run(["cargo", "build", "--release", "--manifest-path", str(BIN.parents[2] / "Cargo.toml")],
                       check=True, capture_output=True)  # fmt: skip
    if kind == "hnet":
        arr, cls = fused_hnet.export(make(), "w8a8"), fused_hnet.FusedHNet
    else:
        torch.manual_seed(0)
        lean = LeanLM(64, 4, 2, lambda i, o: nn.Linear(i, o, bias=False), n_draft=0).eval()
        arr, cls = fused.export(lean, "w8a8"), fused.FusedLM
    bundle.write(tmp_path / "m.lbm", arr)
    prompt = "It was a dark and stormy night; "
    lm = cls(arr)
    lm.prefill(list(prompt.encode()))
    ref = bytes(lm.generate(50))
    out = subprocess.run(
        [str(BIN), str(tmp_path / "m.lbm"), "--prompt", prompt, "-n", "50", "--temperature", "0"],
        capture_output=True,
        check=True,
    ).stdout
    assert out == prompt.encode() + ref + b"\n"


def _greedy_full(m, prompt: torch.Tensor, n: int) -> list[int]:
    """Greedy by re-running the full sequence (conv_size > 1 torch models carry no conv state between calls)."""
    x = prompt.clone()
    out = []
    with torch.no_grad():
        for _ in range(n):
            lg = m(x)[0][0, -1]
            out.append(int(lg.argmax()))
            x = torch.cat([x, torch.tensor([[out[-1]]])], 1)
    return out


@pytest.mark.parametrize("kind", ["hnet", "plain"])
def test_conv4_engine_matches_torch(kind, tmp_path):
    torch.manual_seed(0)
    if kind == "hnet":
        m = SpaceHNet(SpaceHNetConfig(d_outer=64, d_main=96, heads_outer=2, heads_main=3, n_enc=1, n_main=2,
                                      n_dec=2, align="start", max_patch=8, conv_size=4)).eval()  # fmt: skip
        exp, cls = fused_hnet.export, fused_hnet.FusedHNet
    else:
        m = LeanLM(64, 4, 3, lambda i, o: nn.Linear(i, o, bias=False), n_draft=0, conv_size=4).eval()
        exp, cls = fused.export, fused.FusedLM
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "conv" in n:
                p.copy_(torch.randn_like(p) * 0.5)
    x = toks()
    with torch.no_grad():
        ref = m(x)[0][0].numpy()
    arr = exp(m, "f32")
    lm = cls(arr, block=16)
    assert np.abs(lm.logits_all(x[0].numpy()) - ref).max() < 1e-4
    lm.reset()  # the conv history carries over a split prefill (and blocks of 16)
    lm.prefill(x[0, :37].numpy())
    assert np.abs(lm.logits_all(x[0, 37:].numpy()) - ref[37:]).max() < 1e-4
    lm.reset()
    lm.prefill(x[0, :40].numpy())
    assert lm.generate(12) == _greedy_full(m, x[:, :40], 12)
    if BIN.exists():
        bundle.write(tmp_path / "m.lbm", exp(m, "w8a8"))
        lw = cls(exp(m, "w8a8"))
        prompt = "It was a dark and stormy night; "
        lw.prefill(list(prompt.encode()))
        ref_b = bytes(lw.generate(30))
        out = subprocess.run([str(BIN), str(tmp_path / "m.lbm"), "--prompt", prompt, "-n", "30", "--temperature", "0"],
                             capture_output=True, check=True).stdout  # fmt: skip
        assert out == prompt.encode() + ref_b + b"\n"
        lw.reset()  # --reads 2: prompt SEP prompt, then decode; only the prompt is echoed
        lw.prefill([*prompt.encode(), 0x1E, *prompt.encode()])
        ref_2 = bytes(lw.generate(30))
        cmd = [str(BIN), str(tmp_path / "m.lbm"), "--prompt", prompt, "-n", "30", "--temperature", "0", "--reads", "2"]
        out = subprocess.run(cmd, capture_output=True, check=True).stdout
        assert out == prompt.encode() + ref_2 + b"\n"


@pytest.mark.parametrize("align, outer", [("end", "gdn"), ("start", "gdn"), ("start", "grassmann")])
def test_grassmann_main_stream_matches_parallel_and_is_causal(align, outer):
    torch.manual_seed(0)
    cfg = SpaceHNetConfig(d_outer=32, d_main=48, heads_outer=2, n_enc=1, n_main=2, n_dec=1, align=align, max_patch=8,
                          main_mixer="grassmann", main_rank=6, main_offsets=(1, 2, 4), outer_mixer=outer,
                          outer_rank=5, outer_offsets=(1, 3))  # fmt: skip
    m = SpaceHNet(cfg).eval()
    x = toks(80)
    with torch.no_grad():
        ref, _ = m(x)
        y = x.clone()
        y[:, 50:] = torch.tensor(list(b"zzzz qq rrrr ss tt uuu v www xx yyy z")[:30])
        torch.testing.assert_close(m(y)[0][:, :50], ref[:, :50])
    s = SpaceHNetStream(m)
    out = torch.stack([s.feed(int(b)) for b in x[0]])
    assert (out - ref[0]).abs().max() < 1e-4


@pytest.mark.parametrize("align", ["end", "start"])
def test_patch_pool_engine_matches_torch(align):
    """patch_pool: the engine's carried patch sum / count gives the torch pooled main input, in one call and split."""
    torch.manual_seed(1)
    m = SpaceHNet(SpaceHNetConfig(d_outer=64, d_main=96, heads_outer=2, heads_main=3, n_enc=2, n_main=2, n_dec=2,
                                  align=align, max_patch=8, patch_pool=True))  # fmt: skip
    with torch.no_grad():
        nn.init.normal_(m.pool.weight, std=0.2)  # zero-init in training: make the pooled path matter here
    m.eval()
    x = toks()
    with torch.no_grad():
        ref, _ = m(x)
    lm = fused_hnet.FusedHNet(fused_hnet.export(m, "f32"), block=16)
    assert np.abs(lm.logits_all(x[0].numpy()) - ref[0].numpy()).max() < 1e-4
    lm.reset()
    lm.prefill(x[0, :37].numpy())
    assert np.abs(lm.logits_all(x[0, 37:].numpy()) - ref[0, 37:].numpy()).max() < 1e-4
    with torch.no_grad():  # the pooled input changes the output (the test would pass vacuously otherwise)
        nn.init.zeros_(m.pool.weight)
        assert (m(x)[0] - ref).abs().max() > 1e-3


@pytest.mark.parametrize("align,pool", [("end", False), ("start", True)])
def test_think_engine_matches_torch(align, pool):
    """Latent thinking: the engine's K thought steps after the first ASSISTANT byte give torch's logits, in one call,
    split around the marker, and in greedy decode; K = 0 is the plain model."""
    torch.manual_seed(2)
    m = SpaceHNet(SpaceHNetConfig(d_outer=64, d_main=96, heads_outer=2, heads_main=3, n_enc=2, n_main=2, n_dec=2,
                                  align=align, max_patch=8, patch_pool=pool, think=True))  # fmt: skip
    with torch.no_grad():
        m.halt.bias.fill_(-50.0)  # the engine stops at the halt head; here every row thinks exactly K
        if pool:
            nn.init.normal_(m.pool.weight, std=0.2)
    m.eval()
    x = torch.tensor([list(b"\x01Which course comes first? (1, 0) (2, 1)\x05\x02True, take 0 then 1.\x05")])
    mk = int((x[0] == 2).nonzero()[0])
    outs = {}
    for K in (0, 3):
        m.think_k = K
        with torch.no_grad():
            ref, _ = m(x)
        lm = fused_hnet.FusedHNet(fused_hnet.export(m, "f32"), block=16)
        lm.set_think(K)
        assert np.abs(lm.logits_all(x[0].numpy()) - ref[0].numpy()).max() < 1e-4
        lm.reset()  # split right after the marker: thinking happens once, at the marker
        a = lm.logits_all(x[0, : mk + 1].numpy()).copy()
        b = lm.logits_all(x[0, mk + 1 :].numpy())
        assert np.abs(np.concatenate([a, b]) - ref[0].numpy()).max() < 1e-4
        lm.reset()  # greedy decode after the marker matches torch recomputed byte by byte
        lm.prefill(x[0, : mk + 1].numpy())
        got = lm.generate(6)
        seq = x[:, : mk + 1]
        for _ in range(6):
            with torch.no_grad():
                nxt = int(m(seq)[0][0, -1].argmax())
            seq = torch.cat([seq, torch.tensor([[nxt]])], 1)
        assert got == seq[0, mk + 1 :].tolist()
        outs[K] = ref[0]
    assert (outs[0][:mk] - outs[3][:mk]).abs().max() < 1e-5  # the prompt is not affected
    assert (outs[0][mk:] - outs[3][mk:]).abs().max() > 1e-3  # the answer is


def test_think_halt_engine_matches_torch_rule():
    """The engine stops after the first thought whose halt logit is > 0, like think_eval's rule in torch."""
    torch.manual_seed(3)
    m = SpaceHNet(SpaceHNetConfig(d_outer=64, d_main=96, heads_outer=2, heads_main=3, n_enc=1, n_main=2, n_dec=2,
                                  max_patch=8, think=True)).eval()  # fmt: skip
    x = torch.tensor([list(b"\x01Which course comes first? (1, 0) (2, 1)\x05\x02")])
    for bias in (-50.0, 50.0, 0.0, 0.3, -0.3):
        with torch.no_grad():
            m.halt.bias.fill_(bias)
            m.think_k = 12
            st = m(x)[1]
            hl = torch.cat([st["halt0_logits"], st["halt_logits"][0]])  # before any thought, then after each
        stop = (hl > 0).nonzero()
        want = int(stop[0]) if len(stop) else 12
        lm = fused_hnet.FusedHNet(fused_hnet.export(m, "f32"))
        lm.set_think(12)
        lm.prefill(x[0].numpy())
        assert lm.thoughts_used() == want
        m.think_k = want
        with torch.no_grad():
            ref = m(x)[0][0, -1].numpy()
        assert np.abs(lm.logits - ref).max() < 1e-4


@pytest.mark.parametrize("pool", [False, True])
def test_main_delay_engine_matches_torch(pool):
    """main_delay=1: the engine reads the previous patch's main output (the start vector first), one call and split."""
    torch.manual_seed(4)
    m = SpaceHNet(SpaceHNetConfig(d_outer=64, d_main=96, heads_outer=2, heads_main=3, n_enc=1, n_main=2, n_dec=2,
                                  align="start", max_patch=8, patch_pool=pool, main_delay=1))  # fmt: skip
    with torch.no_grad():
        nn.init.normal_(m.delay_start, std=0.5)
        if pool:
            nn.init.normal_(m.pool.weight, std=0.2)
    m.eval()
    x = toks()
    with torch.no_grad():
        ref, _ = m(x)
    lm = fused_hnet.FusedHNet(fused_hnet.export(m, "f32"), block=16)
    assert np.abs(lm.logits_all(x[0].numpy()) - ref[0].numpy()).max() < 1e-4
    lm.reset()
    lm.prefill(x[0, :37].numpy())
    assert np.abs(lm.logits_all(x[0, 37:].numpy()) - ref[0, 37:].numpy()).max() < 1e-4


@pytest.mark.parametrize("pool", [False, True])
def test_pipelined_decode_matches_sequential(pool):
    """main_delay=1: the pipelined decode (main stack on its own thread) gives the sequential greedy bytes, and a
    second call continues where the first stopped."""
    torch.manual_seed(5)
    m = SpaceHNet(SpaceHNetConfig(d_outer=64, d_main=96, heads_outer=2, heads_main=3, n_enc=1, n_main=2, n_dec=2,
                                  align="start", max_patch=8, patch_pool=pool, main_delay=1, conv_size=4))  # fmt: skip
    with torch.no_grad():
        nn.init.normal_(m.delay_start, std=0.5)
        if pool:
            nn.init.normal_(m.pool.weight, std=0.2)
    arr = fused_hnet.export(m.eval(), "f32")
    a, b = fused_hnet.FusedHNet(arr), fused_hnet.FusedHNet(arr)
    for lm in (a, b):
        lm.prefill(toks(30)[0].numpy())
    want = a.generate(60) + a.generate(40)
    got = b.generate_pipelined(60) + b.generate_pipelined(40)
    assert got == want


@pytest.mark.parametrize("delay", [0, 1])
def test_threaded_engine_matches_single_thread(delay):
    """Threads (main stack in lockstep for single-row steps, capped at the heads) give the single-thread logits and
    greedy bytes; delay 1 also through the pipelined decode."""
    torch.manual_seed(6)
    m = SpaceHNet(SpaceHNetConfig(d_outer=64, d_main=96, heads_outer=2, heads_main=3, n_enc=1, n_main=3, n_dec=2,
                                  align="start", max_patch=8, conv_size=4, main_delay=delay))  # fmt: skip
    arr = fused_hnet.export(m.eval(), "f32")
    x = toks()[0].numpy()
    one = fused_hnet.FusedHNet(arr)
    for threads in (2, 3, 8):
        lm = fused_hnet.FusedHNet(arr, threads=threads, outer_threads=threads)
        assert np.abs(lm.logits_all(x) - one.logits_all(x)).max() < 1e-4
        one.reset(); lm.reset()
        one.prefill(x[:40]); lm.prefill(x[:40])
        want = one.generate(50)
        assert lm.generate(50) == want
        if delay:
            lm.reset(); lm.prefill(x[:40])
            assert lm.generate_pipelined(50) == want
        one.reset()


def test_range_parallel_prefill_matches_sequential():
    """Range-parallel prefill (each block split into ranges run from a zero state, then corrected through the
    affine GDN state map) gives the sequential logits and final state, and the same greedy bytes after it."""
    torch.manual_seed(7)
    m = SpaceHNet(SpaceHNetConfig(d_outer=64, d_main=96, heads_outer=2, heads_main=3, n_enc=1, n_main=3, n_dec=2,
                                  align="start", max_patch=8, conv_size=4))  # fmt: skip
    arr = fused_hnet.export(m.eval(), "f32")
    x = np.concatenate([toks()[0].numpy()] * 8)  # enough rows for >= 16 per range in every stack
    one = fused_hnet.FusedHNet(arr, block=len(x))
    want = one.logits_all(x)
    for nr in (2, 3, 4):
        lm = fused_hnet.FusedHNet(arr, block=len(x), ranges=nr)
        got = lm.logits_all(x)
        assert np.abs(got - want).max() < 1e-3, nr
        assert np.abs(lm.S - one.S).max() < 1e-3, nr
        lm.reset(); one.reset()
        lm.prefill(x); one.prefill(x)
        assert lm.generate(30) == one.generate(30), nr
        one.reset(); one.logits_all(x)
