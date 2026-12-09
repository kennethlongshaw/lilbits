"""Fused CPU runtime for SpaceHNet (models/space_hnet.py) on the Rust engine (`rust/lilbits_fused/src/hnet.rs`).

`export(model, fmt)` packs the three GDN stacks the way `fused.export` packs LeanLM's blocks (norm gains, conv scales
and o_norm folded in; q/k/v/gate/a/b and SwiGLU gate/up merged; tile-major), plus the up / down / residual
projections (n_up, n_down folded into up / down) and the tied embedding / head (final norm folded into the head).
`FusedHNet(arrays)` runs it with numpy + ctypes only; the main stack steps only on patch boundaries.

    arrays = export(model, "w8a8"); np.savez("m.npz", **arrays)
    lm = FusedHNet(dict(np.load("m.npz")))
    lm.prefill(prompt_bytes); out = lm.generate(256)
"""

from __future__ import annotations

import ctypes as C

import numpy as np

from lilbits.inference.fused import FMT, _Layer, _Mat, _Model, _rows, _tiles, _up32, load_kernel

ALIGN = {"end": 0, "start": 1}


def _stack(sd: dict, prefix: str, n: int, d: int, H: int, fmt: str, out: dict, name: str, K: int = 1) -> int:
    dp = _up32(d)
    hid = sd[f"{prefix}0.mlp.gate.weight"].shape[0]
    hp = _up32(hid)
    for l in range(n):
        g = lambda k, p=f"{prefix}{l}.": sd[p + k]
        conv = lambda k, g=g: g(f"mixer.conv_{k}.conv.weight")[:, 0, :]  # (d, K)
        fold = conv if K == 1 else (lambda k: 1.0)  # K = 1: the conv is a per-row scale
        w_in = np.concatenate(
            [
                g("mixer.q.weight") * fold("q"),
                g("mixer.k.weight") * fold("k"),
                g("mixer.v.weight") * fold("v"),
                g("mixer.gate.weight"),
                g("mixer.a.weight"),
                g("mixer.b.weight"),
            ]
        )
        put = lambda k, parts, l=l: out.update({f"{name}.l{l}.{k}.{x}": v for x, v in parts.items()})
        put("in", _tiles(w_in * g("n1.weight")[None], fmt, dp))
        put("o", _tiles(g("mixer.o.weight") * np.tile(g("mixer.o_norm.weight"), H)[None], fmt, dp))
        put("up", _tiles(np.concatenate([g("mlp.gate.weight"), g("mlp.up.weight")]) * g("n2.weight")[None], fmt, dp))
        put("down", _tiles(g("mlp.down.weight"), fmt, hp))
        if K > 1:
            taps = np.concatenate([conv("q"), conv("k"), conv("v")]).T  # tap-major (K x 3d)
            out[f"{name}.l{l}.conv"] = np.ascontiguousarray(taps, np.float32)
        out[f"{name}.l{l}.negA"] = -np.exp(g("mixer.A_log")).astype(np.float32)
        out[f"{name}.l{l}.dt_bias"] = g("mixer.dt_bias").astype(np.float32)
    out[f"{name}.meta"] = np.array([d, dp, H, d // H, hid, hp, n, 256, FMT[fmt], K], np.int64)
    return hid


def export(model, fmt: str = "w8a8") -> dict[str, np.ndarray]:
    if fmt not in FMT:
        raise ValueError(f"fmt must be one of {list(FMT)}")
    c = model.cfg
    if getattr(c, "main_loops", 1) > 1:
        raise ValueError("the engine runs the main network once per patch: main_loops > 1 is torch only")
    if getattr(c, "recall_heads", 0) or getattr(c, "patch_attn", 0) or getattr(c, "loglin_attn", 0) or \
            getattr(c, "copy_head", False) or getattr(c, "split_digits", False) or \
            getattr(c, "split_punct", False) or getattr(c, "split_case", False) or \
            getattr(c, "pool_attn", 0) or getattr(c, "stem_conv", 0) or getattr(c, "outer_conv", 0) or \
            getattr(c, "byte_attn", 0):
        raise ValueError("the engine assumes one head count per stack: recall_heads is torch only")
    if getattr(c, "patching", "space") != "space" or getattr(c, "inner_layers", 0):
        raise ValueError("the engine decides patches by the space rule: patching='learned' is torch only")
    sd = {k: v.detach().float().cpu().numpy() for k, v in model.state_dict().items()}
    do, dm = c.d_outer, c.d_main
    po, pm = _up32(do), _up32(dm)
    out: dict[str, np.ndarray] = {}
    K = getattr(c, "conv_size", 1)
    _stack(sd, "encoder.", c.n_enc, do, c.heads_outer, fmt, out, "enc", K)
    _stack(sd, "main.", c.n_main, dm, c.heads_main, fmt, out, "main", K)
    _stack(sd, "decoder.", c.n_dec, do, c.heads_outer, fmt, out, "dec", K)
    E = sd["embed.weight"]
    out.update({f"emb.{k}": v for k, v in _rows(E, fmt, po).items()})
    out.update({f"head.{k}": v for k, v in _tiles(E * sd["norm.weight"][None], fmt, po).items()})
    out.update({f"up.{k}": v for k, v in _tiles(sd["up.weight"] * sd["n_up.weight"][None], fmt, po).items()})
    out.update({f"down.{k}": v for k, v in _tiles(sd["down.weight"] * sd["n_down.weight"][None], fmt, pm).items()})
    out.update({f"res.{k}": v for k, v in _tiles(sd["residual.weight"], fmt, po).items()})
    if getattr(c, "patch_pool", False):  # main input = up(rms(h + pool(mean of the previous patch's h)))
        out.update({f"pool.{k}": v for k, v in _tiles(sd["pool.weight"], fmt, po).items()})
    if getattr(c, "think", False):  # thought input = think(rms(z)) + think_emb, n_think's gain folded in
        out.update({f"think.{k}": v for k, v in _tiles(sd["think_proj.weight"] * sd["n_think.weight"][None], fmt,
                                                        pm).items()})  # fmt: skip
        out["think_emb"] = sd["think_emb"].astype(np.float32)
        if "halt.weight" in sd:  # stop after the first thought with halt(n_think(z)) > 0
            out["halt_w"] = (sd["halt.weight"][0] * sd["n_think.weight"]).astype(np.float32)
            out["halt_b"] = sd["halt.bias"].astype(np.float32).reshape(1)
        out["hthink"] = np.array([int(getattr(model, "think_k", 0))], np.int64)
    if getattr(c, "main_delay", 0):  # bytes of patch p read patch p - 1's main output
        if c.main_delay != 1:
            raise ValueError("the engine runs main_delay 0 or 1")
        out["delay_start"] = sd["delay_start"].astype(np.float32)
    if getattr(c, "ngram_table", ""):  # word n-gram memory: keys, ids, embeddings, projection, gate (f32)
        from lilbits.models.ngram import _MULT, _PAIR, _to_signed

        ng = model.ngram
        for i in (1, 2):
            out[f"ng_k{i}"] = getattr(ng, f"k{i}_sorted").cpu().numpy().astype(np.int64)
            out[f"ng_id{i}"] = getattr(ng, f"k{i}_ids").cpu().numpy().astype(np.int64)
            out[f"ng_e{i}"] = sd[f"ngram.e{i}.weight"].astype(np.float32)
        out["ng_proj"] = sd["ngram.proj.weight"].astype(np.float32)
        out["ng_gate_w"] = (sd["ngram.gate.weight"][0] * sd["ngram.n.weight"]).astype(np.float32)
        out["ng_gate_b"] = sd["ngram.gate.bias"].astype(np.float32).reshape(1)
        out["ng_mult"] = np.array(_MULT, np.int64)
        out["ng_pair"] = np.array([_to_signed(_PAIR)], np.int64)
    out["hmeta"] = np.array([ALIGN[c.align], c.max_patch, FMT[fmt]], np.int64)
    return out


class _HModel(C.Structure):
    _fields_ = [
        ("enc", _Model),
        ("main", _Model),
        ("dec", _Model),
        ("up", _Mat),
        ("down", _Mat),
        ("res", _Mat),
        ("align", C.c_int),
        ("max_patch", C.c_int),
        ("pool", _Mat),
        ("think", _Mat),
        ("think_emb", C.c_void_p),
        ("think_k", C.c_int),
        ("halt_w", C.c_void_p),
        ("halt_b", C.c_float),
        ("threads", C.c_int),
        ("outer_threads", C.c_int),
        ("delay_start", C.c_void_p),
        ("ranges", C.c_int),
        ("ngram", C.c_void_p),
    ]


class _NgramC(C.Structure):
    _fields_ = [
        ("k1", C.c_void_p),
        ("id1", C.c_void_p),
        ("n1", C.c_int64),
        ("e1", C.c_void_p),
        ("k2", C.c_void_p),
        ("id2", C.c_void_p),
        ("n2", C.c_int64),
        ("e2", C.c_void_p),
        ("d_emb", C.c_int),
        ("proj", C.c_void_p),
        ("gate_w", C.c_void_p),
        ("gate_b", C.c_float),
        ("mult", C.c_void_p),
        ("pair", C.c_int64),
    ]


def _bind_hnet(lib: C.CDLL) -> C.CDLL:
    if getattr(lib, "_hnet_bound", False):
        return lib
    fp = np.ctypeslib.ndpointer
    m = C.POINTER(_HModel)
    lib.hnet_work_floats.argtypes = [m, C.c_int]
    lib.hnet_work_floats.restype = C.c_long
    lib.hnet_state_floats.argtypes = [m]
    lib.hnet_state_floats.restype = C.c_long
    lib.hnet_zd_floats.argtypes = [m]
    lib.hnet_zd_floats.restype = C.c_long
    lib.hnet_set_delay.argtypes = [m, C.c_void_p]
    lib.hnet_set_delay.restype = None
    lib.hnet_set_threads.argtypes = [m, C.c_int, C.c_int]
    lib.hnet_set_threads.restype = None
    lib.hnet_set_think.argtypes = [m, C.c_int]
    lib.hnet_set_think.restype = None
    lib.hnet_set_ngram.argtypes = [m, C.c_void_p]
    lib.hnet_set_ngram.restype = None
    f32, i32 = fp(np.float32), fp(np.int32)
    lib.hnet_forward.argtypes = [m, i32, C.c_int, f32, f32, i32, f32, C.c_int, f32, C.c_int]
    lib.hnet_forward.restype = C.c_long
    lib.hnet_generate.argtypes = [m, C.c_int, C.c_int, f32, f32, i32, f32, f32, i32]
    lib.hnet_generate.restype = C.c_long
    lib.hnet_generate_pipelined.argtypes = [m, C.c_int, C.c_int, f32, f32, i32, f32, i32]
    lib.hnet_generate_pipelined.restype = C.c_long
    lib._hnet_bound = True
    return lib


class FusedHNet:
    """Batch-1, one-thread inference on an exported SpaceHNet. State (GDN states, current patch row, boundary
    state) lives on the object; prefill / generate continue from it."""

    def __init__(self, arrays: dict[str, np.ndarray], block: int = 64, threads: int = 1, outer_threads: int = 1,
                 ranges: int = 1):
        self.lib = _bind_hnet(load_kernel())
        self.arr = {k: np.ascontiguousarray(v) for k, v in arrays.items()}
        align, max_patch, fmt = (int(x) for x in self.arr["hmeta"])
        self.fmt = next(k for k, v in FMT.items() if v == fmt)

        def mat(name: str, rows: int, cols: int, cpad: int, f: int = fmt) -> _Mat:
            s = self.arr.get(name + ".s")
            rpad = int(self.arr[name + ".rpad"][0]) if name + ".rpad" in self.arr else 0
            return _Mat(
                rows, cols, cpad, f, self.arr[name + ".w"].ctypes.data, None if s is None else s.ctypes.data, rpad
            )

        self._keep = []

        def model(name: str, with_io: bool) -> _Model:
            meta = [int(x) for x in self.arr[f"{name}.meta"]]
            d, dp, H, D, hid, hp, L, V = meta[:8]
            K = meta[9] if len(meta) > 9 else 1
            layers = (_Layer * L)()
            for l in range(L):
                p = f"{name}.l{l}"
                layers[l] = _Layer(
                    mat(f"{p}.in", 4 * d + 2 * H, d, dp),
                    mat(f"{p}.o", d, d, dp),
                    mat(f"{p}.up", 2 * hid, d, dp),
                    mat(f"{p}.down", d, hid, hp),
                    self.arr[f"{p}.negA"].ctypes.data,
                    self.arr[f"{p}.dt_bias"].ctypes.data,
                    self.arr[f"{p}.conv"].ctypes.data if K > 1 else None,
                )
            self._keep.append(layers)
            emb_fmt = FMT["i8"] if self.fmt == "w8a8" else fmt
            emb = mat("emb", V, d, dp, emb_fmt) if with_io else _Mat()
            head = mat("head", V, d, dp) if with_io else _Mat()
            return _Model(d, dp, H, D, hid, hp, L, V, np.finfo(np.float32).eps, emb, head, layers, K)

        enc, main, dec = model("enc", True), model("main", False), model("dec", False)
        do, dm = enc.d, main.d
        self.m = _HModel(
            enc,
            main,
            dec,
            mat("up", dm, do, enc.dpad),
            mat("down", do, dm, main.dpad),
            mat("res", do, do, enc.dpad),
            align,
            max_patch,
            mat("pool", do, do, enc.dpad) if "pool.w" in self.arr else _Mat(),
            mat("think", dm, dm, main.dpad) if "think.w" in self.arr else _Mat(),
            self.arr["think_emb"].ctypes.data if "think_emb" in self.arr else None,
            int(self.arr["hthink"][0]) if "hthink" in self.arr else 0,
            self.arr["halt_w"].ctypes.data if "halt_w" in self.arr else None,
            float(self.arr["halt_b"][0]) if "halt_b" in self.arr else 0.0,
            max(1, threads),
            max(1, outer_threads),
            None,
            max(1, ranges),
            None,
        )
        if "ng_k1" in self.arr:  # word n-gram memory (lilbits.models.ngram)
            a = self.arr
            self._ng = _NgramC(
                a["ng_k1"].ctypes.data, a["ng_id1"].ctypes.data, len(a["ng_k1"]), a["ng_e1"].ctypes.data,
                a["ng_k2"].ctypes.data, a["ng_id2"].ctypes.data, len(a["ng_k2"]), a["ng_e2"].ctypes.data,
                int(a["ng_e1"].shape[1]), a["ng_proj"].ctypes.data, a["ng_gate_w"].ctypes.data,
                float(a["ng_gate_b"][0]), a["ng_mult"].ctypes.data, int(a["ng_pair"][0]),
            )  # fmt: skip
            self.lib.hnet_set_ngram(C.byref(self.m), C.cast(C.pointer(self._ng), C.c_void_p))
        if "delay_start" in self.arr:
            self.lib.hnet_set_delay(C.byref(self.m), self.arr["delay_start"].ctypes.data)
        self.block = block
        self.work = np.zeros(self.lib.hnet_work_floats(C.byref(self.m), block), np.float32)
        self.S = np.zeros(self.lib.hnet_state_floats(C.byref(self.m)), np.float32)
        self.zd = np.zeros(self.lib.hnet_zd_floats(C.byref(self.m)), np.float32)
        self.bst = np.array([-1, -1, 0], np.int32)
        self.logits = np.zeros(256, np.float32)
        self.main_steps = 0

    def generate_pipelined(self, n: int) -> list[int]:
        """`generate` for a main_delay 1 model, with the main stack on its own thread one patch behind."""
        first = int(self.logits.argmax())
        if n <= 1:
            return [first][:n]
        out = np.zeros(n - 1, np.int32)
        steps = self.lib.hnet_generate_pipelined(C.byref(self.m), first, n - 1, self.S, self.zd, self.bst, self.logits, out)
        if steps < 0:
            raise ValueError("pipelined decode needs a main_delay 1 model")
        self.main_steps += steps
        return [first, *out.tolist()]

    def set_think(self, k: int) -> None:
        """Thought steps after the session's first ASSISTANT byte (0 = off); applies until the session has thought."""
        self.lib.hnet_set_think(C.byref(self.m), int(k))

    def thoughts_used(self) -> int:
        """Thought steps taken in this session (0 before the first ASSISTANT byte or without thinking)."""
        return max(0, int(round(float(self.zd[-1]))) - 1) if "think.w" in self.arr else 0

    def weight_bytes(self) -> int:
        return sum(v.nbytes for k, v in self.arr.items() if not k.endswith(("meta", ".rpad")))

    def state_bytes(self) -> int:
        return self.S.nbytes + self.zd.nbytes

    def reset(self) -> None:
        self.S[:] = 0
        self.zd[:] = 0
        self.bst[:] = (-1, -1, 0)
        self.main_steps = 0

    def prefill(self, toks) -> np.ndarray:
        t = np.ascontiguousarray(toks, np.int32)
        self.main_steps += self.lib.hnet_forward(
            C.byref(self.m), t, len(t), self.S, self.zd, self.bst, self.logits, 0, self.work, self.block
        )
        return self.logits

    def logits_all(self, toks) -> np.ndarray:
        t = np.ascontiguousarray(toks, np.int32)
        out = np.zeros((len(t), 256), np.float32)
        self.main_steps += self.lib.hnet_forward(
            C.byref(self.m), t, len(t), self.S, self.zd, self.bst, out, 1, self.work, self.block
        )
        return out

    def generate(self, n: int) -> list[int]:
        """Greedy n bytes after a prefill (same convention as FusedLM.generate)."""
        first = int(self.logits.argmax())
        if n <= 1:
            return [first][:n]
        out = np.zeros(n - 1, np.int32)
        self.main_steps += self.lib.hnet_generate(
            C.byref(self.m), first, n - 1, self.S, self.zd, self.bst, self.logits, self.work, out
        )
        return [first, *out.tolist()]
