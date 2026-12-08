"""Prefill KB/s on a WikiText slice: sequential 1 thread, heads split over 8 threads, and range-parallel prefill.
usage: prefill_ranges_bench.py <model.w8a8.npz> <prompt.bin>"""
import sys
import time

import numpy as np

from lilbits.inference.fused_hnet import FusedHNet

P = np.frombuffer(open(sys.argv[2], "rb").read(), np.uint8).astype(np.int32)
a = dict(np.load(sys.argv[1]))
cfgs = [("1 thread", dict(block=256)), ("heads, 8 threads", dict(block=256, threads=8, outer_threads=8))]
cfgs += [(f"ranges {r}", dict(block=4096, ranges=r)) for r in (4, 8)]
cfgs += [("ranges 8, block 16K", dict(block=16384, ranges=8))]
for L in [2048, 8192, 32768, 131072]:
    out = []
    for name, kw in cfgs:
        best = 1e9
        for _ in range(3):
            m = FusedHNet(a, **kw)
            m.reset()
            t0 = time.perf_counter()
            m.prefill(P[:L])
            best = min(best, time.perf_counter() - t0)
        out.append(f"{name} {L / best / 1e3:.0f}")
    print(f"{L // 1024} KB: " + " | ".join(out) + "  (KB/s)", flush=True)
