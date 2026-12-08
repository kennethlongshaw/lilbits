import sys, time, numpy as np
from lilbits.inference.fused_hnet import FusedHNet
P = np.frombuffer(open("/tmp/claude-1000/-home-kenneth-RustroverProjects-lilbits/a1f5f851-fa1d-462b-8152-35d5535f170c/scratchpad/wiki32k.bin","rb").read(), np.uint8).astype(np.int32)
a = dict(np.load(sys.argv[1]))
cfgs = [("heads, 8 threads", dict(block=256, threads=8, outer_threads=8))] + [(f"ranges {r}", dict(block=4096, ranges=r)) for r in (4, 6, 8)] + [("ranges 8, block 1024", dict(block=1024, ranges=8))]
for L in [2048, 8192, 32768]:
    out = []
    for name, kw in cfgs:
        best = 1e9
        for _ in range(3):
            m = FusedHNet(a, **kw); m.reset()
            t0 = time.perf_counter(); m.prefill(P[:L]); best = min(best, time.perf_counter() - t0)
        out.append(f"{name} {L/best/1e3:.0f}")
    print(f"{L//1024} KB: " + " | ".join(out) + "  (KB/s)", flush=True)
