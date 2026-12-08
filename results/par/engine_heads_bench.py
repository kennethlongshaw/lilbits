"""Engine decode/prefill speed vs threads: 5-head base vs 8-head model (same 10M space recipe).
Interleaved A/B per thread count, best of R repeats, real text prompt."""
import sys
import os
import time

import numpy as np

from lilbits.inference.fused_hnet import FusedHNet

MODELS = {"5 heads": os.environ.get("M5", "runs/10m_rep/s3b.w8a8.npz"), "8 heads": os.environ.get("M8", "runs/par/h8/s3b.w8a8.npz")}
THREADS = [int(t) for t in sys.argv[1].split(",")] if len(sys.argv) > 1 else [1, 2, 4, 5, 8]
OUTER = int(sys.argv[3]) if len(sys.argv) > 3 else 0
R = int(sys.argv[2]) if len(sys.argv) > 2 else 3
import os
text = open(os.environ.get("PROMPT", "README.md"), "rb").read()[:2048]
prompt = np.frombuffer(text, np.uint8).astype(np.int32)
N = 1024
arrs = {k: dict(np.load(v)) for k, v in MODELS.items()}
res = {}
for t in THREADS:
    for _ in range(R):
        for name, a in arrs.items():
            m = FusedHNet(a, threads=t, outer_threads=OUTER or t)
            m.reset()
            t0 = time.perf_counter(); m.prefill(prompt); tp = time.perf_counter() - t0
            t0 = time.perf_counter(); m.generate(N); tg = time.perf_counter() - t0
            r = res.setdefault((name, t), [1e9, 1e9])
            r[0] = min(r[0], tp / len(prompt) * 1e6); r[1] = min(r[1], tg / N * 1e6)
    for name in arrs:
        p, g = res[(name, t)]
        print(f"{name} threads {t}: prefill {p:.1f} us/B ({1e3 / p:.0f} KB/s), decode {g:.1f} us/B ({1e3 / g:.1f} KB/s)",
              flush=True)
