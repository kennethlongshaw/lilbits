"""End-to-end micro pipeline for training a tool-using LLM agent the modern way, on one GPU, served on one CPU core.

    stage 1  pretrain   next-byte prediction on 80% WikiText-103 + 20% world prose (lilbits.agent_world.prose_corpus:
                        the four logic tasks' rules and problem setups, no questions or answers)
    stage 2  midtrain   worked solutions (solver traces, a witness, the answer) at levels L0 -> L2 with the smooth
                        curriculum, 20% replay of stage 1 data
    stage 3  sft        chat episodes: question, work, a `check` tool call, the tool's result, the answer; 30% start
                        with a wrong guess that the tool rejects and the model fixes
    stage 4  grpo       the same episodes played on the Rust engine, rewarded by the Reasoning Gym verifier

Every stage draws from one shared world (lilbits.agent_world), so content lines up from prose to environment. Level 3
is never trained on. The plan: https://claude.ai/artifact/Tuw1cGrnPXeiXpZQwW3Uk1

    uv run --extra rg python examples/22_agent_pipeline.py pretrain runs/22/s1.pt
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("ex20", HERE / "20_wikitext_reasoning_gym.py")
ex20 = importlib.util.module_from_spec(_spec)
sys.modules["ex20"] = ex20
_spec.loader.exec_module(ex20)

from lilbits import agent_world as W  # noqa: E402
from lilbits.corpus import CorpusBytes  # noqa: E402
from lilbits.measure import Meter  # noqa: E402

ARCH = "hnet"
S1 = {"bytes_per_param": 100, "prose_frac": 0.2, "prose_per_task_level": 1500, "lr": 3e-3, "wd": 0.01,
      "bytes_per_step": 8192, "windows": (128, 256, 512, 1024), "seed": 0}  # fmt: skip


def _bytes(text: str, dev: str) -> torch.Tensor:
    return torch.frombuffer(bytearray(text.encode()), dtype=torch.uint8).to(dev)


@torch.no_grad()
def bpb_on(model, data: torch.Tensor, dev: str, rows: int = 64, length: int = 512, seed: int = 999) -> float:
    g = torch.Generator(device=dev).manual_seed(seed)
    ix = torch.randint(0, len(data) - length - 1, (rows, 1), device=dev, generator=g)
    x = data[ix + torch.arange(length + 1, device=dev)].long()
    model.eval()
    tot = 0.0
    for xb in x.split(16):
        logits = model(xb[:, :-1])[0]
        tot += F.cross_entropy(logits.flatten(0, 1), xb[:, 1:].flatten()).item() * len(xb)
    model.train()
    return tot / rows / math.log(2)


def cmd_pretrain(a) -> dict:
    """Stage 1: WikiText-103 + world prose, mixed window lengths, steps from bytes per parameter."""
    dev = ex20.device()
    cfg = {**ex20.ARCHS[ARCH], **ex20.TRAIN, "corpus": ex20.CORPUS, "stage1": dict(S1, steps=a.steps)}
    torch.manual_seed(S1["seed"])
    model = ex20.build(cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    t_data = time.perf_counter()
    wiki = CorpusBytes("train", source=ex20.CORPUS).data.to(dev)
    prose = _bytes(W.prose_corpus(S1["prose_per_task_level"]), dev)
    wiki_test = CorpusBytes("test", source=ex20.CORPUS).data.to(dev)
    # held-out world prose: the setups of the test problems (never trained on), levels 0-3
    prose_test = _bytes("\n\n".join(W.prose(p) for lv in range(4) for p in W.test_set(lv)), dev)
    data_s = time.perf_counter() - t_data
    steps = a.steps or math.ceil(S1["bytes_per_param"] * n_params / S1["bytes_per_step"])
    print(f"stage 1: {n_params:,} params, {steps} steps x {S1['bytes_per_step']} bytes, world prose "
          f"{len(prose) / 1e6:.1f} MB ({S1['prose_frac']:.0%} of rows), WikiText {len(wiki) / 1e6:.0f} MB, "
          f"data built in {data_s:.0f} s", flush=True)  # fmt: skip
    opt = torch.optim.AdamW(model.parameters(), lr=S1["lr"], betas=(0.9, 0.95), weight_decay=S1["wd"], fused=True)
    step_fn = lambda x: ex20.fl.loss_fn(model, x)[0]
    if a.compile:  # the H-Net recompiles per window length and patch count: ~5 min of warmup for a small speedup
        step_fn = torch.compile(step_fn, dynamic=False)
    g = torch.Generator(device=dev).manual_seed(S1["seed"])
    gl = torch.Generator().manual_seed(S1["seed"] + 1)
    log, losses = [], []
    torch.cuda.reset_peak_memory_stats()
    with Meter() as mt, ex20.GpuPower() as pw:
        t0 = time.perf_counter()
        for step in range(1, steps + 1):
            L = S1["windows"][int(torch.randint(len(S1["windows"]), (1,), generator=gl))]
            B = S1["bytes_per_step"] // L
            n_p = int((torch.rand(B, generator=gl) < S1["prose_frac"]).sum())
            src = [(prose, n_p), (wiki, B - n_p)]
            rows = []
            for data, n in src:
                if n:
                    ix = torch.randint(0, len(data) - L - 1, (n, 1), device=dev, generator=g)
                    rows.append(data[ix + torch.arange(L + 1, device=dev)])
            x = torch.cat(rows).long()
            for grp in opt.param_groups:
                grp["lr"] = ex20.fl.lr_at(step - 1, steps, S1["lr"])
            loss = step_fn(x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach())
            if step % a.log_every == 0 or step == steps:
                row = {"step": step, "train_bpb": torch.stack(losses).mean().item() / math.log(2),
                       "s": time.perf_counter() - t0}  # fmt: skip
                log.append(row)
                print(json.dumps(row), flush=True)
                losses = []
        torch.cuda.synchronize()
    n_bytes = steps * S1["bytes_per_step"]
    res = {"bpb_wikitext": bpb_on(model, wiki_test, dev), "bpb_world_prose": bpb_on(model, prose_test, dev),
           "params": n_params}  # fmt: skip
    cfg["pretrain"] = {**ex20.stage_record(mt, pw, n_bytes, 0.0), "steps": steps, "data_s": data_s, **res}
    cfg["eval"] = {"bytes_per_patch": 5.9}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": cfg, "state": model.state_dict(), "step": steps, "log": log}, a.out)
    print(json.dumps({"stage": 1, **res, "wall_s": mt.wall_s, "gpu_kj": pw.joules / 1e3,
                      "peak_vram_mib": torch.cuda.max_memory_allocated() / 2**20}), flush=True)  # fmt: skip
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pretrain", help="stage 1")
    p.add_argument("out")
    p.add_argument("--steps", type=int, default=0, help="default: 100 bytes per parameter")
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--compile", action="store_true")
    a = ap.parse_args()
    {"pretrain": cmd_pretrain}[a.cmd](a)


if __name__ == "__main__":
    main()
