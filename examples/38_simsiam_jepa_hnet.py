"""SimSiam-style JEPA pretraining for a byte H-Net with a GDN main network.

    bytes -> embed (d_byte, tied head)
          -> BYTE ENCODER: causal sliding-window self-attention over the last `window` (100) bytes + SwiGLU, every byte
          -> ROUTER (H-Net dynamic chunking on the encoder states, ratio loss towards `target_ratio` bytes per chunk,
             capped at `max_chunk` bytes)
          -> CHUNK ENCODER: bidirectional attention over each chunk's bytes (encoder state + raw byte embedding),
             mean-pooled to one vector per chunk, scaled by the router's STE confidence
          -> MAIN: GDN blocks (d_main), one step per chunk
          -> DECODER: every byte of chunk c reads the main output of chunk c-1 (chunk c's own vector saw all of
             chunk c's bytes, so reading it would leak the bytes being predicted), plus its encoder state, then one
             causal sliding-window attention block -> next-byte logits

Losses (one optimizer step):
    ce      next-byte cross-entropy (the anchor that keeps the representation from collapsing on its own)
    ratio   H-Net ratio loss, gradient only (as in SpaceHNet), so chunks hold ~target_ratio bytes
    jepa    SimSiam: at K sampled chunks i per row, X = everything up to chunk i, Y = the next `y_chunks` chunk(s).
            online:  p_i = predictor(projector(z_i)),  z_i = main output at chunk i (has seen bytes < start of Y)
            target:  t = mean over Y's chunks of projector(main output), Y encoded ON ITS OWN (its own byte attention,
                     its own routing, a fresh GDN state), same weights, model.eval(), torch.no_grad()
            loss = 1 - cos(p_i, t). Stop-gradient + predictor asymmetry, no EMA copy.
    var     VICReg-style hinge on the per-dim std of the L2-normalized (x sqrt(d)) online projector outputs, so it cannot
            be met by growing the scale
    cov     (--cov > 0) VICReg decorrelation: sum of squared off-diagonal covariances of the same normalized online
            embeddings / d, pushing information into more dimensions
    mean    (--mean > 0) ||batch mean of the L2-normalized online embeddings||^2: the VICReg terms are centered and
            never touch the mean, so this pushes the embeddings out of a shared cone over the whole hypersphere (the target side has no gradient,
            so the penalty goes on the shared-weight online embeddings that produce the targets)

Monitored every log step: target per-dim std and effective rank across the batch (a falling rank is the early sign of
collapse), online effective rank, predicted-vs-target cosine (near 1.0 very early = suspect a shortcut), bytes per
chunk; every eval step: held-out bpb on fineweb_edu_test.

    python examples/38_simsiam_jepa_hnet.py --steps 3000 --out results/simsiam_jepa/jepa0.3_s0.json
    python examples/38_simsiam_jepa_hnet.py --steps 3000 --cov 0.1 --out results/simsiam_jepa/jepa0.3_cov0.1_s0.json
    python examples/38_simsiam_jepa_hnet.py --steps 3000 --cov 0.1 --mean 0.1 --out ...   # + batch-mean penalty
    python examples/38_simsiam_jepa_hnet.py --jepa 0 --var 0 ...   # same model, byte loss only
    python examples/38_simsiam_jepa_hnet.py --jepa 0 --cov 0.1 ...  # no prediction loss, regularizers only

Results (fineweb_edu, 3,000 steps x 16 x 512 bytes, 4 CPU threads): results/simsiam_jepa/README.md
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from lilbits.layers.ffn import SwiGLU
from lilbits.models.byte_latent import DynamicChunker, cap_patches
from lilbits.models.space_hnet import LocalByteAttention, _gdn_stack, _run


@dataclass
class Cfg:
    d_byte: int = 64
    d_main: int = 128
    heads: int = 4
    window: int = 100
    n_main: int = 3
    conv_size: int = 4
    max_chunk: int = 16
    target_ratio: float = 4.0
    ratio_weight: float = 0.3
    d_proj: int = 128
    d_pred: int = 32  # SimSiam bottleneck predictor


class ByteAttnBlock(nn.Module):
    def __init__(self, d: int, heads: int, window: int):
        super().__init__()
        self.attn = LocalByteAttention(d, heads, window, pos="bias")
        self.n = nn.RMSNorm(d)
        self.mlp = SwiGLU(d, int(d * 8 / 3) // 8 * 8, lambda i, o: nn.Linear(i, o, bias=False))

    def forward(self, x):
        x = self.attn(x)
        return x + self.mlp(self.n(x))


class ChunkEncoder(nn.Module):
    """Bidirectional pre-norm self-attention within each chunk, then a masked mean over the chunk's bytes."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.pos = nn.Parameter(torch.zeros(64, d))  # position inside the chunk (chunks are capped at max_chunk)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.mlp = SwiGLU(d, int(d * 8 / 3) // 8 * 8, lambda i, o: nn.Linear(i, o, bias=False))

    def forward(self, x, mask):  # x (N, L, d), mask (N, L) bool, every row has mask[:, 0] True
        N, L, d = x.shape
        x = x + self.pos[:L]
        q, k, v = self.qkv(self.n1(x)).view(N, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        x = x + self.o(y.transpose(1, 2).reshape(N, L, d))
        x = x + self.mlp(self.n2(x))
        m = mask.float()[..., None]
        return (x * m).sum(1) / m.sum(1)


def eff_rank(e: torch.Tensor) -> float:
    """exp(entropy of the normalized singular values) of the centered batch (Roy & Vetterli 2007)."""
    s = torch.linalg.svdvals((e - e.mean(0)).float())
    p = s / s.sum().clamp_min(1e-12)
    return float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()))


class SimSiamHNet(nn.Module):
    def __init__(self, c: Cfg):
        super().__init__()
        self.c = c
        lin = lambda i, o: nn.Linear(i, o, bias=False)
        self.embed = nn.Embedding(256, c.d_byte)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.enc = ByteAttnBlock(c.d_byte, c.heads, c.window)
        self.router = DynamicChunker(c.d_byte)
        assert c.max_chunk <= 64, "ChunkEncoder's position table has 64 entries"
        self.chunk = ChunkEncoder(c.d_byte, c.heads)
        self.up_n, self.up = nn.RMSNorm(c.d_byte), lin(c.d_byte, c.d_main)
        self.main = _gdn_stack(c.n_main, c.d_main, c.heads, c.conv_size)
        self.down_n, self.down = nn.RMSNorm(c.d_main), lin(c.d_main, c.d_byte)
        self.start = nn.Parameter(torch.zeros(c.d_main))  # what the first chunk's bytes read
        self.dec = ByteAttnBlock(c.d_byte, c.heads, c.window)
        self.out_n = nn.RMSNorm(c.d_byte)
        # SimSiam heads (training only): projector on both sides, predictor on the online side only
        self.proj = nn.Sequential(nn.RMSNorm(c.d_main), lin(c.d_main, c.d_proj), nn.SiLU(), lin(c.d_proj, c.d_proj))
        self.pred = nn.Sequential(lin(c.d_proj, c.d_pred), nn.SiLU(), lin(c.d_pred, c.d_proj))

    def encode(self, x: torch.Tensor, byte_valid: torch.Tensor | None = None) -> dict:
        """x (B, T) bytes -> encoder states, routing, chunk ids, main outputs z (B, M, d_main), chunk mask."""
        B, T = x.shape
        e = self.embed(x)
        h = self.enc(e)
        p, b = self.router.route(h.float())
        b = cap_patches(b, self.c.max_chunk)
        if byte_valid is not None:
            b = b & byte_valid
        b[:, 0] = True
        cid = b.long().cumsum(1) - 1
        n = b.sum(1)
        M = int(n.max())
        t = torch.arange(T, device=x.device).expand(B, T)
        start = torch.where(b, t, torch.zeros_like(t)).cummax(1).values
        pos = t - start  # < max_chunk
        L = int(pos.max()) + 1
        bv = byte_valid if byte_valid is not None else torch.ones_like(b)
        # scatter bytes into (B, M, L, d) chunk slots
        flat = (torch.arange(B, device=x.device)[:, None] * M + cid) * L + pos
        src = (h + e).reshape(B * T, -1)
        slots = src.new_zeros(B * M * L, src.shape[-1]).index_copy(0, flat.reshape(-1), src)
        mask = torch.zeros(B * M * L, dtype=torch.bool, device=x.device).index_copy(0, flat.reshape(-1), bv.reshape(-1))
        mask = mask.view(B * M, L)
        mask[:, 0] = True  # padding chunks (and their dummy byte) are dropped by cmask below
        cv = self.chunk(slots.view(B * M, L, -1), mask).view(B, M, -1)
        # router gradient from the byte loss: chunk inputs scaled by the start byte's STE confidence
        pc = p.new_zeros(B, M + 1).scatter(1, torch.where(b, cid, torch.full_like(cid, M)), p)[:, :M]
        cv = cv * (pc + (1 - pc).detach())[..., None].to(cv.dtype)
        cmask = torch.arange(M, device=x.device)[None] < n[:, None]
        if byte_valid is not None:  # a chunk is real if its start byte is
            st = torch.zeros(B, M + 1, dtype=torch.bool, device=x.device).scatter(1, torch.where(b, cid, torch.full_like(cid, M)), bv)[:, :M]
            cmask = cmask & st
        z, _ = _run(self.main, self.up(self.up_n(cv)), None)
        return dict(e=e, h=h, p=p, b=b, cid=cid, n=n, start=start, z=z, cmask=cmask)

    def decode(self, enc: dict) -> torch.Tensor:
        z, cid, p, b, h = enc["z"], enc["cid"], enc["p"], enc["b"], enc["h"]
        B, M, _ = z.shape
        zprev = torch.cat([self.start.expand(B, 1, -1), z[:, :-1]], 1)  # chunk c reads chunk c-1
        y = self.down(self.down_n(zprev)).gather(1, cid[..., None].expand(-1, -1, h.shape[-1]))
        conf = torch.where(b, p, 1 - p)
        y = y * (conf + (1 - conf).detach())[..., None].to(y.dtype)
        u = self.dec(h + y)
        return self.out_n(u) @ self.embed.weight.T

    def byte_loss(self, x: torch.Tensor) -> tuple[torch.Tensor, dict]:
        enc = self.encode(x[:, :-1])
        logits = self.decode(enc)
        ce = F.cross_entropy(logits.reshape(-1, 256).float(), x[:, 1:].reshape(-1))
        return ce, enc

    @torch.no_grad()
    def target_embed(self, ys: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
        """Y alone: own byte attention, own routing, fresh GDN state; mean over its chunks of projector(z)."""
        bv = torch.arange(ys.shape[1], device=ys.device)[None] < lens[:, None]
        enc = self.encode(ys, bv)
        e = self.proj(enc["z"])
        m = enc["cmask"].float()[..., None]
        return (e * m).sum(1) / m.sum(1)


def sample_xy(x: torch.Tensor, enc: dict, k: int, y_chunks: int, gen: torch.Generator):
    """K anchor chunks per row whose next y_chunks chunks end inside the window -> anchor (row, chunk) and the Y bytes."""
    b, n = enc["b"], enc["n"]
    B, T = b.shape
    M = enc["z"].shape[1]
    t = torch.arange(T).expand(B, T)
    starts = torch.full((B, M + 1), T, dtype=torch.long).scatter(1, torch.where(b, enc["cid"], torch.full_like(t, M)), t)
    starts[:, M] = T
    starts = torch.where(torch.arange(M + 1)[None] < n[:, None], starts, torch.full_like(starts, T))
    rows, cols = [], []
    for r in range(B):
        last = int(n[r]) - 1 - y_chunks  # chunk i + y_chunks + 1 must exist so Y is complete
        if last < 0:
            continue
        idx = torch.randperm(last, generator=gen)[:k] if last > k else torch.arange(last)
        rows += [r] * len(idx)
        cols += idx.tolist()
    rows, cols = torch.tensor(rows), torch.tensor(cols)
    s0, s1 = starts[rows, cols + 1], starts[rows, cols + 1 + y_chunks]
    lens = s1 - s0
    Ly = int(lens.max())
    ys = torch.zeros(len(rows), Ly, dtype=torch.long)
    for i in range(len(rows)):  # small: K * B rows of <= y_chunks * max_chunk bytes
        ys[i, : lens[i]] = x[rows[i], s0[i] : s1[i]]
    return rows, cols, ys, lens


def corpus_file(split: str) -> str:
    """lilbits.corpus's cached fineweb_edu split (~100 MB train / ~5 MB test), downloaded on first use."""
    from lilbits.corpus import cache_dir, split_text

    split_text(split, "fineweb_edu")
    return str(cache_dir() / f"fineweb_edu_{split}.txt")


def batches(data: np.ndarray, bs: int, T: int, gen: np.random.Generator):
    while True:
        i = gen.integers(0, len(data) - T - 1, bs)
        yield torch.from_numpy(np.stack([data[j : j + T + 1] for j in i]).astype(np.int64))


@torch.no_grad()
def evaluate(model: SimSiamHNet, test: np.ndarray, rows: int, T: int) -> dict:
    model.eval()
    step = (len(test) - T - 1) // rows
    x = torch.from_numpy(np.stack([test[i * step : i * step + T + 1] for i in range(rows)]).astype(np.int64))
    tot, bpc = 0.0, []
    for i in range(0, rows, 16):
        ce, enc = model.byte_loss(x[i : i + 16])
        tot += ce.item() * len(x[i : i + 16])
        bpc.append((enc["b"].numel() / enc["b"].sum()).item())
    model.train()
    return {"test_bpb": tot / rows / math.log(2), "test_bytes_per_chunk": float(np.mean(bpc))}


def parse(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="", help="text file; default: lilbits.corpus fineweb_edu train split")
    ap.add_argument("--test", default="", help="text file; default: lilbits.corpus fineweb_edu test split")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--jepa", type=float, default=0.3, help="weight of the SimSiam cosine loss (0 = byte loss only)")
    ap.add_argument("--var", type=float, default=0.1, help="weight of the variance hinge on online embeddings")
    ap.add_argument("--cov", type=float, default=0.0, help="weight of the VICReg covariance (off-diagonal) term")
    ap.add_argument("--mean", type=float, default=0.0, help="weight of the L2 penalty on the uncentered batch mean")
    ap.add_argument("--k", type=int, default=8, help="anchor chunks per row")
    ap.add_argument("--y-chunks", type=int, default=1)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-rows", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="")
    return ap.parse_args(argv)


def train(a: argparse.Namespace, report=None) -> dict:
    """Train one model; report(step, eval_dict) is called after every eval (an Optuna pruning hook may raise)."""
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    c = Cfg()
    model = SimSiamHNet(c)
    n_par = sum(p.numel() for p in model.parameters())
    n_deploy = n_par - sum(p.numel() for m in (model.proj, model.pred) for p in m.parameters())
    print(f"params {n_par:,} (deployed, without projector/predictor: {n_deploy:,})", flush=True)
    train, test = (np.memmap(path or corpus_file(split), dtype=np.uint8, mode="r")
                   for path, split in ((a.train, "train"), (a.test, "test")))
    it = batches(train, a.bs, a.seq, np.random.default_rng(a.seed))
    gen = torch.Generator().manual_seed(a.seed)
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and "embed" not in n]
    other = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and "embed" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": other, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))
    sched = lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps))
    log, t0 = [], time.time()
    for step in range(a.steps + 1):
        if step % a.eval_every == 0 or step == a.steps:
            ev = evaluate(model, test, a.eval_rows, a.seq)
            ev.update(step=step, wall=time.time() - t0)
            print("EVAL", json.dumps(ev), flush=True)
            log.append(ev)
            if report is not None:
                report(step, ev, log)
        if step == a.steps:
            break
        for g in opt.param_groups:
            g["lr"] = a.lr * sched(step)
        x = next(it)
        ce, enc = model.byte_loss(x)
        r = DynamicChunker.ratio_loss(enc["p"], enc["b"], c.target_ratio)
        loss = ce + c.ratio_weight * (r - r.detach())
        rec = {"step": step, "ce_bpb": ce.item() / math.log(2), "ratio": r.item(),
               "bytes_per_chunk": (enc["b"].numel() / enc["b"].sum()).item()}
        reg = a.jepa > 0 or a.var > 0 or a.cov > 0 or a.mean > 0  # each term is switched on by its own weight
        if reg or step % a.log_every == 0:  # with every weight 0 the target pass only runs for monitoring
            rows, cols, ys, lens = sample_xy(x[:, :-1], enc, a.k, a.y_chunks, gen)
            online = model.proj(enc["z"][rows, cols])  # (N, d_proj), has seen bytes < start of Y
            pred = model.pred(online)
            model.eval()  # deterministic target (no dropout here, but kept so dropout can be added safely)
            tgt = model.target_embed(ys, lens)
            model.train()
            cos = F.cosine_similarity(pred, tgt, dim=-1)
            jl = (1 - cos).mean()
            on = F.normalize(online.float(), dim=-1) * math.sqrt(online.shape[1])  # scale-free: 1.0 = isotropic
            vl = F.relu(1 - (on.var(0) + 1e-4).sqrt()).mean()
            oc = on - on.mean(0)
            cov = oc.T @ oc / (len(oc) - 1)
            cl = (cov.pow(2).sum() - cov.diagonal().pow(2).sum()) / cov.shape[0]  # VICReg decorrelation
            ml = F.normalize(online.float(), dim=-1).mean(0).pow(2).sum()  # ||batch mean of unit embeddings||^2
            if reg:  # the regularizers act on the online side only: the target side has no gradient
                loss = loss + a.jepa * jl + a.var * vl + a.cov * cl + a.mean * ml
            if step % a.log_every == 0:
                tn = F.normalize(tgt.float(), dim=-1)
                rec.update(jepa=jl.item(), cos=cos.mean().item(), var_hinge=vl.item(), cov=cl.item(), online_mean_sq=ml.item(),
                           tgt_mean_sq=tn.mean(0).pow(2).sum().item(),
                           tgt_std=tn.std(0).mean().item() * math.sqrt(tn.shape[1]),  # 1.0 = spread, 0 = collapsed
                           tgt_rank=eff_rank(tgt), online_rank=eff_rank(online.detach()),
                           tgt_rank_norm=eff_rank(tn), online_rank_norm=eff_rank(F.normalize(online.detach().float(), dim=-1)),
                           tgt_pairwise_cos=(tn @ tn.T).mean().item(), n_anchor=len(rows))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % a.log_every == 0:
            rec.update(grad_norm=gn.item(), wall=time.time() - t0)
            print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
            log.append(rec)
    out = {"cfg": asdict(c), "args": vars(a), "params": n_par, "deployed_params": n_deploy, "log": log}
    if a.out:
        torch.save(model.state_dict(), a.out.rsplit(".", 1)[0] + ".pt")
        with open(a.out, "w") as f:
            json.dump(out, f)
    return out


if __name__ == "__main__":
    train(parse())
