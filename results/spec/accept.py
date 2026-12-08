"""Speculative decoding on the space H-Net, acceptance first (torch, greedy).
Draft = the model itself with a STALE word latent: past the draft start t, no new main step, every drafted byte
reads the zd of the patch holding byte t (only the per-byte encoder / decoder run). Target = true greedy decoding.
Accepted = common prefix of the k drafted bytes and the true greedy bytes; a verify pass yields accepted + 1 bytes."""
import json, math, sys
import torch
from lilbits.models.space_hnet import SpaceHNet, SpaceHNetConfig, _run, boundaries
from lilbits.corpus import CorpusBytes

dev = "cuda"
ck = torch.load(sys.argv[1] if len(sys.argv) > 1 else "runs/10m_muon_fast/s12.pt", weights_only=False, map_location="cpu")
c = ck["cfg"]
m = SpaceHNet(SpaceHNetConfig(**{k: v for k, v in c.items() if k in SpaceHNetConfig.__dataclass_fields__}))
m.load_state_dict(ck["state"]); m = m.to(dev).eval()

@torch.no_grad()
def logits_stale(x, t0):
    """Forward where bytes at positions > t0 read the zd of the patch holding t0 (no main step after t0)."""
    B, T = x.shape
    h, _ = _run(m.encoder, m.embed(x), None)
    b = m.boundaries(x)
    pid = b.long().cumsum(1) - 1
    n = int(pid.max()) + 1
    slot = torch.where(b, pid, torch.full_like(pid, n))
    hb = h.new_zeros(B, n + 1, h.shape[-1]).scatter(1, slot[..., None].expand_as(h), h)[:, :n]
    if m.pool is not None:
        idx = pid[..., None].expand_as(h)
        tot = h.new_zeros(B, n, h.shape[-1]).scatter_add(1, idx, h)
        cnt = h.new_zeros(B, n, 1).scatter_add(1, pid[..., None], torch.ones_like(h[..., :1]))
        hb = hb + m.pool(torch.nn.functional.pad(tot / cnt.clamp_min(1), (0, 0, 1, 0))[:, :n])
    z, _ = _run(m.main, m.up(m.n_up(hb)), None)
    zd = m.down(m.n_down(z))
    ar = torch.arange(T, device=x.device)[None]
    p_t0 = pid[:, t0:t0 + 1]
    pid2 = torch.where(ar > t0, p_t0, pid)
    y = zd.gather(1, pid2[..., None].expand(B, T, zd.shape[-1]))
    y, _ = _run(m.decoder, y + m.residual(h), None)
    return m.norm(y) @ m.embed.weight.t()

@torch.no_grad()
def greedy(x, k, stale):
    t0 = x.shape[1] - 1
    out = []
    for _ in range(k):
        lg = logits_stale(x, t0) if stale else m(x)[0]
        nxt = lg[:, -1].argmax(-1, keepdim=True)
        out.append(nxt); x = torch.cat([x, nxt], 1)
    return torch.cat(out, 1)

data = CorpusBytes("test", source="wikitext103").data
g = torch.Generator().manual_seed(0)
B, L = 256, 512
ix = torch.randint(0, len(data) - L - 64, (B,), generator=g)
x = torch.stack([data[i:i + L] for i in ix.tolist()]).long().to(dev)
res = {}
with torch.autocast("cuda", dtype=torch.bfloat16):
    K = 16
    true = greedy(x, K + 1, stale=False)          # the model's own greedy continuation
    draft = greedy(x, K, stale=True)               # stale-latent self-draft
    match = (draft == true[:, :K]).int()
    run = match.cumprod(1).sum(1).float()          # accepted drafts with k = 16
    for k in (2, 4, 8, 16):
        acc = run.clamp(max=k)
        res[f"k{k}"] = {"mean_accepted": round(acc.mean().item(), 2), "bytes_per_pass": round(acc.mean().item() + 1, 2)}
    # where drafts break: inside the current word vs after a boundary
    seq = torch.cat([x, true], 1)
    bnd = boundaries(seq.cpu(), m.cfg.align, m.cfg.max_patch)[:, L:L + K].to(dev)
    first_bnd = torch.where(bnd.any(1), bnd.float().argmax(1), torch.full((B,), K, device=dev)).float()
    res["first_new_patch_at"] = round(first_bnd.mean().item(), 2)
    res["accepted_beyond_first_boundary"] = round((run > first_bnd).float().mean().item(), 3)
print(json.dumps(res, indent=1))
json.dump(res, open("runs/spec/accept.json", "w"), indent=1)
