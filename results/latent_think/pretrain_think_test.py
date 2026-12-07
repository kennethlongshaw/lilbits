"""Small test: can next-byte pretraining alone teach useful thinking?
Continue the best pretrained model (pool + enc 2 / dec 2) for 300 steps of WikiText + prose at 1-4 KB windows, once with
K in {0, 4, 8} thoughts after the middle patch of every window and once with K = 0 (control, same steps and data).
Then on held-out WikiText windows: bpb of the bytes AFTER the thought point with K = 0 / 4 / 8 thoughts there, and the
decoded thoughts (do they differ from each other, or collapse to one fixed point?)."""
import importlib.util, json, math, sys, time
import torch, torch.nn.functional as F
sys.argv = ["x"]
spec = importlib.util.spec_from_file_location("ex22", "examples/22_agent_pipeline.py"); ex22 = importlib.util.module_from_spec(spec); spec.loader.exec_module(ex22)
dev = "cuda"
d = ex22.stage_data(dev)
steps = 300
out = {}
for name, ks in (("think", (0, 4, 8)), ("ctrl", (0,))):
    model, ck, cfg = ex22.load_think("runs/sweep10m/pool_e2d2.pt", True)
    model = model.to(dev).train()
    hp = {**ex22.S1, **ex22.FAST, "compile": False, "windows": (1024, 2048, 4096), "lr": 1e-3, "optim": "muon_ds",
          "think_pretrain": ks, "seed": 5}
    hp.pop("length_curriculum", None)
    t = time.perf_counter()
    rec = ex22.lm_stage(model, hp, d, steps, 50)
    model.eval(); model.think_k, model.think_frac = 0, None
    # held-out: 2 KB windows of WikiText test; thoughts after the middle patch; loss on the second half
    test = d["wiki_test"]
    L, n = 2048, 48
    g = torch.Generator(device=dev).manual_seed(0)
    ix = torch.randint(0, len(test) - L - 1, (n,), device=dev, generator=g)
    x = test[ix[:, None] + torch.arange(L + 1, device=dev)].long()
    res = {"train_s": round(time.perf_counter() - t)}
    for K in (0, 4, 8):
        model.think_k, model.think_frac = K, 0.5
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            lg, st = model(x[:, :-1])
        ce = F.cross_entropy(lg.float().transpose(1, 2), x[:, 1:], reduction="none")
        res[f"bpb_second_half_K{K}"] = round(ce[:, L // 2 + 64:].mean().item() / math.log(2), 4)
        if K == 8:
            th = st["thoughts"][:4].reshape(-1, st["thoughts"].shape[-1]).float()
            words = model.render(th, max_len=12)
            res["thoughts_row0"] = [w.decode("utf-8", "replace") for w in words[:8]]
            res["thoughts_row1"] = [w.decode("utf-8", "replace") for w in words[8:16]]
            sims = F.cosine_similarity(st["thoughts"][:, 1:].float(), st["thoughts"][:, :-1].float(), dim=-1)
            res["cos_consecutive_thoughts"] = round(sims.mean().item(), 3)
    model.think_k, model.think_frac = 0, None
    out[name] = res
    print(name, json.dumps(res), flush=True)
json.dump(out, open("runs/think_pt_test/result.json", "w"), indent=1)
