"""Can GRPO start from the pretrained model (no SFT)? pass@1 / pass@16 on L0-L1 direct answers with a one-shot prompt
(one solved train problem of the same task, then the test question), sampling at temperature 1 in torch."""
import importlib.util, json, sys, random
import torch
sys.argv = ["x"]
spec = importlib.util.spec_from_file_location("ex22", "examples/22_agent_pipeline.py"); ex22 = importlib.util.module_from_spec(spec); spec.loader.exec_module(ex22)
W = ex22.W
dev = "cuda"

model, ck, cfg = ex22.load_think("runs/sweep10m/pool_e2d2.pt", False)
model = model.to(dev).eval()
rng = random.Random(0)
shots = {t: [p for p in W.problems("train", 0, 50, block=1) if p.task == t] for t in ("knights_knaves", "circuit_logic", "mini_sudoku", "course_schedule")}
K, max_new = 16, 120
out = {}
for lv in (0, 1):
    for task in shots:
        ps = [p for p in W.test_set(lv, 25) if p.task == task]
        hits1 = hits16 = fmt = 0
        for p in ps:
            ex = rng.choice(shots[task])
            pre = (W.USER + ex.question + W.END + W.ASSISTANT + ex.answer + W.END + W.USER + p.question + W.END + W.ASSISTANT).encode()
            x = torch.tensor([list(pre)] * K, device=dev)
            gen = [bytearray() for _ in range(K)]
            done = [False] * K
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for _ in range(max_new):
                    lg = model(x)[0][:, -1].float()
                    nxt = torch.multinomial(lg.softmax(-1), 1)
                    x = torch.cat([x, nxt], 1)
                    for r, c in enumerate(nxt[:, 0].tolist()):
                        if not done[r]:
                            if c == ord(W.END):
                                done[r] = True
                            else:
                                gen[r].append(c)
                    if all(done):
                        break
            ok = [d and W.score(p, g.decode("utf-8", "replace")) >= 1.0 for g, d in zip(gen, done)]
            hits1 += ok[0]; hits16 += any(ok); fmt += sum(done) / K
        out[f"{task}/L{lv}"] = {"pass@1": hits1 / len(ps), "pass@16": hits16 / len(ps), "ended": round(fmt / len(ps), 2)}
        print(task, lv, out[f"{task}/L{lv}"], "e.g.", repr(gen[0][:60].decode("utf-8", "replace")), flush=True)
json.dump(out, open("runs/grpo_zero/pass_at_k.json", "w"), indent=1)
