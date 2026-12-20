import sys, os, csv, json, time
sys.path.insert(0, os.getcwd()); sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from torch.utils.data import DataLoader
from silence_trim import TrimDataset
from src.dataset import load_asvspoof_manifests
from src.features import load_config
from src.models import MODEL_MODES, load_cnn_checkpoint
from src.baseline import load_baseline, baseline_preprocessor
if __name__ == "__main__":
    out, n = sys.argv[1], int(sys.argv[2])
    c = load_config("config.yaml"); c["training"]["num_workers"] = 4; dev = torch.device("cuda")
    recs = load_asvspoof_manifests(c["dataset"]["root"])["eval"]
    if n: recs = recs[:: len(recs) // n][:n]
    M = {f"{g}_{k}": load_cnn_checkpoint(load_config(f)["paths"][k + "_checkpoint"], dev)[0] for g, f in (("lab", "config.yaml"), ("mixed", "config_mixed.yaml")) for k in MODEL_MODES}
    b = load_baseline(c, "aasist", dev); bp = baseline_preprocessor(c, "aasist")
    data = TrimDataset.from_config(recs, c, include_waveform=False, baseline_preprocessor=bp)
    L = DataLoader(data, batch_size=64, num_workers=4, prefetch_factor=2, pin_memory=True)
    S = {k: [] for k in [*M, "baseline"]}; t = time.time(); done = 0
    with torch.inference_mode():
        for batch in L:
            x = batch["features"].to(dev)
            for k, m in M.items(): S[k].append(m(x).float().cpu())
            S["baseline"] += [b.score(w) for w in batch["baseline_waveform"].split(16)]
            done += len(x)
            if done % 6400 < 64: print(done, "%.0f s" % (time.time() - t), flush=True)
    S = {k: torch.cat(v).numpy() for k, v in S.items()}
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["utterance_id", "label", *S])
        for i, r in enumerate(recs): w.writerow([r.utterance_id, r.label, *[f"{S[k][i]:.6f}" for k in S]])
    print("bitti", time.time() - t)
