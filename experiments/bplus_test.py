"""Score the selected new Model B once and compare it with the current Model B on the same clips."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from torch.utils.data import DataLoader

from bplus_train import DEV_PARTS, build, dev_eval, scores
from src.dataset import AudioDataset
from src.features import load_config
from src.models import load_cnn_checkpoint
from xlsr_extract import sets
from xlsr_heads import balanced_threshold, eer


def main():
    cache, feats, folder = Path("data/bplus"), Path("data/xlsr_feats"), Path("checkpoints/bplus")
    saved = min((torch.load(p, map_location="cpu", weights_only=True) for p in folder.glob("*.pt")), key=lambda s: s["mean_dev_eer"])
    new = build(saved["name"]).cuda()
    new.load_state_dict(saved["state"])
    mean, cells, raw = dev_eval(new, cache, feats)
    with np.load(feats / "dev.npz") as d:
        y, split = d["y"], d["split"]
    threshold = balanced_threshold({(c, p): (raw[c][split == p], y[split == p]) for c in raw for p in DEV_PARTS})
    print("selected", saved["name"], "epoch", saved["epoch"], f"dev {mean:.2f} threshold {threshold:.2f}", flush=True)

    config = load_config("config_mixed.yaml")
    old, _ = load_cnn_checkpoint(config["paths"]["model_b_checkpoint"], "cuda")
    old_threshold = json.load(open("results/mixed/calibration.json"))["models"]["model_b"]["threshold"]
    _, all_sets = sets(0)
    rng, out = np.random.default_rng(2026), {}
    for name in ("asv_eval", "asv_eval_tel", "itw_test", "itw_test_tel", "mlaad_test", "mlaad_test_de"):
        records, condition = all_sets[name]
        labels, spk = np.array([r.label for r in records]), np.array([r.speaker_id for r in records])
        new_scores = scores(new, np.load(cache / f"{name}_{condition}.npy", mmap_mode="r"))
        data = AudioDataset.from_config(records, config, condition=condition, include_waveform=False)
        with torch.inference_mode():
            old_scores = np.concatenate([old(b["features"].cuda()).cpu().numpy() for b in DataLoader(data, batch_size=64, num_workers=4)]).astype(float)
        groups, gains = [np.flatnonzero(spk == s) for s in np.unique(spk)], []
        for _ in range(500):
            i = np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))])
            if 0 < labels[i].sum() < len(i):
                gains.append(eer(labels[i], old_scores[i]) - eer(labels[i], new_scores[i]))
        row = {k: {"eer": eer(labels, s), "far": 100 * float(np.mean(s[labels == 0] >= t)), "caught": 100 * float(np.mean(s[labels == 1] >= t))}
               for k, s, t in (("old", old_scores, old_threshold), ("new", new_scores, threshold))}
        row["gain_ci"] = np.percentile(gains, [2.5, 97.5]).tolist()
        out[name] = row
        print(f"{name:14s}", {k: ({a: round(b, 1) for a, b in v.items()} if isinstance(v, dict) else [round(x, 1) for x in v]) for k, v in row.items()}, flush=True)
    json.dump({"name": saved["name"], "threshold": threshold, "dev": cells, "test": out}, open(folder / "test_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
