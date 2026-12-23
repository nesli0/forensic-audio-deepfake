"""Compare classifier heads on frozen XLS-R features.

Rule, fixed before any test score was computed: the head with the lowest mean EER over six development cells
(ASVspoof, In-the-Wild, MLAAD; each clean and through the simulated telephone line) wins. The threshold is the
equal-error point of the pooled development scores with the six cells weighted equally. Test sets are scored
only by --test, for the head saved by the selection run and for the earlier XLS-R-B head.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.getcwd())
from src.xlsr import LAYERS, Head, load_heads

CORPORA = ("asv_train", "itw_train", "mlaad_train")
DEV_PARTS = ("dev", "itw_dev", "mlaad_dev")
TESTS = ("asv_eval", "asv_eval_tel", "itw_test", "itw_test_tel", "mlaad_test", "mlaad_test_de")
RECIPES = {"aug": ("_aug1", "_aug2"), "clean+aug": ("", "_aug1", "_aug2")}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def eer(y, s):
    """Interpolation-free EER in percent: the smallest achievable max(FAR, miss) midpoint."""
    order = np.argsort(-s, kind="stable")
    y, s = y[order], s[order]
    last = np.r_[s[1:] != s[:-1], True]
    far = np.r_[0, np.cumsum(y == 0)[last] / (y == 0).sum()]
    miss = np.r_[1, 1 - np.cumsum(y == 1)[last] / (y == 1).sum()]
    i = np.argmin(np.abs(far - miss))
    return float(50 * (far[i] + miss[i]))


def score(head, X, batch=8192):
    head.eval()
    with torch.inference_mode():
        return torch.cat([head(X[i:i + batch].to(DEVICE)) for i in range(0, len(X), batch)]).cpu().numpy().astype(np.float64)


def load_train(D, recipe):
    parts, y, cell = [], [], []
    for suffix in RECIPES[recipe]:
        for k, name in enumerate(CORPORA):
            with np.load(D / f"{name}{suffix}.npz") as d:
                parts.append(torch.from_numpy(d["X"]).to(DEVICE))
                y.append(d["y"])
                cell.append(k * 2 + d["y"])
    y, cell = np.concatenate(y), np.concatenate(cell)
    w = 1 / np.bincount(cell)[cell]
    return torch.cat(parts), torch.tensor(y, device=DEVICE).float(), torch.tensor(w / w.mean(), device=DEVICE).float()


def fit_linear(X, y, w, mean, scale, layer, C):
    """Weighted logistic regression with the scikit-learn objective, solved by L-BFGS on the GPU."""
    head = Head(mean[[layer]], scale[[layer]], [layer]).to(DEVICE)
    z = (X[:, layer].float() - mean[layer]) / scale[layer]
    opt = torch.optim.LBFGS(head.parameters(), max_iter=300, history_size=20, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-7, tolerance_change=1e-10)

    def closure():
        opt.zero_grad()
        logits = z @ head.weight[0] + head.bias[0]
        loss = (nn.functional.binary_cross_entropy_with_logits(logits, y, weight=w, reduction="mean")
                + 0.5 * head.weight.square().sum() / (C * len(y)))
        loss.backward()
        return loss

    opt.step(closure)
    return head


def fit_mlp(X, y, w, mean, scale, hidden, seed, epochs=8, batch=512):
    torch.manual_seed(seed)
    head = Head(mean, scale, range(len(LAYERS)), hidden).to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    steps = epochs * (len(y) // batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        i = torch.multinomial(w, batch, replacement=True)
        head.train()
        loss = nn.functional.binary_cross_entropy_with_logits(head(X[i]), y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return head


def dev_cells(D):
    cells = {}
    for cond, name in (("clean", "dev"), ("tel", "dev_tel")):
        with np.load(D / f"{name}.npz") as d:
            X, y, split, spk = torch.from_numpy(d["X"]), d["y"], d["split"], d["spk"]
        for part in DEV_PARTS:
            m = split == part
            cells[f"{part}:{cond}"] = (X[torch.from_numpy(m)], y[m], spk[m])
    return cells


def balanced_threshold(scores):
    """Equal-error threshold with every dev cell and class weighted equally."""
    s = np.concatenate([v for v, _ in scores.values()])
    y = np.concatenate([l for _, l in scores.values()])
    w = np.concatenate([np.where(l == 1, 1 / (l == 1).sum(), 1 / (l == 0).sum()) for _, l in scores.values()])
    order = np.argsort(s)
    s, y, w = s[order], y[order], w[order]
    miss = np.cumsum(w * (y == 1)) / (w * (y == 1)).sum()
    far = 1 - np.cumsum(w * (y == 0)) / (w * (y == 0)).sum()
    i = np.argmin(np.abs(miss - far))
    return float((s[i] + s[min(i + 1, len(s) - 1)]) / 2)


def old_head(D):
    z = np.load(D / "chosen_aug1_aug2.npz")
    layer = LAYERS.index(int(z["layer"]))
    head = Head(torch.tensor(z["mean"][None]).float(), torch.tensor(z["scale"][None]).float(), [layer])
    head.weight.data = torch.tensor(z["coef"]).float()
    head.bias.data = torch.tensor(z["intercept"]).float()
    return head.to(DEVICE), float(z["threshold"])


def evaluate_dev(heads, cells):
    scores = {k: (np.mean([score(h, X) for h in heads], 0), y) for k, (X, y, _) in cells.items()}
    e = {k: eer(y, s) for k, (s, y) in scores.items()}
    return float(np.mean(list(e.values()))), e, scores


def select(D, out):
    cells = dev_cells(D)
    rows = {}
    base = evaluate_dev([old_head(D)[0]], cells)
    print("XLS-R-B (old)", f"{base[0]:.2f}", {k: round(v, 1) for k, v in base[1].items()}, flush=True)
    best = None
    for recipe in RECIPES:
        X, y, w = load_train(D, recipe)
        mean = torch.stack([X[:, j].float().mean(0) for j in range(len(LAYERS))])
        scale = torch.stack([X[:, j].float().std(0, unbiased=False) for j in range(len(LAYERS))]).clamp_min(1e-6)
        candidates, linear = {}, {}
        for C in (1e-4, 1e-3, 1e-2, 1e-1):
            for j, L in enumerate(LAYERS):
                linear[C, j] = fit_linear(X, y, w, mean, scale, j, C)
                candidates[f"{recipe} linear layer {L} C={C}"] = [linear[C, j]]
            for name, js in (("fusion 10-24", range(4, 10)), ("fusion all", range(10))):
                candidates[f"{recipe} linear {name} C={C}"] = [linear[C, j] for j in js]
        for hidden in (128, 512):
            candidates[f"{recipe} mlp {hidden} x3"] = [fit_mlp(X, y, w, mean, scale, hidden, s) for s in range(3)]
        for name, heads in candidates.items():
            m, e, scores = evaluate_dev(heads, cells)
            rows[name] = {"mean_dev_eer": m, "cells": e}
            if best is None or m < best[0]:
                best = (m, name, heads, balanced_threshold(scores), e)
        del X
        torch.cuda.empty_cache()
    for name, r in sorted(rows.items(), key=lambda kv: kv[1]["mean_dev_eer"])[:12]:
        print(f"{r['mean_dev_eer']:6.2f}  {name:42s}", {k: round(v, 1) for k, v in r["cells"].items()})
    m, name, heads, t, e = best
    print("SELECTED", name, f"{m:.2f}", "threshold", round(t, 3))
    torch.save({"name": name, "threshold": t, "dev": e, "layers": list(LAYERS),
                "heads": [{"layers": h.layers, "hidden": h.hidden, "state": {k: v.cpu() for k, v in h.state_dict().items()}} for h in heads]}, out)
    json.dump({"old": {"mean_dev_eer": base[0], "cells": base[1]}, "candidates": rows, "selected": name}, open(str(out) + ".json", "w"), indent=1)


def test(D, path):
    a, heads = load_heads(path, DEVICE)
    old, old_t = old_head(D)
    rng = np.random.default_rng(2026)
    print("selected:", a["name"])
    result = {}
    for n in TESTS:
        with np.load(D / f"{n}.npz") as d:
            X, y, spk = torch.from_numpy(d["X"]), d["y"], d["spk"]
        new_s, old_s = np.mean([score(h, X) for h in heads], 0), score(old, X)
        groups = [np.flatnonzero(spk == p) for p in np.unique(spk)]
        diffs = []
        for _ in range(500):
            i = np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))])
            if 0 < y[i].sum() < len(i):
                diffs.append(eer(y[i], old_s[i]) - eer(y[i], new_s[i]))
        row = {}
        for k, s, t in (("old", old_s, old_t), ("new", new_s, a["threshold"])):
            row[k] = {"eer": eer(y, s), "far": 100 * np.mean(s[y == 0] >= t), "miss": 100 * np.mean(s[y == 1] < t)}
        row["gain_ci"] = np.percentile(diffs, [2.5, 97.5]).tolist()
        result[n] = row
        print(f"{n:14s} old EER {row['old']['eer']:5.1f} FAR {row['old']['far']:5.1f} miss {row['old']['miss']:5.1f} | new EER "
              f"{row['new']['eer']:5.1f} FAR {row['new']['far']:5.1f} miss {row['new']['miss']:5.1f} | gain 95% CI [{row['gain_ci'][0]:.1f}, {row['gain_ci'][1]:.1f}]", flush=True)
    for n in ("own", "own_tel"):
        with np.load(D / f"{n}.npz") as d:
            X, ids, y = torch.from_numpy(d["X"]), d["ids"], d["y"]
        for i, l, s, o in zip(ids, y, np.mean([score(h, X) for h in heads], 0), score(old, X)):
            print(n, f"{i:32s}", "fake" if l else "real", f"new {s:6.2f} {'FAKE' if s >= a['threshold'] else 'ok'} | old {o:6.2f} {'FAKE' if o >= old_t else 'ok'}")
    json.dump(result, open(str(path) + ".test.json", "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("features", type=Path)
    p.add_argument("artifact", type=Path)
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    test(a.features, a.artifact) if a.test else select(a.features, a.artifact)
