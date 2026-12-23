"""Out-of-fold XLS-R logits for the training clips: no clip is scored by a teacher fitted on its speaker."""
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from xlsr_heads import CORPORA, DEVICE, LAYERS, eer, fit_linear, score

D, out = Path(sys.argv[1]), Path(sys.argv[2])
X, y, group, cell, copy = [], [], [], [], []
for c, suffix in enumerate(("", "_aug1", "_aug2")):
    for k, name in enumerate(CORPORA):
        with np.load(D / f"{name}{suffix}.npz") as d:
            X.append(torch.from_numpy(d["X"])); y.append(d["y"]); cell.append(k * 2 + d["y"])
            group.append(np.char.add(f"{name}:", d["spk"].astype(str))); copy.append(np.full(len(d["y"]), c))
X, y, group, cell, copy = torch.cat(X), *map(np.concatenate, (y, group, cell, copy))
oof = np.zeros(len(y))
for f, (a, b) in enumerate(GroupKFold(5).split(y, y, group)):
    a = a[copy[a] > 0]  # the selected teacher recipe uses the two augmented copies
    counts = np.bincount(cell[a], minlength=6)
    w = 1 / counts[cell[a]]
    Xa, ya, wa = X[a].to(DEVICE), torch.tensor(y[a], device=DEVICE).float(), torch.tensor(w / w.mean(), device=DEVICE).float()
    mean = torch.stack([Xa[:, j].float().mean(0) for j in range(len(LAYERS))])
    scale = torch.stack([Xa[:, j].float().std(0) for j in range(len(LAYERS))]).clamp_min(1e-6)
    heads = [fit_linear(Xa, ya, wa, mean, scale, j, 0.1) for j in range(len(LAYERS))]
    oof[b] = np.mean([score(h, X[b]) for h in heads], 0)
    print("fold", f, "cells", counts, flush=True)
    del Xa
    torch.cuda.empty_cache()
fit = LogisticRegression().fit(oof[:, None], y, sample_weight=1 / np.bincount(cell)[cell] * len(y))
logit = fit.coef_[0, 0] * oof + fit.intercept_[0]
logit = logit.reshape(3, -1).mean(0)
print("out-of-fold teacher EER per corpus", [round(eer(y[: len(logit)][m], logit[m]), 2) for m in (cell[: len(logit)] // 2 == k for k in range(3))])
np.save(out, logit.astype(np.float32))
