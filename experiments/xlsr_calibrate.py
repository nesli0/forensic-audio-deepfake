"""Write calibration.json for the saved XLS-R head from clean and telephone development scores only."""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from sklearn.linear_model import LogisticRegression

from src.forensic_report import file_sha256
from src.xlsr import load_heads
from xlsr_heads import DEVICE, dev_cells, evaluate_dev

features, folder = Path(sys.argv[1]), Path(sys.argv[2])
artifact, heads = load_heads(folder / "head.pt", DEVICE)
_, _, scores = evaluate_dev(heads, dev_cells(features))
s = np.concatenate([v for v, _ in scores.values()])
y = np.concatenate([l for _, l in scores.values()])
w = np.concatenate([np.where(l == 1, 1 / (l == 1).sum(), 1 / (l == 0).sum()) for _, l in scores.values()])
w *= len(w) / w.sum()
t = artifact["threshold"]
fit = LogisticRegression(max_iter=1000).fit(s[:, None], y, sample_weight=w)  # weights make the prior 0.5
far = float(np.average(s[y == 0] >= t, weights=w[y == 0]))
miss = float(np.average(s[y == 1] < t, weights=w[y == 1]))
calibration = {
    "model": {"name": "XLS-R", "checkpoint_version": artifact["name"], "checkpoint_sha256": file_sha256(folder / "head.pt")},
    "threshold": t,
    "calibration_scope": "Clean and simulated telephone development",
    "dev_metrics": {"eer_percent": 50 * (far + miss), "far_at_clean": far, "miss_at_clean": miss},
    "lr_calibration": {"slope": float(fit.coef_[0, 0]), "dev_spoof_prior": 0.5, "log_lr_intercept": float(fit.intercept_[0])},
}
(folder / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")
print(json.dumps(calibration, indent=2))
