"""Logistic regression on frozen XLS-R layers; layer, C and threshold chosen on dev only."""
import sys, os, numpy as np
sys.path.insert(0, os.getcwd())
from collections import defaultdict
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from src.evaluate import summarize_scores
D = sys.argv[1]; LAYERS = [2, 4, 6, 8, 10, 12, 14, 16, 20, 24]
ld = lambda n: dict(np.load(f"{D}/{n}.npz", allow_pickle=False))
SUF = [s for s in os.environ.get("TRAIN", "").split(",") if s]
tr = [ld(n + ("_" + s if s else "")) for s in (SUF or [""]) for n in ("asv_train", "itw_train", "mlaad_train")]
X = np.concatenate([t["X"] for t in tr]).astype(np.float32); y = np.concatenate([t["y"] for t in tr])
src = np.concatenate([np.full(len(t["y"]), i % 3) for i, t in enumerate(tr)]); cell = src * 2 + y
w = np.array([1 / (6 * (cell == k).sum()) for k in cell]) * len(cell)
dv = ld("dev"); best = None
for li, L in enumerate(LAYERS):
    sc = StandardScaler().fit(X[:, li])
    for C in (0.01, 0.1):
        clf = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X[:, li]), y, sample_weight=w)
        e = summarize_scores(dv["y"], clf.decision_function(sc.transform(dv["X"][:, li].astype(np.float32))))
        print("katman %2d C %.2f dev EER %.2f" % (L, C, e["eer_percent"]), flush=True)
        if best is None or e["eer_percent"] < best[0]: best = (e["eer_percent"], li, C, sc, clf, e["threshold_clean"])
_, li, C, sc, clf, t = best; print("\nSECILEN katman %d C %.2f dev EER %.2f esik %.2f" % (LAYERS[li], C, best[0], t))
f = lambda d: clf.decision_function(sc.transform(d["X"][:, li].astype(np.float32)))
for n in ("asv_eval", "asv_eval_tel", "itw_test", "itw_test_tel", "mlaad_test", "mlaad_test_de"):
    d = ld(n); s = f(d); q = summarize_scores(d["y"], s, t)
    print("%-14s %5d EER %5.1f | gercege sahte %5.1f | kacan sahte %5.1f" % (n, len(s), q["eer_percent"], 100 * q["far_at_clean"], 100 * q["miss_at_clean"]))
    if n.startswith("mlaad"):
        g = defaultdict(list); [g[a].append(v >= t) for a, v, l in zip(d["attack"], s, d["y"]) if l]; print("   yakalama %", {k: round(100 * np.mean(v)) for k, v in g.items()})
for n in ("own", "own_tel"):
    d = ld(n); print(n, [("%s %.1f %s" % (i[-22:], v, "SAHTE" if v >= t else "gercek")) for i, v in zip(d["ids"], f(d))])
np.savez(f"{D}/chosen_{os.environ.get('TRAIN') or 'clean'}.npz".replace(",", "_"), layer=LAYERS[li], C=C, threshold=t, mean=sc.mean_, scale=sc.scale_, coef=clf.coef_, intercept=clf.intercept_)
