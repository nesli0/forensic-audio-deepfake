"""Score ASVspoof eval with leading and trailing silence removed, as librosa.effects.trim(top_db=40) does (Mueller et al. 2021)."""
import os, numpy as np
import src.dataset as D
_orig = D.load_audio
def trim(w, top_db=40.0, frame=2048, hop=512):
    p = np.pad(w.astype(np.float64), frame // 2, mode="constant")
    n = 1 + (len(p) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(p[idx] ** 2, axis=1))
    db = 20 * np.log10(np.maximum(rms, 1e-10)) - 20 * np.log10(max(rms.max(), 1e-10))
    on = np.flatnonzero(db > -top_db)
    if not len(on): return w[:0]
    return w[on[0] * hop: min(len(w), (on[-1] + 1) * hop)]
def _load_trimmed(path, sample_rate=16000):
    w = _orig(path, sample_rate)
    if os.environ.get("TRIM", "1") == "1":
        t = trim(w)
        if len(t) >= 1600: return np.ascontiguousarray(t, dtype=np.float32)
    return w
D.load_audio = _load_trimmed
class TrimDataset(D.AudioDataset): pass
