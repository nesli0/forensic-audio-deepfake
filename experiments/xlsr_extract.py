"""Mean-pooled hidden states of frozen XLS-R 300M for every set we evaluate."""
import sys, os, glob, time
sys.path.insert(0, os.getcwd())
import numpy as np, torch
from pathlib import Path
from torch.utils.data import DataLoader
from transformers import Wav2Vec2Model
from src.dataset import *
from src.features import load_config
LAYERS = [2, 4, 6, 8, 10, 12, 14, 16, 20, 24]
def sets(limit):
    c = load_config("config_modern.yaml"); seed = c["seed"]; rng = np.random.default_rng(seed)
    asv = load_asvspoof_manifests(c["dataset"]["root"]); itw = split_in_the_wild(load_in_the_wild_manifest(c["dataset"]["in_the_wild_root"]), seed)
    ml = split_mlaad(load_mlaad_manifest(c["dataset"]["mlaad_root"]), seed, drop_heldout_narrators=True)
    pick = lambda r, n: tuple(r[i] for i in sorted(rng.choice(len(r), n, replace=False)))
    ev = pick(asv["eval"], 8000); it_tel = pick(itw["test"], 4000)
    own = [AudioRecord(Path(p).name, "efe", "-", Path(p), int("/fake/" in p.replace("\\", "/")), "custom_phone") for p in sorted(glob.glob("data/custom_phone/*/*"))]
    own += [AudioRecord(Path(p).name, "tts", "zira", Path(p), 1, "custom_phone") for p in glob.glob(os.environ.get("TTS_DIR", "data/tts") + "/*.wav")]
    S = {"asv_train": (asv["train"], "clean"), "itw_train": (itw["train"], "clean"), "mlaad_train": (ml["train"], "clean"),
         "dev": ((*mixed_dev_records(asv["dev"], itw["dev"], seed), *ml["dev"]), "clean"),
         "asv_eval": (ev, "clean"), "asv_eval_tel": (ev, "full_telephony"), "itw_test": (itw["test"], "clean"), "itw_test_tel": (it_tel, "full_telephony"),
         "mlaad_test": (ml["test"], "clean"), "mlaad_test_de": (ml["test_de"], "clean"), "own": (tuple(own), "clean"), "own_tel": (tuple(own), "full_telephony")}
    return c, {k: (r[:limit] if limit else r, cond) for k, (r, cond) in S.items()}
if __name__ == "__main__":
    out, limit, workers = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); out.mkdir(exist_ok=True)
    c, S = sets(limit); dev = torch.device("cuda")
    m = Wav2Vec2Model.from_pretrained(os.environ.get("XLSR_DIR", "facebook/wav2vec2-xls-r-300m")).to(dev).eval().half()
    for name, (recs, cond) in S.items():
        f = out / f"{name}.npz"
        if f.exists() and not limit: print("var", name); continue
        data = AudioDataset.from_config(recs, c, condition=cond, include_features=False)
        L = DataLoader(data, batch_size=32, num_workers=workers, prefetch_factor=2 if workers else None, pin_memory=True)
        H = []; t = time.time()
        with torch.inference_mode():
            for b in L:
                x = b["waveform"].to(dev).float(); x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-7)
                hs = m(x.half(), output_hidden_states=True).hidden_states
                H.append(torch.stack([hs[i].float().mean(1) for i in LAYERS], 1).half().cpu())
        H = torch.cat(H).numpy()
        np.savez(f, X=H, y=np.array([r.label for r in recs]), ids=np.array([r.utterance_id for r in recs]), split=np.array([r.split for r in recs]), attack=np.array([r.attack_id for r in recs]), spk=np.array([r.speaker_id for r in recs]))
        print(name, len(recs), H.shape, "%.0f s" % (time.time() - t), flush=True)
