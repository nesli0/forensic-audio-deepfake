"""Augmented (model-B recipe) copies of the training sets, two random draws per clip."""
import sys, os, time
sys.path.insert(0, os.getcwd()); sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from pathlib import Path
from torch.utils.data import DataLoader
from transformers import Wav2Vec2Model
from src.dataset import AudioDataset
from xlsr_extract import sets, LAYERS
if __name__ == "__main__":
    out, limit = Path(sys.argv[1]), int(sys.argv[2]); out.mkdir(exist_ok=True)
    c, S = sets(limit); dev = torch.device("cuda")
    m = Wav2Vec2Model.from_pretrained(os.environ.get("XLSR_DIR", "facebook/wav2vec2-xls-r-300m")).to(dev).eval().half()
    for epoch in (1, 2):
        for name in ("asv_train", "itw_train", "mlaad_train"):
            f = out / f"{name}_aug{epoch}.npz"
            if f.exists() and not limit: print("var", f.name); continue
            recs = S[name][0]; data = AudioDataset.from_config(recs, c, condition="augmented", include_features=False); data.set_epoch(epoch)
            L = DataLoader(data, batch_size=32, num_workers=4, prefetch_factor=2, pin_memory=True); H = []; t = time.time()
            with torch.inference_mode():
                for b in L:
                    x = b["waveform"].to(dev).float(); x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-7)
                    hs = m(x.half(), output_hidden_states=True).hidden_states
                    H.append(torch.stack([hs[i].float().mean(1) for i in LAYERS], 1).half().cpu())
            H = torch.cat(H).numpy()
            np.savez(f, X=H, y=np.array([r.label for r in recs]), ids=np.array([r.utterance_id for r in recs]), attack=np.array([r.attack_id for r in recs]), spk=np.array([r.speaker_id for r in recs]))
            print(f.name, H.shape, "%.0f s" % (time.time() - t), flush=True)
