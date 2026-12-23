"""XLS-R features of the development clips through the simulated telephone line (for selection and thresholds)."""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import Wav2Vec2Model

from src.dataset import AudioDataset
from xlsr_extract import LAYERS, sets

if __name__ == "__main__":
    out = Path(sys.argv[1]) / "dev_tel.npz"
    config, all_sets = sets(0)
    records = all_sets["dev"][0]
    model = Wav2Vec2Model.from_pretrained(os.environ.get("XLSR_DIR", "facebook/wav2vec2-xls-r-300m")).cuda().eval().half()
    data = AudioDataset.from_config(records, config, condition="full_telephony", include_features=False)
    loader = DataLoader(data, batch_size=32, num_workers=3, prefetch_factor=2, pin_memory=True)
    pooled, start = [], time.time()
    with torch.inference_mode():
        for batch in loader:
            x = batch["waveform"].cuda().float()
            x = (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-7)
            hidden = model(x.half(), output_hidden_states=True).hidden_states
            pooled.append(torch.stack([hidden[i].float().mean(1) for i in LAYERS], 1).half().cpu())
    features = torch.cat(pooled).numpy()
    np.savez(out, X=features, y=np.array([r.label for r in records]), ids=np.array([r.utterance_id for r in records]),
             split=np.array([r.split for r in records]), attack=np.array([r.attack_id for r in records]),
             spk=np.array([r.speaker_id for r in records]))
    print(out, features.shape, f"{time.time() - start:.0f} s")
