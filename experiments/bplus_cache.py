"""Decode audio once: training sources (up to 8 s) and exactly preprocessed development clips."""
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

from src.dataset import AudioDataset
from src.features import load_audio
from xlsr_extract import sets

LIMIT = 8 * 16000


def source(record):
    x = load_audio(record.path, 16000)
    loud = np.flatnonzero(np.abs(x) > 1e-4)  # same digital-silence rule as WaveformPreprocessor
    if len(loud):
        x = x[loud[0]:loud[-1] + 1]
    start = max(0, (len(x) - LIMIT) // 2)
    x = x[start:start + LIMIT]
    return np.round(x / max(1e-5, np.abs(x).max()) * 32000).astype(np.int16)


def prepared(out, name, records, config, condition, pool):
    data = AudioDataset.from_config(records, config, condition=condition, include_features=False)
    shape = (len(records), data.preprocessor.num_samples)
    waves = np.lib.format.open_memmap(out / f"{name}.tmp.npy", mode="w+", dtype=np.float32, shape=shape)
    for i, item in enumerate(pool.map(data.__getitem__, range(len(records)))):
        waves[i] = item["waveform"].numpy()
    waves.flush()
    del waves
    os.replace(out / f"{name}.tmp.npy", out / f"{name}.npy")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    config, all_sets = sets(0)
    start = time.time()
    with ThreadPoolExecutor(10) as pool:
        if sys.argv[2] == "train":
            lengths = []
            with open(out / "train.tmp", "wb") as f:
                for name in ("asv_train", "itw_train", "mlaad_train"):
                    records = all_sets[name][0]
                    for i in range(0, len(records), 1000):
                        for x in pool.map(source, records[i:i + 1000]):
                            f.write(x.tobytes())
                            lengths.append(len(x))
                    print(name, len(records), f"{time.time() - start:.0f} s", flush=True)
            os.replace(out / "train.tmp", out / "train.i16")
            np.save(out / "train_lengths.npy", np.array(lengths))
        else:
            for name, condition in (item.split(":") for item in sys.argv[2:]):
                records = all_sets[name][0]
                prepared(out, f"{name}_{condition}", records, config, condition, pool)
                print(name, condition, len(records), f"{time.time() - start:.0f} s", flush=True)
