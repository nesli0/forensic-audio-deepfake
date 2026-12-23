"""Mixed CNN B on exactly the clips XLS-R was scored on, so both use the same trials."""
import sys

import numpy as np
import pandas as pd

from xlsr_heads import eer

D = sys.argv[1]
for name, csv in (("asv_eval", "clean"), ("asv_eval_tel", "full_telephony"), ("itw_test", "in_the_wild"), ("itw_test_tel", "in_the_wild_telephony")):
    with np.load(f"{D}/{name}.npz") as d:
        ids, y = d["ids"], d["y"]
    table = pd.read_csv(f"results/mixed/scores/{csv}.csv", dtype={"utterance_id": str}).set_index("utterance_id")
    rows = table.loc[ids]
    assert len(rows) == len(ids) and (rows["label"].to_numpy() == y).all()
    print(f"{name:14s} n={len(ids):5d} mixed CNN B EER {eer(y, rows['model_b'].to_numpy()):.1f}")
