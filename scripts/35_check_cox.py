"""Check convergence of the B1 fits actually selected by validation."""

from src.data.p3 import dataset, indices, transform
from src.models.baselines import fit
import json, warnings
from pathlib import Path
import pandas as pd, numpy as np

rows = []
for L in (3, 12):
    lab, f, _ = dataset(L)
    z = f[[f"R{L}"]]
    for k in range(5):
        folder = Path(f"runs/p3_B1_L{L}_P0_{k}")
        params = json.loads((folder / "meta.json").read_text())["params"]
        tr, te, ti, vi = indices(lab, k, "P0")
        for stage, left, right in [("inner", ti, vi), ("refit", tr, te)]:
            a, b = transform(z.iloc[left], z.iloc[right])
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                pred = fit(1, a, lab.iloc[left], b, params, 42)
            if stage == "refit":
                np.testing.assert_allclose(pred, np.load(folder / "seeds.npy")[0])
            rows.append(
                dict(
                    L=L,
                    fold=k,
                    stage=stage,
                    penalizer=params["penalizer"],
                    warnings=len(caught),
                    messages=" | ".join(str(w.message).splitlines()[0] for w in caught),
                )
            )
df = pd.DataFrame(rows)
df.to_csv("reports/phase3_cox_check.csv", index=False)
print(df[["L", "fold", "stage", "warnings"]].to_string(index=False))
