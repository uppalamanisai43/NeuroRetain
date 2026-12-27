"""Recompute the V4 endpoint metrics from the archived prediction pairs."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent / "Phase11H"


def verify():
    with (ROOT / "Results/final_results.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    seen = set()
    scores = {}
    for row in rows:
        method, seed, strategy = (row[k] for k in ("Algorithm", "Seed", "Strategy"))
        name = f"{method}_seed{seed}_{strategy}"
        if name in seen:
            raise ValueError(f"Duplicate result {name}")
        seen.add(name)
        with np.load(ROOT / "Predictions" / (name + ".npz"), allow_pickle=False) as data:
            y, p = (data[k].astype(int) for k in ("labels", "predictions"))
        if y.shape != (10000,) or p.shape != y.shape or not (
            ((y >= 0) & (y < 100) & (p >= 0) & (p < 100)).all()
        ):
            raise ValueError(f"Invalid prediction data for {name}")
        matrix = np.bincount(100 * y + p, minlength=10000).reshape(100, 100)
        np.testing.assert_array_equal(matrix.sum(axis=1), np.full(100, 100))
        np.testing.assert_array_equal(matrix, np.load(ROOT / "Confusion_Matrices" / (name + ".npy")))
        correct = y == p
        metrics = dict(
            Accuracy=100 * correct.mean(),
            Macro_F1=np.mean(200 * matrix.diagonal() / (100 + matrix.sum(axis=0))),
            Old_Task_Accuracy=100 * correct[y < 90].mean(),
            Latest_Task_Accuracy=100 * correct[y >= 90].mean(),
            Latest_Prediction_Rate=100 * (p >= 90).mean(),
            Old_To_Latest_Error=100 * (p[y < 90] >= 90).mean(),
        )
        for key, value in metrics.items():
            np.testing.assert_allclose(value, float(row[key]), atol=1e-7, err_msg=name + " " + key)
        scores.setdefault((method, strategy), {})[seed] = metrics["Accuracy"]
    expected = {(m, s) for m in ("AFAMR_Dynamic", "Uniform_Dynamic") for s in ("Original", "Combined")}
    if set(scores) != expected or any(set(v) != set("2027 3031 4051 5059 6073".split()) for v in scores.values()):
        raise ValueError("Missing or unexpected seed, method or strategy")
    for key, values in sorted(scores.items()):
        print(*key, f"{np.mean(list(values.values())):.3f}%")
    print(f"Verified {len(seen)} evaluations.")


if __name__ == "__main__":
    verify()
