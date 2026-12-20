"""CPU return adapter for the two external arms at b4e75fd. No model execution."""
import argparse
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

from experiments.tf_saci import external_s1_stats as stats


def score_as_receipt(*args, **kwargs):
    # tr.describe reads JSON-style string keys. Keep the original records and draws.
    point, draws, clients = original_score(*args, **kwargs)
    rows = point["mixed_by_class"]
    if set(rows) != set(range(10)):
        raise ValueError("Expected ten integer class keys from the frozen scorer")
    normalized = {str(k): rows[k] for k in range(10)}
    if any(normalized[str(k)] is not rows[k] for k in range(10)):
        raise ValueError("Mixed value changed")
    return dict(point, mixed_by_class=normalized), draws, clients


original_score = stats.score
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=stats.ARMS, required=True)
    for key in ("workspace", "storage", "folder", "dest"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    stats.score = score_as_receipt
    try:
        stats.run(**vars(args))
    finally:
        stats.score = original_score
