"""Freeze development artifacts before fetching any holdout signals."""

import hashlib
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("results/final")
LOCK = OUTPUT / "lock.sha256"


def snapshot():
    paths = [
        ROOT / "docs/FINAL_PROTOCOL.md",
        ROOT / "reference/locked.csv",
        OUTPUT / "locked.csv",
        Path("data/splits.csv"),
        *sorted((ROOT / "src").glob("*.py")),
        Path("data/expanded/full_LR_any.joblib"),
        Path("data/expanded/full_LR_early.joblib"),
        Path("data/expanded/full_XGB_any.joblib"),
        Path("data/expanded/full_XGB_early.joblib"),
        Path("data/expanded/full_XGBmap_any.joblib"),
        Path("data/expanded/full_XGBmap_early.joblib"),
        Path("data/expanded/pilot_LR_any.joblib"),
        Path("data/expanded/pilot_XGB_any.joblib"),
        Path("data/multi/two.joblib"),
        Path("data/survival/hazard.joblib"),
        Path("results/frailty/parameters.csv"),
        Path("results/preop/parameters.csv"),
        Path("results/preop/coefficients.csv"),
        Path("results/time_effects/effects.csv"),
        Path("results/time_effects/centers.csv"),
        Path("results/time_effects/parameters.csv"),
        Path("results/multi/policy.csv"),
    ]
    rows = []
    for path in paths:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        label = path.relative_to(ROOT) if path.is_absolute() else path
        rows.append(f"{digest}  {label}\n")
    return "".join(rows)


def verify():
    if LOCK.read_text() != snapshot():
        raise RuntimeError("Development artifacts changed since freezing.")


def freeze():
    reference = ROOT / "reference/locked.csv"
    policy = pd.read_csv(reference, float_precision="round_trip").set_index("model")
    table = pd.read_csv("results/time_effects/metrics.csv", float_precision="round_trip")
    cuts = table.loc[table["mode"] == "fixed"].set_index("model").low_cut
    if len(cuts) != 27 or not cuts.sort_index().equals(policy.threshold.sort_index()):
        raise ValueError("Development thresholds differ from the original 27 settings.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "locked.csv").write_bytes(reference.read_bytes())
    LOCK.write_text(snapshot())
    verify()
    print("Verified and frozen 27 development settings.")


if __name__ == "__main__":
    verify() if "--verify" in sys.argv else freeze()
