"""
check_models.py  --  do the three model files work on this computer?
====================================================================

In the magnetic-predictor folder:

    python -m tools.check_models

For each file in models/ it
  1. opens it with the website's own loader (app/models.py), which checks the
     keys, the task, the scikit-learn version and the column names;
  2. takes the 5 "check_examples" you saved in Colab, rebuilds their features
     with the website's feature code, renames the columns exactly as the
     website does, predicts, and compares with Colab's numbers.

"All good" means the website gives the same answers as your notebooks.
"""

from __future__ import annotations

import sys
from pathlib import Path

from app import config
from app.featurizer import featurize_composition
from app.formula import FormulaError, validate_formula
from app.models import TITLES, LoadedModel


def check_one(key: str, path: Path) -> int:
    print("=" * 70)
    print(f"{TITLES[key]}:  {path.name}")
    print("=" * 70)
    if not path.exists():
        print("  NOT FOUND - copy the file from Colab into the models folder.\n")
        return 1

    print("  loading ...")
    m = LoadedModel(key, path).load()
    if not m.ready:
        print(f"  PROBLEM: {m.problem}\n")
        return 1
    b = m.bundle
    problems = 0
    renamed = sum(1 for s, n in zip(b["_sources"], b["feature_names"]) if s != n)
    print(f"  loaded in {m.load_seconds} s")
    print(f"  features      : {len(b['feature_names'])} ({renamed} renamed from the original names)")
    print(f"  scikit-learn  : saved with {b.get('versions', {}).get('sklearn')}")
    if m.version_warning:
        print(f"  PROBLEM: {m.version_warning}")
        problems += 1
    if key == "classifier":
        print(f"  classes       : {b['_labels']}  (order of predict_proba)")

    examples = b.get("check_examples") or []
    if not examples:
        print('  no "check_examples" in the file, nothing to compare.\n')
        return problems

    print()
    if key == "classifier":
        print(f"  {'formula':30s} {'P(FM) Colab':>12s} {'here':>8s}   label")
    else:
        print(f"  {'formula':30s} {'Colab K':>12s} {'here':>8s}")
    for ex in examples:
        try:
            parsed = validate_formula(ex["formula"])
        except FormulaError as exc:
            print(f"  {ex['formula']:30s} rejected by the formula check: {exc.reason}")
            problems += 1
            continue
        X, _ = m.matrix(featurize_composition(parsed.composition))
        if key == "classifier":
            proba = dict(zip(b["_labels"], b["model"].predict_proba(X)[0]))
            expected, got = float(ex["probabilities"]["FM"]), float(proba["FM"])
            label = max(proba, key=proba.get)
            ok = abs(got - expected) <= 1e-9 and label == ex.get("predicted_label", label)
            print(f"  {ex['formula']:30s} {expected:12.3f} {got:8.3f}   {label:3s}  {'OK' if ok else 'DIFFERENT'}")
        else:
            expected, got = float(ex["predicted_K"]), float(b["model"].predict(X)[0])
            ok = abs(got - expected) <= max(0.01, 1e-6 * abs(expected))
            print(f"  {ex['formula']:30s} {expected:12.1f} {got:8.1f}   {'OK' if ok else 'DIFFERENT'}")
        problems += not ok
    print()
    return problems


def main(model_dir: Path = config.MODEL_DIR) -> int:
    total = 0
    for key, name in config.MODEL_FILES.items():
        total += check_one(key, Path(model_dir) / name)
    print("All good." if total == 0 else f"{total} problem(s) found.")
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else config.MODEL_DIR))
