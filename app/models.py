"""
models.py  --  load the three model files ONCE, then predict many times
=======================================================================

    magnetic_state_classifier.joblib   FM / AFM      (ExtraTreesClassifier, 78 features)
    curie_regressor.joblib             Tc for FM     (ExtraTreesRegressor,  88 features)
    neel_regressor.joblib              TN for AFM    (ExtraTreesRegressor, 106 features)

Column names
------------
featurizer.py produces the ORIGINAL column names, e.g. "MagpieData mode GSmagmom".

* The Curie model was trained on those original names, so its bundle only
  has "feature_names".
* The classifier and the Néel model were trained on SHORT names
  ("mode GSmagmom"), so their bundles have two lists of the same length:
      feature_names         short names = what model and imputer accept
      source_feature_names  original names = what featurizer.py produces

For every prediction:
    values  = features[source_feature_names]      (or feature_names if no source list)
    X       = DataFrame(values, columns=feature_names)
    X       = imputer.transform(X)
    result  = model.predict(X) / model.predict_proba(X)

If one file is missing or broken, only that model is switched off; the other
two keep working.
"""

from __future__ import annotations

import logging
import time
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from . import config
from .featurizer import all_feature_names, featurize_composition
from .formula import ParsedFormula

log = logging.getLogger("magnet")

TITLES = {
    "classifier": "Magnetic ordering classifier",
    "curie": "Curie temperature model",
    "neel": "Néel temperature model",
}
EXPECTED_TASK = {"classifier": "classification", "curie": "regression", "neel": "regression"}

# temperature model for each magnetic ordering
TEMPERATURE = {
    "FM":  {"model": "curie", "kind": "Curie temperature", "symbol": "Tc"},
    "AFM": {"model": "neel",  "kind": "Néel temperature",  "symbol": "TN"},
}
ORDERING_NAMES = {"FM": "Ferromagnetic", "AFM": "Antiferromagnetic"}
_ALIASES = {"FM": "FM", "1": "FM", "FERROMAGNETIC": "FM",
            "AFM": "AFM", "0": "AFM", "ANTIFERROMAGNETIC": "AFM"}


def canonical_ordering(label) -> str:
    """'FM', 1, 'ferromagnetic' -> 'FM';  'AFM', 0 -> 'AFM'."""
    text = str(label).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return _ALIASES.get(text.upper(), text)


class ModelNotReady(RuntimeError):
    pass


# =============================================================================
# One model file
# =============================================================================

@dataclass
class LoadedModel:
    key: str                        # "classifier", "curie" or "neel"
    path: Path
    bundle: dict | None = None
    problem: str | None = None      # why it is not available (shown on the page)
    version_warning: str | None = None
    load_seconds: float | None = None

    @property
    def ready(self) -> bool:
        return self.bundle is not None

    # ------------------------------------------------------------------ load
    def load(self) -> "LoadedModel":
        self.bundle = self.problem = self.version_warning = None
        if not self.path.exists():
            self.problem = f"File not found: models/{self.path.name}"
            log.warning(self.problem)
            return self

        started = time.perf_counter()
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                bundle = joblib.load(self.path)          # only ever load files YOU made
        except Exception as exc:
            self.problem = (f"Could not open {self.path.name}: {exc}. Most often the scikit-learn "
                            "version here differs from the one used in Colab.")
            log.error(self.problem)
            return self
        self.load_seconds = round(time.perf_counter() - started, 1)

        problem = self._check(bundle)
        if problem:
            self.problem = f"{self.path.name}: {problem}"
            log.error(self.problem)
            return self

        saved = bundle.get("versions", {}).get("sklearn")
        if (saved and saved != sklearn.__version__) or any("Version" in type(w.message).__name__ for w in caught):
            self.version_warning = (f"{self.path.name} was saved with scikit-learn {saved}; this computer has "
                                    f"{sklearn.__version__}. Install scikit-learn=={saved}.")
            log.warning(self.version_warning)

        if hasattr(bundle["model"], "n_jobs"):
            bundle["model"].n_jobs = 1                    # fastest for one formula at a time
        bundle["training_elements"] = set(bundle.get("training_elements") or [])
        bundle["_sources"] = list(bundle.get("source_feature_names") or bundle["feature_names"])
        if self.key == "classifier":
            bundle["_labels"] = self._class_labels(bundle)
        self.bundle = bundle
        log.info("Loaded %s in %.1f s (%d features)", self.path.name, self.load_seconds,
                 len(bundle["feature_names"]))
        return self

    def _check(self, bundle) -> str | None:
        if not isinstance(bundle, dict) or "model" not in bundle or "feature_names" not in bundle:
            return "it does not contain 'model' and 'feature_names'."
        task = bundle.get("task", EXPECTED_TASK[self.key])
        if task != EXPECTED_TASK[self.key]:
            return f"task is '{task}', expected '{EXPECTED_TASK[self.key]}'."
        names = list(bundle["feature_names"])
        sources = list(bundle.get("source_feature_names") or names)
        if len(sources) != len(names):
            return "feature_names and source_feature_names have different lengths."
        missing = [s for s in sources if s not in set(all_feature_names())]
        if missing:
            return (f"{len(missing)} feature(s) are not produced by featurizer.py, e.g. {missing[:3]}. "
                    "Check the column names in the bundle.")
        return None

    @staticmethod
    def _class_labels(bundle) -> list:
        """Labels in the same order as predict_proba's columns."""
        model_classes = list(getattr(bundle["model"], "classes_", []))
        names = bundle.get("class_names") or {}
        if names and model_classes:
            lookup = {str(k): v for k, v in names.items()}
            return [canonical_ordering(lookup.get(str(c), c)) for c in model_classes]
        if bundle.get("classes"):
            return [canonical_ordering(c) for c in bundle["classes"]]
        return [canonical_ordering(c) for c in model_classes]

    # ------------------------------------------------------------- features
    def matrix(self, features: dict):
        """Pick this model's columns from the 390 features, rename, impute."""
        b = self.bundle
        names = list(b["feature_names"])
        X = pd.DataFrame([[features[s] for s in b["_sources"]]], columns=names, dtype=float)
        n_missing = int(X.isna().sum().sum())
        if b.get("imputer") is not None:
            X = pd.DataFrame(b["imputer"].transform(X), columns=names)
        return X, n_missing

    def common_warnings(self, parsed: ParsedFormula, n_missing: int) -> list:
        b, out = self.bundle, []
        unseen = sorted(el.symbol for el in parsed.composition
                        if b["training_elements"] and el.symbol not in b["training_elements"])
        if unseen:
            out.append(f"{', '.join(unseen)} did not occur in the training data of the "
                       f"{TITLES[self.key].lower()}. Treat this result with extra caution.")
        if n_missing > 0.2 * len(b["feature_names"]):
            out.append(f"{n_missing} of {len(b['feature_names'])} descriptors were missing for these "
                       "elements and were filled with training averages.")
        return out

    # ------------------------------------------------------------------ info
    def describe(self) -> dict:
        info = {"key": self.key, "title": TITLES[self.key], "file": self.path.name,
                "ready": self.ready, "problem": self.problem, "version_warning": self.version_warning}
        if not self.ready:
            return info
        b, m = self.bundle, self.bundle.get("metrics", {})
        info.update({
            "model_name": b.get("model_name") or type(b["model"]).__name__,
            "n_features": len(b["feature_names"]),
            "n_train": m.get("n_train") or b.get("n_training_samples"),
            "n_test": m.get("n_test"),
            "metrics": {k: v for k, v in m.items() if isinstance(v, (int, float))},
            "classes": b.get("_labels"),
            "load_seconds": self.load_seconds,
        })
        return info


# =============================================================================
# The three models together
# =============================================================================

class ModelRegistry:
    def __init__(self, model_dir: Path = config.MODEL_DIR):
        self.model_dir = Path(model_dir)
        self.models: dict[str, LoadedModel] = {}

    def load_all(self) -> "ModelRegistry":
        self.models = {key: LoadedModel(key, self.model_dir / name).load()
                       for key, name in config.MODEL_FILES.items()}
        classify_cached.cache_clear()
        temperature_cached.cache_clear()
        return self

    def get(self, key: str) -> LoadedModel:
        model = self.models.get(key)
        if model is None or not model.ready:
            reason = model.problem if model else "not loaded"
            raise ModelNotReady(f"The {TITLES[key].lower()} is not available ({reason}).")
        return model

    def ready(self, key: str) -> bool:
        return key in self.models and self.models[key].ready

    # ------------------------------------------------------------- classify
    def classify(self, parsed: ParsedFormula) -> dict:
        m = self.get("classifier")
        X, n_missing = m.matrix(featurize_composition(parsed.composition))
        proba = m.bundle["model"].predict_proba(X)[0]
        probabilities = {}
        for label, p in zip(m.bundle["_labels"], proba):
            probabilities[label] = probabilities.get(label, 0.0) + float(p)
        label = max(probabilities, key=probabilities.get)
        confidence = probabilities[label]

        warnings_ = list(parsed.warnings) + m.common_warnings(parsed, n_missing)
        if confidence < config.LOW_CONFIDENCE:
            other = "AFM" if label == "FM" else "FM"
            warnings_.append(f"The classifier is not sure (probability {confidence:.0%}). "
                             f"If you know the material is {other}, choose {other} above instead.")
        return {
            "label": label,
            "name": ORDERING_NAMES.get(label, label),
            "confidence": round(confidence, 4),
            "probabilities": {k: round(v, 4) for k, v in
                              sorted(probabilities.items(), key=lambda kv: -kv[1])},
            "warnings": warnings_,
        }

    # ---------------------------------------------------------- temperature
    def temperature(self, parsed: ParsedFormula, ordering: str) -> dict:
        info = TEMPERATURE[ordering]
        m = self.get(info["model"])
        X, n_missing = m.matrix(featurize_composition(parsed.composition))
        value = max(float(m.bundle["model"].predict(X)[0]), 0.0)     # kelvin is never negative
        mae = m.bundle.get("metrics", {}).get("test_mae")
        return {
            "kind": info["kind"],
            "symbol": info["symbol"],
            "model": info["model"],
            "value_K": round(value, 1),
            "value_C": round(value - 273.15, 1),
            "typical_error_K": round(float(mae), 1) if mae is not None else None,
            "warnings": list(parsed.warnings) + m.common_warnings(parsed, n_missing),
        }


registry = ModelRegistry()


# Remember recent answers so the same formula is not computed twice
@lru_cache(maxsize=4096)
def classify_cached(cleaned_formula: str) -> dict:
    from .formula import validate_formula
    return registry.classify(validate_formula(cleaned_formula))


@lru_cache(maxsize=8192)
def temperature_cached(cleaned_formula: str, ordering: str) -> dict:
    from .formula import validate_formula
    return registry.temperature(validate_formula(cleaned_formula), ordering)
