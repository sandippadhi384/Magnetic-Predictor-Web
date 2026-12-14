"""
featurizer.py  --  chemical formula  ->  numbers the model understands
=====================================================================

This file is a tidy copy of the feature-extraction cells of the Colab notebook
(feature_extraction_and_models_trial_with_hyperparameter_checking.ipynb):

    1. custom weighted statistics of 8 elemental properties      (48 columns)
    2. weighted statistics of the spin-only magnetic moment       ( 6 columns)
    3. matminer Magpie + Deml + ElementFraction + Stoichiometry   (336 columns)
                                                          total =  390 columns

THE GOLDEN RULE OF DEPLOYMENT
    The website must build the features in exactly the same way as the
    notebook that trained the model. If you change the features in Colab,
    change this file too (or better: import this file in Colab), retrain,
    and save new model files.

The trained model only uses some of these 390 columns (the notebook's
clean_features() removed duplicate / constant columns). The list of columns
the model wants is stored inside the model file ("feature_names") and
model_store.py picks exactly those columns, in that order.
"""

from __future__ import annotations

import warnings
from functools import lru_cache

import numpy as np
import pandas as pd
from pymatgen.core import Composition, Element

# pymatgen prints a warning for elements without an electronegativity (noble
# gases). The notebook ignores those values, so we silence the message.
warnings.filterwarnings("ignore", message="No Pauling electronegativity")


# =============================================================================
# 1. Elemental properties (copied from the notebook)
# =============================================================================

def d_electrons(el: Element) -> int:
    """Total number of d electrons."""
    return sum(num for n, orb, num in el.full_electronic_structure if orb == "d")


def f_electrons(el: Element) -> int:
    """Total number of f electrons."""
    return sum(num for n, orb, num in el.full_electronic_structure if orb == "f")


def count_unpaired_electrons(el: Element) -> int:
    """Unpaired electrons of the neutral free atom (Hund's rule)."""
    orbital_count = {"s": 1, "p": 3, "d": 5, "f": 7}
    unpaired = 0
    for n, orb, electrons in el.full_electronic_structure:
        if orb not in orbital_count:
            continue
        norb = orbital_count[orb]
        if electrons <= norb:            # each electron in its own orbital
            unpaired += electrons
        else:                            # the rest start to pair up
            unpaired += 2 * norb - electrons
    return max(unpaired, 0)


def spin_only_moment(el: Element) -> float:
    """Spin-only magnetic moment  mu = sqrt(n(n+2))  in Bohr magnetons."""
    n = count_unpaired_electrons(el)
    return float(np.sqrt(n * (n + 2)))


PROPERTIES = {
    "atomic_number": lambda e: e.Z,
    "atomic_mass": lambda e: float(e.atomic_mass),
    "electronegativity": lambda e: e.X,
    "group": lambda e: e.group,
    "period": lambda e: e.row,
    "first_ionization_energy": lambda e: e.ionization_energies[0]
    if len(e.ionization_energies) > 0 else np.nan,
    "d_electrons": d_electrons,
    "f_electrons": f_electrons,
}

STATS = ("mean", "avg_dev", "std", "min", "max", "range")


# =============================================================================
# 2. Weighted statistics (copied from the notebook)
# =============================================================================

def weighted_property(comp: Composition, property_func) -> dict:
    """mean, average deviation, std, min, max and range of one elemental
    property, weighted by the amount of each element in the formula."""
    values, weights = [], []
    for el, amt in comp.items():
        try:
            val = property_func(el)
            if val is None or np.isnan(val):
                continue
            values.append(float(val))
            weights.append(float(amt))
        except Exception:
            continue

    if len(values) == 0:
        return {s: np.nan for s in STATS}

    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mean = np.average(values, weights=weights)
    avg_dev = np.average(np.abs(values - mean), weights=weights)
    std = np.sqrt(np.average((values - mean) ** 2, weights=weights))
    return {
        "mean": mean,
        "avg_dev": avg_dev,
        "std": std,
        "min": values.min(),
        "max": values.max(),
        "range": values.max() - values.min(),
    }


def compute_descriptors(comp: Composition) -> dict:
    """The 48 custom descriptors, named  <property>_<statistic>."""
    out = {}
    for prop_name, prop_func in PROPERTIES.items():
        for stat_name, value in weighted_property(comp, prop_func).items():
            out[f"{prop_name}_{stat_name}"] = value
    return out


def spin_descriptors(comp: Composition) -> dict:
    """The 6 spin-moment descriptors, named  spin_moment_<statistic>."""
    stats = weighted_property(comp, spin_only_moment)
    return {f"spin_moment_{s}": stats[s] for s in STATS}


# =============================================================================
# 3. matminer descriptors (same four featurizers, same order as the notebook)
# =============================================================================

@lru_cache(maxsize=1)
def _matminer_featurizers():
    """Create the matminer objects once and reuse them.

    Creating them reads data tables from disk, so we do it a single time when
    the server starts, not for every visitor.
    """
    from matminer.featurizers.composition import (
        ElementFraction,
        ElementProperty,
        Stoichiometry,
    )

    return (
        ElementProperty.from_preset("magpie"),
        ElementProperty.from_preset("deml"),
        ElementFraction(),
        Stoichiometry(),
    )


# =============================================================================
# 4. Public functions used by the website and by the training script
# =============================================================================

def featurize_composition(comp: Composition) -> dict:
    """All 390 raw features of one composition as {column name: value}."""
    row = {}
    row.update(compute_descriptors(comp))
    row.update(spin_descriptors(comp))
    for featurizer in _matminer_featurizers():
        labels = featurizer.feature_labels()
        try:
            values = featurizer.featurize(comp)
        except Exception:
            # the notebook used ignore_errors=True -> missing values (NaN)
            values = [np.nan] * len(labels)
        row.update(zip(labels, values))
    return row


def featurize_formula(formula: str) -> dict:
    """Formula text -> feature dictionary (uses pymatgen, like the notebook)."""
    return featurize_composition(Composition(formula))


def featurize_many(formulas) -> pd.DataFrame:
    """Many formulas -> DataFrame with one row per formula (for training)."""
    rows = [featurize_formula(f) for f in formulas]
    return pd.DataFrame(rows, index=range(len(rows))).astype(float)


@lru_cache(maxsize=1)
def all_feature_names() -> tuple:
    """Names of every column this file can produce (used for sanity checks)."""
    return tuple(featurize_formula("Fe2O3").keys())


# -----------------------------------------------------------------------------
# Column names with or without the "MagpieData" / "DemlData" prefixes
# -----------------------------------------------------------------------------
# matminer names its columns e.g. "MagpieData mode GSmagmom" and
# "DemlData mean FERE correction". In the classification notebook these
# prefixes were removed:  "mode GSmagmom", "mean FERE correction".
# The Curie notebook kept them. Removing them never makes two names equal
# (checked for all 390 columns), so both styles can be matched exactly.

def clean_feature_name(name: str) -> str:
    """Same cleaning as the classification notebook (cells 7, 22 and 26)."""
    return name.replace("MagpieData", "").replace("DemlData", "").strip()


@lru_cache(maxsize=1)
def _name_lookup() -> dict:
    """{any accepted name -> the name featurize_composition() produces}"""
    lookup = {}
    for raw in all_feature_names():
        lookup[raw] = raw
        lookup.setdefault(clean_feature_name(raw), raw)
    return lookup


def resolve_feature_names(model_names) -> list:
    """Translate the model's column names to this file's names.

    Raises KeyError listing the names that cannot be produced.
    """
    lookup = _name_lookup()
    missing = [n for n in model_names if n not in lookup]
    if missing:
        raise KeyError(missing)
    return [lookup[n] for n in model_names]


def select_features(features: dict, model_names) -> list:
    """The values of the model's columns, in the model's order."""
    lookup = _name_lookup()
    return [features[lookup[n]] for n in model_names]


def warm_up() -> None:
    """Run the featurizer once so the first visitor does not wait for the
    data tables to load."""
    all_feature_names()
