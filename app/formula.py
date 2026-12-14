"""
formula.py  --  step 1: is this a proper chemical formula?
==========================================================

The formula is read with pymatgen's Composition, the same reader your Colab
notebook used (StrToComposition -> Composition). If pymatgen cannot read it,
the website shows:

    "Please add a proper compound formula to get the prediction."

plus a short reason underneath.

pymatgen is very forgiving, so three extra checks are added after it:

    1. unknown symbols   pymatgen turns "Xx2O3" or "FE" into a placeholder
                         ("DummySpecies") instead of refusing them
    2. zero amounts      pymatgen silently drops "Fe0" from "Fe0O3"
    3. every symbol typed must still be in the result
                         (pymatgen turns D2O into H2O; D is not in the result)

Accepted examples:  Fe2O3   La0.7Sr0.3MnO3   Pr5(SiGe)2   (La0.2Nd0.8)0.7Sr0.3MnO3   Fe2 O3
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pymatgen.core import Composition, Element

MAIN_MESSAGE = "Please add a proper compound formula to get the prediction."
MAX_LENGTH = 120

_SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_SYMBOL = re.compile(r"[A-Z][a-z]?")


class FormulaError(ValueError):
    """The formula is not usable. .reason says why, in plain words."""

    def __init__(self, reason: str):
        super().__init__(MAIN_MESSAGE)
        self.reason = reason


@dataclass
class ParsedFormula:
    original: str                 # what the visitor typed
    cleaned: str                  # spaces removed, ₂ -> 2
    composition: Composition      # the pymatgen object used for the features
    warnings: list = field(default_factory=list)

    @property
    def pretty(self) -> str:
        return self.composition.reduced_formula

    @property
    def elements(self) -> list:
        fractions = self.composition.fractional_composition
        return [
            {"symbol": el.symbol, "amount": round(float(amt), 6),
             "fraction": round(float(fractions[el]), 6)}
            for el, amt in self.composition.items()
        ]


def _reason_from_pymatgen(text: str, error: Exception) -> str:
    """Turn pymatgen's error into a hint a visitor understands."""
    if "," in text:
        return "Use a dot for decimals, for example La0.7Sr0.3MnO3."
    if re.search(r"[-+δ±]", text):
        return "Write every amount as a plain number (for example O2.95, not O3-δ) and leave out charges."
    if re.search(r"[·*•]", text):
        return "Hydrates are not supported. Add all atoms into one formula."
    if text[:1].islower() or re.search(r"(^|[^A-Za-z])[a-z]", text):
        return "Element symbols start with a capital letter, for example Fe2O3 (not fe2o3)."
    if text.count("(") != text.count(")") or text.count("[") != text.count("]"):
        return "The brackets do not match."
    if re.fullmatch(r"[\d.]+", text):
        return "A formula needs element symbols, not only numbers."
    if "Can't parse Element" in str(error):
        return "The formula contains a symbol that is not a chemical element."
    return "pymatgen could not read this formula. Check the element symbols, brackets and amounts."


def validate_formula(raw) -> ParsedFormula:
    """Return a ParsedFormula, or raise FormulaError (message + reason)."""
    if not isinstance(raw, str) or not raw.strip():
        raise FormulaError("The box is empty. Type a formula such as La0.7Sr0.3MnO3.")

    text = re.sub(r"\s+", "", raw.strip().translate(_SUBSCRIPTS))
    if len(text) > MAX_LENGTH:
        raise FormulaError(f"The formula is longer than {MAX_LENGTH} characters.")

    # ---- pymatgen reads the formula ---------------------------------------
    try:
        comp = Composition(text)
    except Exception as exc:
        raise FormulaError(_reason_from_pymatgen(text, exc)) from None

    # ---- extra checks -------------------------------------------------------
    unknown = [getattr(sp, "symbol", str(sp)) for sp in comp if not isinstance(sp, Element)]
    if unknown:
        raise FormulaError(f"'{unknown[0]}' is not a chemical element.")

    if len(comp) == 0 or comp.num_atoms <= 0:
        raise FormulaError("The formula contains no atoms.")

    typed = set(_SYMBOL.findall(text))
    kept = {el.symbol for el in comp}
    lost = sorted(typed - kept)
    if lost:
        raise FormulaError(
            f"{', '.join(lost)} disappeared when the formula was read "
            "(an amount of 0, or a symbol such as D or T). Remove it or give it a positive amount."
        )

    warnings = []
    if len(comp) == 1:
        warnings.append("This is a pure element. The model was trained mostly on compounds.")
    return ParsedFormula(original=raw, cleaned=text, composition=comp, warnings=warnings)
