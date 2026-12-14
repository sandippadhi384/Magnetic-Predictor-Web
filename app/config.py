"""
config.py  --  settings in one place
====================================

Change a value here, or set an environment variable with the same name
(PowerShell example:  $env:MODEL_DIR = "D:\\my_models").
"""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent          # the magnetic-predictor folder

# Folder with your three .joblib files (exported from Colab)
MODEL_DIR = Path(os.getenv("MODEL_DIR", BASE_DIR / "models"))

# The file names the website looks for
MODEL_FILES = {
    "classifier": "magnetic_state_classifier.joblib",   # FM / AFM
    "curie":      "curie_regressor.joblib",             # Tc, used for FM
    "neel":       "neel_regressor.joblib",              # TN, used for AFM
}

# The web page
FRONTEND_DIR = BASE_DIR / "frontend"

# Below this probability the page warns that the classifier is not sure
LOW_CONFIDENCE = float(os.getenv("LOW_CONFIDENCE", "0.65"))

# Limits that protect the server
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "200"))              # formulas per list
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "120"))  # requests per visitor
