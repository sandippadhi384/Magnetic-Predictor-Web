from pathlib import Path
import gc
import hashlib
import json
import os
from threading import RLock
from urllib.request import Request, urlopen

import streamlit as st
from app import config
from app.formula import validate_formula, FormulaError
from app.models import LoadedModel, ModelRegistry

BASE_DIR = Path(__file__).resolve().parent
RELEASE = "https://github.com/sandippadhi384/Magnetic-Property-Prediction-ML/releases"
# Optional: set MODEL_RELEASE_TAG to the exact GitHub release tag for a fixed version.
TAG = os.environ.get("MODEL_RELEASE_TAG", "")
DOWNLOAD_URL = RELEASE + (f"/download/{TAG}/" if TAG else "/latest/download/")
CHECKSUMS = json.loads((BASE_DIR / "model_checksums.json").read_text())


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def model_file(key):
    name = config.MODEL_FILES[key]
    path = config.MODEL_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(".part")
        try:
            request = Request(DOWNLOAD_URL + name, headers={"User-Agent": "MagneticPropertyPredictor/1.0"})
            with urlopen(request, timeout=120) as response, temporary.open("wb") as f:
                while chunk := response.read(1024 * 1024):
                    f.write(chunk)
            if sha256(temporary) != CHECKSUMS[name]:
                raise RuntimeError(f"Checksum mismatch for {name}. Check the published model version.")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    elif sha256(path) != CHECKSUMS[name]:
        raise RuntimeError(f"Checksum mismatch for {name}. Use the original verified model file.")
    return path


class Predictor:
    # One loaded model at a time to reduce memory use on Community Cloud.
    # The original feature extraction, fitted preprocessing and prediction methods are unchanged.
    def __init__(self):
        self.registry = ModelRegistry()
        self.lock = RLock()

    def load(self, key):
        if self.registry.ready(key):
            return
        self.registry.models.clear()
        gc.collect()
        model = LoadedModel(key, model_file(key)).load()
        if not model.ready:
            raise RuntimeError(model.problem or "Model loading failed.")
        if model.version_warning:
            raise RuntimeError(model.version_warning)
        self.registry.models[key] = model

    def predict(self, formula, mode):
        with self.lock:
            parsed = validate_formula(formula)
            parsed = validate_formula(parsed.cleaned)
            ordering = None
            if mode == "auto":
                self.load("classifier")
                ordering = self.registry.classify(parsed)
                label = ordering["label"]
            else:
                label = mode
            self.load("curie" if label == "FM" else "neel")
            temperature = self.registry.temperature(parsed, label)
            return label, ordering, temperature


@st.cache_resource
def get_predictor():
    return Predictor()


st.set_page_config(page_title="Magnetic Property Predictor", page_icon="🧲")
st.title("Magnetic Property Prediction from Chemical Composition")
st.write(
    "Enter the chemical formula of a material to predict its magnetic ordering "
    "and transition temperature. If the magnetic ordering is already known, "
    "select ferromagnetic (FM) or antiferromagnetic (AFM) to directly predict "
    "the Curie or Néel temperature, respectively. If it is unknown, the "
    "classifier first predicts FM or AFM, and the corresponding regression "
    "model then predicts the transition temperature."
)
st.caption("Composition-based predictions using pretrained global Extra Trees models.")

modes = {
    "No, I do not know (predict FM or AFM first)": "auto",
    "Yes, ferromagnetic (FM) — predict Curie temperature": "FM",
    "Yes, antiferromagnetic (AFM) — predict Néel temperature": "AFM",
}

with st.form("prediction"):
    formula = st.text_input(
        "Chemical formula", value="La0.7Sr0.3MnO3", max_chars=500,
        help="Use the correct capitalisation of element symbols. Decimal stoichiometries and brackets are supported."
    )
    st.caption("Examples: La0.7Sr0.3MnO3, NiO, Nd2Fe14B, LaFeO3, (La0.2Nd0.8)0.7Sr0.3MnO3")
    mode_label = st.radio("Do you know the magnetic ordering?", list(modes))
    submitted = st.form_submit_button("Predict magnetic properties")

if submitted:
    try:
        with st.spinner("Checking the formula and calculating the prediction..."):
            label, ordering, temperature = get_predictor().predict(formula, modes[mode_label])
        st.subheader("Prediction results")
        st.write(f"**Chemical formula:** {formula}")
        name = {"FM": "Ferromagnetic (FM)", "AFM": "Antiferromagnetic (AFM)"}[label]
        st.write(f"**Magnetic ordering:** {name}" + (" (predicted)" if ordering else " (user supplied)"))
        if ordering:
            st.write(f"**Classifier probability for {label}:** {ordering['confidence']:.1%}")
        st.metric(temperature["kind"], f"{temperature['value_K']:.1f} K")
        notices = (ordering.get("warnings", []) if ordering else []) + temperature.get("warnings", [])
        for notice in dict.fromkeys(notices):
            st.warning(notice)
    except FormulaError as exc:
        st.error(f"Invalid chemical formula: {exc.reason}")
    except Exception as exc:
        st.error(f"Prediction unavailable: {exc}")

with st.expander("About the machine-learning models"):
    st.markdown("""
| Magnetic property | Pretrained global model | Selected descriptors |
|---|---|---:|
| FM–AFM magnetic ordering | Extra Trees classifier | 78 |
| Curie temperature (T꜀) | Extra Trees regressor | 88 |
| Néel temperature (Tₙ) | Extra Trees regressor | 106 |

The models use composition-based descriptors selected through model-based statistical feature selection (MBSFS). The corresponding fitted preprocessing is applied automatically before prediction. This interface uses the three global models, not the cluster-specific models.
""")

st.subheader("Important Notes and Limitations")

st.warning("""
- **Scientific knowledge:** Users should have a basic understanding of magnetic materials and magnetic ordering to appropriately interpret the predicted results.

- **Applicability to magnetic materials:** The models are trained on magnetic materials. Predictions for non-magnetic materials may be physically meaningless and should not be used.

- **Magnetic ordering:** The classifier distinguishes between ferromagnetic (FM) and antiferromagnetic (AFM) ordering. It does not identify non-magnetic materials or other types of magnetic ordering.

- **Transition temperature:** The predicted Curie or Néel temperature depends on the selected or predicted magnetic ordering. Incorrect classification may lead to inappropriate transition-temperature predictions.

- **Composition-based predictions:** The models do not explicitly account for crystal structure, atomic arrangements, defects, or processing conditions.

- **Model applicability:** The framework is designed to predict magnetic properties across chemically diverse materials, including previously unseen compositions. However, prediction accuracy may vary depending on the chemical composition, material family, and underlying magnetic interactions.

- **Experimental validation:** The predictions are intended to support materials screening and scientific investigation and should not be considered a substitute for experimental measurements or detailed theoretical calculations.
""")
st.markdown("**Research resources:** [GitHub — codes, datasets and trained models](https://github.com/sandippadhi384/Magnetic-Property-Prediction-ML) · [Zenodo archive](https://doi.org/10.5281/zenodo.25099314)")
