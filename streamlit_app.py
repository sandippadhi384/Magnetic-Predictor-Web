from pathlib import Path
import hashlib
import json
import logging
import time
import subprocess
import sys
from contextlib import redirect_stdout
import os
from threading import RLock
from urllib.request import Request, urlopen

from app import config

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


# The Streamlit process does not import the ML libraries or load model objects.
logger = logging.getLogger("magnetic_predictor")
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False


def log_memory(stage):
    rss = "unavailable"
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                rss = f"{int(line.split()[1]) / 1024:.1f} MiB"
                break
    except (OSError, ValueError, IndexError):
        pass
    logger.info("%s | PID %s | process RSS: %s", stage, os.getpid(), rss)


class InvalidFormula(ValueError):
    pass


def predict_one_model(formula, key):
    # Runs only in a short-lived child process, once per model.
    if key not in ("curie", "neel", "classifier"):
        raise ValueError("Unknown prediction task.")
    from app.formula import validate_formula, FormulaError
    try:
        parsed = validate_formula(formula)
        parsed = validate_formula(parsed.cleaned)
    except FormulaError as exc:
        raise InvalidFormula(exc.reason) from None

    from app.models import LoadedModel, ModelRegistry
    path = model_file(key)
    registry = ModelRegistry()
    log_memory(f"Worker before loading {key}")
    model = LoadedModel(key, path).load()
    if not model.ready:
        raise RuntimeError(model.problem or "Model loading failed.")
    if model.version_warning:
        raise RuntimeError(model.version_warning)
    registry.models[key] = model
    log_memory(f"Worker after loading {key}")
    if key == "classifier":
        result = registry.classify(parsed)
    else:
        result = registry.temperature(parsed, "FM" if key == "curie" else "AFM")
    log_memory(f"Worker after {key} prediction; exiting next")
    return result


def worker_main():
    # stdout carries only the small JSON result. Diagnostics go to stderr.
    try:
        request = json.load(sys.stdin)
        with redirect_stdout(sys.stderr):
            log_memory("Worker started")
            result = predict_one_model(request["formula"], request["key"])
        payload = {"ok": True, "result": result}
    except InvalidFormula as exc:
        payload = {"ok": False, "type": "invalid_formula", "error": str(exc)}
    except Exception as exc:
        logger.exception("Prediction worker failed")
        payload = {"ok": False, "type": "prediction_error", "error": str(exc)}
    print(json.dumps(payload, allow_nan=False), flush=True)


# When launched as a worker, exit here without importing or running Streamlit.
if __name__ == "__main__" and sys.argv[1:] == ["--prediction-worker"]:
    worker_main()
    sys.exit(0)


import streamlit as st


class Predictor:
    def __init__(self):
        self.lock = RLock()

    def _predict_model(self, formula, key):
        started = time.monotonic()
        env = os.environ.copy()
        # Limit native thread pools and allocator arenas to reduce overhead.
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[var] = "1"
        env["MALLOC_ARENA_MAX"] = "2"
        log_memory(f"Parent launching {key} worker")
        try:
            completed = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--prediction-worker"],
                input=json.dumps({"formula": formula, "key": key}),
                stdout=subprocess.PIPE,
                # Inherit stderr so worker diagnostics appear in cloud logs.
                text=True, encoding="utf-8", env=env, cwd=BASE_DIR,
                timeout=300, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            logger.error("%s worker timed out and was terminated", key)
            raise RuntimeError("Prediction timed out. Please try again.") from exc
        finally:
            log_memory(f"Parent after {key} worker ended ({time.monotonic() - started:.1f} s)")
        if completed.returncode != 0:
            logger.error("%s worker exit code: %s", key, completed.returncode)
            if completed.returncode in (-9, 137):
                raise RuntimeError("The prediction process was terminated, possibly because the server exceeded its memory limit. Please try again later or use the local prediction code.")
            raise RuntimeError(f"Prediction process exited unexpectedly (code {completed.returncode}).")
        try:
            payload = json.loads(completed.stdout)
        except (ValueError, TypeError) as exc:
            logger.exception("Invalid response from %s worker", key)
            raise RuntimeError("The prediction process did not return a valid result.") from exc
        if not payload["ok"]:
            if payload.get("type") == "invalid_formula":
                raise InvalidFormula(payload["error"])
            raise RuntimeError(payload["error"])
        return payload["result"]

    def predict(self, formula, key):
        if key not in ("curie", "neel", "classifier"):
            raise ValueError("Unknown prediction task.")
        # The cached lock serializes predictions across sessions in this app process.
        with self.lock:
            log_memory(f"Starting {key} request")
            try:
                ordering = None
                if key == "classifier":
                    ordering = self._predict_model(formula, "classifier")
                    # subprocess.run waits for the classifier to exit before proceeding.
                    label = ordering["label"]
                    temperature_key = {"FM": "curie", "AFM": "neel"}[label]
                else:
                    temperature_key = key
                    label = "FM" if key == "curie" else "AFM"
                temperature = self._predict_model(formula, temperature_key)
                return label, ordering, temperature
            except InvalidFormula:
                logger.info("Invalid chemical formula; no prediction made.")
                raise
            except Exception:
                logger.exception("%s request failed", key)
                raise
            finally:
                log_memory(f"Finished {key} request")


@st.cache_resource
def get_predictor():
    return Predictor()


st.set_page_config(page_title="Magnetic Property Predictor", page_icon="🧲")
log_memory("Rendering application")
st.title("Magnetic Property Prediction from Chemical Composition")
st.write(
    "Enter the chemical formula of a material and select the required prediction. "
    "For a known ferromagnetic (FM) material, select Curie temperature. "
    "For a known antiferromagnetic (AFM) material, select Néel temperature. "
    "If the magnetic ordering is unknown, select magnetic ordering (FM–AFM). "
    "The classifier first predicts FM or AFM, and the corresponding regression "
    "model then automatically predicts the transition temperature."
)
st.caption("Composition-based predictions using pretrained global Extra Trees models. No model retraining is required.")

with st.form("prediction", enter_to_submit=False):
    formula = st.text_input(
        "Chemical formula", value="Fe0.8Cu0.2Cr2S4", max_chars=500,
        help="Use the correct capitalisation of element symbols. Decimal stoichiometries and brackets are supported."
    )
    st.caption("Examples: La0.7Sr0.3MnO3, NiO, Nd2Fe14B, LaFeO3, (La0.2Nd0.8)0.7Sr0.3MnO3")
    st.markdown("**Select the required prediction:**")
    curie = st.form_submit_button("1. Predict Curie temperature (Tc)", use_container_width=True)
    st.caption("For ferromagnetic (FM) materials.")
    neel = st.form_submit_button("2. Predict Néel temperature (TN)", use_container_width=True)
    st.caption("For antiferromagnetic (AFM) materials.")
    classifier = st.form_submit_button("3. Predict magnetic ordering (FM–AFM) and transition temperature", use_container_width=True)
    st.caption("For materials with unknown magnetic ordering. Predicts FM or AFM first, then automatically predicts the corresponding Curie or Néel temperature.")

key = "curie" if curie else "neel" if neel else "classifier" if classifier else None

if key is not None:
    try:
        with st.spinner("Checking the formula and calculating the prediction. Models are loaded sequentially as needed..."):
            label, ordering, temperature = get_predictor().predict(formula, key)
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
    except InvalidFormula as exc:
        st.error(f"Invalid chemical formula: {exc}")
    except Exception as exc:
        st.error(f"Prediction unavailable: {exc}")

with st.expander("About the machine-learning models"):
    st.markdown("""
| Magnetic property | Pretrained global model | Selected descriptors |
|---|---|---:|
| FM–AFM magnetic ordering | Extra Trees classifier | 78 |
| Curie temperature (Tc) | Extra Trees regressor | 88 |
| Néel temperature (TN) | Extra Trees regressor | 106 |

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
