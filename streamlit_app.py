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


st.set_page_config(page_title="Magnetic Property Predictor | Curie, Néel Temperature and Magnetic Ordering",page_icon="🧲")
st.text(
    "Machine learning-based prediction of Curie temperature, "
    "Néel temperature and FM–AFM magnetic ordering "
    "from chemical compositions."
)
log_memory("Rendering application")
st.markdown(r'''<style>
/* Lightweight visual styling only; no JavaScript, assets or external fonts. */
.block-container {
    max-width: 960px;
    padding-top: 3.6rem;
    padding-bottom: 2.5rem;
}
.mp-hero {
    box-sizing: border-box;
    padding: 1.7rem 2rem 1.85rem;
    border-radius: 20px;
    background: linear-gradient(125deg, #10233f 0%, #173d65 58%, #116b75 100%);
    color: #f5faff;
    box-shadow: 0 12px 30px rgba(16, 35, 63, .14);
    margin-bottom: .35rem;
}
.mp-hero .mp-eyebrow {
    display: inline-block;
    font-size: .72rem;
    letter-spacing: .12em;
    font-weight: 700;
    color: #c4f5f1;
    border: 1px solid rgba(196,245,241,.4);
    background: rgba(196,245,241,.09);
    border-radius: 99px;
    padding: .32rem .72rem;
    margin-bottom: .75rem;
}
.mp-hero h1 {
    color: #ffffff !important;
    font-size: clamp(1.7rem, 4vw, 2.45rem);
    font-weight: 750;
    line-height: 1.16;
    letter-spacing: -.035em;
    padding: 0;
    margin: 0 0 .65rem;
}
.mp-hero p {
    color: #dcecf7 !important;
    font-size: .95rem;
    line-height: 1.5;
    margin: 0;
}
.mp-form-heading {
    font-weight: 700;
    font-size: 1.18rem;
    letter-spacing: -.02em;
    margin-bottom: .1rem;
}
[data-testid="stForm"] {
    border: 1px solid rgba(100, 130, 155, .3);
    border-radius: 18px;
    padding: 1.3rem 1.45rem !important;
    box-shadow: 0 7px 23px rgba(25, 50, 80, .06);
}
[data-testid="stTextInput"] input {
    border-radius: 10px;
    font-size: 1.04rem;
}
[class*="st-key-mp_run_"] [data-testid="stFormSubmitButton"] button {
    position: relative;
    background: linear-gradient(110deg, #183c67, #205a82);
    color: #ffffff !important;
    border: 1px solid transparent;
    border-radius: 11px;
    min-height: 48px;
    padding: .68rem 2.6rem .68rem 1.05rem;
    box-shadow: 0 3px 8px rgba(22, 51, 83, .12);
    transition: background-color .18s ease, transform .18s ease, box-shadow .18s ease, border-color .18s ease;
    white-space: normal;
    text-align: left;
    justify-content: flex-start;
}
[class*="st-key-mp_run_"] [data-testid="stFormSubmitButton"] button p {
    color: inherit !important;
    font-weight: 650;
    font-size: .98rem;
    margin: 0;
}
[class*="st-key-mp_run_"] [data-testid="stFormSubmitButton"] button::after {
    content: "\2192";
    position: absolute;
    right: 1.05rem;
    top: 50%;
    transform: translateY(-50%);
    font-size: 1.15rem;
    transition: transform .18s ease;
}
[class*="st-key-mp_run_"] [data-testid="stFormSubmitButton"] button:not(:disabled):hover {
    background: linear-gradient(110deg, #125772, #087d83);
    border-color: #22b0ae;
    color: #ffffff !important;
    transform: translateY(-2px);
    box-shadow: 0 7px 16px rgba(13, 114, 122, .24);
}
[class*="st-key-mp_run_"] [data-testid="stFormSubmitButton"] button:not(:disabled):hover::after {
    transform: translate(3px, -50%);
}
[class*="st-key-mp_run_"] [data-testid="stFormSubmitButton"] button:focus-visible {
    outline: 3px solid #24b8c1;
    outline-offset: 3px;
}
[class*="st-key-mp_run_"] [data-testid="stFormSubmitButton"] button:not(:disabled):active {
    transform: translateY(0);
}
[class*="st-key-mp_run_"] [data-testid="stFormSubmitButton"] button:disabled { opacity: .58; }
/* Inline result card and compact dismiss button. */
.st-key-mp_result_card {
    border-color: rgba(23, 107, 117, .40) !important;
    border-radius: 13px !important;
}
.st-key-mp_result_card [data-testid="stFormSubmitButton"] button {
    min-height: 32px;
    min-width: 32px;
    padding: .15rem .55rem;
    font-size: 1.25rem;
    border-radius: 8px;
    box-shadow: none;
    transition: background-color .15s ease, color .15s ease;
}
.st-key-mp_result_card [data-testid="stFormSubmitButton"] button:hover {
    background-color: rgba(23, 107, 117, .12);
    color: #17808b;
}

[data-testid="stMetric"] {
    border: 1px solid rgba(100, 130, 155, .3);
    border-radius: 14px;
    padding: 1rem 1.2rem;
    box-shadow: 0 4px 15px rgba(25, 50, 80, .06);
}
[data-testid="stExpander"] details { border-radius: 12px; }
@media (max-width: 600px) {
    .block-container { padding-top: 2.8rem; padding-left: 1rem; padding-right: 1rem; }
    .mp-hero { padding: 1.25rem; border-radius: 15px; }
    [data-testid="stForm"] { padding: 1rem !important; }
}
@media (prefers-reduced-motion: reduce) {
    [class*="st-key-mp_run_"] [data-testid="stFormSubmitButton"] button,
    [class*="st-key-mp_run_"] [data-testid="stFormSubmitButton"] button::after { transition: none !important; }
    [class*="st-key-mp_run_"] [data-testid="stFormSubmitButton"] button:not(:disabled):hover { transform: none; }
}
</style>''', unsafe_allow_html=True)

st.markdown('''<div class="mp-hero">
    <span class="mp-eyebrow">COMPOSITION-BASED MACHINE LEARNING</span>
    <h1>Magnetic Property Prediction<br>from Chemical Composition</h1>
    <p>Pretrained global Extra Trees models for magnetic ordering and transition temperatures.</p>
</div>''', unsafe_allow_html=True)
st.write('Enter the chemical formula of a material and select the required prediction. For known magnetic ordering, select Curie or Néel temperature. If the ordering is unknown, the third option predicts FM or AFM first and then automatically predicts the corresponding transition temperature.')

def clear_inline_result():
    # Only the small result dictionary is removed; no model is loaded here.
    st.session_state.pop("mp_inline_result", None)


def calculate_inline_result(formula, key):
    with st.spinner("Checking the formula and calculating the prediction. Please wait...", show_time=True):
        try:
            label, ordering, temperature = get_predictor().predict(formula, key)
            result = {"label": label, "ordering": ordering, "temperature": temperature}
        except InvalidFormula as exc:
            result = {"error": f"Invalid chemical formula: {exc}"}
        except Exception as exc:
            result = {"error": f"Prediction unavailable: {exc}"}
    return {"key": key, "formula": formula, **result}


def render_inline_result(result):
    with st.container(border=True, key="mp_result_card"):
        heading, close = st.columns([8, 1], vertical_alignment="center")
        with heading:
            st.markdown("**Prediction results**")
        with close:
            st.form_submit_button(
                "×", key="mp_dismiss_result", help="Dismiss prediction result",
                on_click=clear_inline_result, use_container_width=True
            )
        if "error" in result:
            st.error(result["error"])
            return
        formula = result["formula"]
        label = result["label"]
        ordering = result["ordering"]
        temperature = result["temperature"]
        st.write(f"**Chemical formula:** {formula}")
        name = {"FM": "Ferromagnetic (FM)", "AFM": "Antiferromagnetic (AFM)"}[label]
        st.write(f"**Magnetic ordering:** {name}" + (" (predicted)" if ordering else " (user supplied)"))
        if ordering:
            st.write(f"**Classifier probability for {label}:** {ordering['confidence']:.1%}")
        metric_label = "Predicted Curie temperature" if label == "FM" else "Predicted Néel temperature"
        symbol = "C" if label == "FM" else "N"
        st.markdown(f"**{metric_label} (T<sub>{symbol}</sub>)**", unsafe_allow_html=True)
        st.metric(metric_label, f"{temperature['value_K']:.1f} K", label_visibility="collapsed")
        notices = (ordering.get("warnings", []) if ordering else []) + temperature.get("warnings", [])
        for notice in dict.fromkeys(notices):
            st.warning(notice)


with st.form("prediction", enter_to_submit=False):
    st.markdown(
        '<div class="mp-form-heading">Material input &amp; prediction</div>',
        unsafe_allow_html=True
    )
    formula = st.text_input(
        "Chemical formula",
        value="La0.7Sr0.3MnO3",
        max_chars=500,
        help="Use the correct capitalisation of element symbols. Decimal stoichiometries and brackets are supported."
    )
    st.caption("Examples: La0.7Sr0.3MnO3, NiO, Nd2Fe14B, LaFeO3, (La0.2Nd0.8)0.7Sr0.3MnO3")
    st.markdown("**Select the required prediction:**")

    st.markdown("**Curie temperature (T<sub>C</sub>)**", unsafe_allow_html=True)
    st.caption("For ferromagnetic (FM) materials.")
    with st.container(key="mp_run_curie"):
        curie = st.form_submit_button("Predict Curie temperature", key="mp_curie", use_container_width=True)
    curie_slot = st.container()

    st.markdown("**Néel temperature (T<sub>N</sub>)**", unsafe_allow_html=True)
    st.caption("For antiferromagnetic (AFM) materials.")
    with st.container(key="mp_run_neel"):
        neel = st.form_submit_button("Predict Néel temperature", key="mp_neel", use_container_width=True)
    neel_slot = st.container()

    st.markdown("**Magnetic ordering and transition temperature**")
    st.caption("For materials with unknown magnetic ordering. Predicts FM or AFM first, then automatically predicts the corresponding Curie or Néel temperature.")
    with st.container(key="mp_run_classifier"):
        classifier = st.form_submit_button("Predict magnetic ordering and transition temperature", key="mp_classifier", use_container_width=True)
    classifier_slot = st.container()

    slots = {"curie": curie_slot, "neel": neel_slot, "classifier": classifier_slot}
    key = "curie" if curie else "neel" if neel else "classifier" if classifier else None

    # A new prediction replaces the previous result. A dismiss click or other
    # rerun does not execute the prediction backend.
    if key is not None:
        clear_inline_result()
        with slots[key]:
            result = calculate_inline_result(formula, key)
            st.session_state["mp_inline_result"] = result
            render_inline_result(result)
    else:
        result = st.session_state.get("mp_inline_result")
        if result is not None:
            if result["formula"] != formula:
                clear_inline_result()
            else:
                with slots[result["key"]]:
                    render_inline_result(result)

with st.expander("About the machine-learning models"):
    st.markdown("""
| Magnetic property | Pretrained global model | Selected descriptors |
|---|---|---:|
| FM–AFM magnetic ordering | Extra Trees classifier | 78 |
| Curie temperature ($T_C$) | Extra Trees regressor | 88 |
| Néel temperature ($T_N$) | Extra Trees regressor | 106 |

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
