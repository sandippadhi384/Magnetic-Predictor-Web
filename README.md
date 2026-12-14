# Magnetic Property Prediction — Streamlit demonstration

A lightweight Streamlit interface for the original global models. The formula parser, descriptor generation and fitted model loader are copied unchanged from the original FastAPI implementation. This demonstration accepts one formula at a time, and keeps only one model loaded in memory at a time.

## Local test

Use the same Python version and environment as the working FastAPI site. Install `requirements.txt`, put the original three joblib files in `models/`, and run `python -m streamlit run streamlit_app.py`. Optionally run `python -m tools.check_models` to compare stored check examples.

## Community Cloud

Upload the contents of this folder to a separate public GitHub repository, without the model files. In Streamlit Community Cloud, choose that repository, branch `main`, entrypoint `streamlit_app.py`, and the Python version used by the local site (likely 3.13; verify with `python --version`). The app downloads the model files on demand from the original research repository's latest public release. To pin a particular release, replace the empty TAG default in `streamlit_app.py` with the actual release tag or set `MODEL_RELEASE_TAG`. The downloaded model bytes are checked against SHA-256 digests of the three supplied joblib files before deserialization. If the release files are different, verify and update the checksums intentionally; never bypass the check for unknown files.

The free hosting memory allowance may be insufficient even with one model loaded. The dependency environment and cloud predictions must be tested. The app may sleep when inactive. This demo is not the original FastAPI frontend or its batch/API service.
