# Multi-Disease Prediction

An educational college group project using Flask, scikit-learn and TensorFlow/Keras to demonstrate classification from tabular health features and medical images. Not clinically validated; not for diagnosis or treatment.

## Features
- Tabular classification: diabetes, breast cancer, heart, kidney and liver disease.
- Image classification: malaria blood-cell microscopy and pneumonia chest X-rays.
- Flask forms and result pages; saved models in `models/`.

## Repository layout
- `app.py`: web routes and inference.
- `templates/`, `static/`: web interface.
- `models/`: application model artifacts.
- Root notebooks and `malaria.py`: training experiments.
- `dataset.txt`: original dataset references. The large malaria training image collection is not included.

## Running locally
The original environment specifies Python 3.6.8 and legacy dependencies in `requirements.txt`. These are obsolete and compatibility has not been verified. Use an isolated environment for historical reproduction, not a public deployment. Install dependencies with `python -m pip install -r requirements.txt`, then run `python app.py` and open `http://127.0.0.1:5000`. Only load trusted pickle/model artifacts. Modernization and reproducibility testing are pending.

## Development roadmap
- Verify dataset licenses and model provenance; document group contributions.
- Replace feature-count dispatch with explicit disease-specific schemas and feature ordering.
- Add input validation, upload limits, safe error handling and regression tests.
- Retrain or migrate legacy models and validate preprocessing and class mappings.
- Modernize dependencies, add CI and container support after compatibility testing.

## Data and limitations
See [dataset references](dataset.txt). Do not submit identifiable patient data. Model accuracy and clinical suitability have not been independently verified. Repository cleanup and this documentation are AI-assisted.
