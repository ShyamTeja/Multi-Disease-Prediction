from functools import lru_cache
from pathlib import Path
import pickle

from flask import Flask, render_template, request
import numpy as np
from PIL import Image

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024
MODEL_DIR = Path(__file__).resolve().parent / "models"
# Preserve the original form feature order; training compatibility needs verification.
SCHEMAS = {
    "diabetes": [
        "pregnancies",
        "glucose",
        "bloodpressure",
        "skinthickness",
        "insulin",
        "bmi",
        "dpf",
        "age"
    ],
    "breast_cancer": [
        "radius_mean",
        "texture_mean",
        "perimeter_mean",
        "area_mean",
        "smoothness_mean",
        "compactness_mean",
        "concavity_mean",
        "concave_points_mean",
        "symmetry_mean",
        "radius_se",
        "perimeter_se",
        "area_se",
        "compactness_se",
        "concavity_se",
        "concave_points_se",
        "fractal_dimension_se",
        "radius_worst",
        "texture_worst",
        "perimeter_worst",
        "area_worst",
        "smoothness_worst",
        "compactness_worst",
        "concavity_worst",
        "concave_points_worst",
        "symmetry_worst",
        "fractal_dimension_worst"
    ],
    "heart": [
        "age",
        "sex",
        "cp",
        "trestbps",
        "chol",
        "fbs",
        "restecg",
        "thalach",
        "exang",
        "oldpeak",
        "slope",
        "ca",
        "thal"
    ],
    "kidney": [
        "age",
        "bp",
        "al",
        "su",
        "rbc",
        "pc",
        "pcc",
        "ba",
        "bgr",
        "bu",
        "sc",
        "pot",
        "wc",
        "htn",
        "dm",
        "cad",
        "pe",
        "ane"
    ],
    "liver": [
        "Age",
        "Total_Bilirubin",
        "Direct_Bilirubin",
        "Alkaline_Phosphotase",
        "Alamine_Aminotransferase",
        "Aspartate_Aminotransferase",
        "Total_Protiens",
        "Albumin",
        "Albumin_and_Globulin_Ratio",
        "Gender_Male"
    ]
}

@lru_cache(maxsize=7)
def get_model(name):
    if name in SCHEMAS:
        with (MODEL_DIR / (name + ".pkl")).open("rb") as handle:
            return pickle.load(handle)
    from tensorflow.keras.models import load_model
    return load_model(str(MODEL_DIR / (name + ".h5")), compile=False)

def parse_features(form):
    matches = [(name, fields) for name, fields in SCHEMAS.items()
               if set(form.keys()) == set(fields)]
    if len(matches) != 1:
        raise ValueError("Unexpected form fields")
    name, fields = matches[0]
    if any(len(form.getlist(field)) != 1 for field in fields):
        raise ValueError("Duplicate fields")
    values = np.array([float(form[field]) for field in fields], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite input")
    return name, values.reshape(1, -1)

@app.route("/")
def home():
    return render_template('home.html')

@app.route("/diabetes", methods=['GET', 'POST'])
def diabetesPage():
    return render_template('diabetes.html')

@app.route("/cancer", methods=['GET', 'POST'])
def cancerPage():
    return render_template('breast_cancer.html')

@app.route("/heart", methods=['GET', 'POST'])
def heartPage():
    return render_template('heart.html')

@app.route("/kidney", methods=['GET', 'POST'])
def kidneyPage():
    return render_template('kidney.html')

@app.route("/liver", methods=['GET', 'POST'])
def liverPage():
    return render_template('liver.html')

@app.route("/malaria", methods=['GET', 'POST'])
def malariaPage():
    return render_template('malaria.html')

@app.route("/pneumonia", methods=['GET', 'POST'])
def pneumoniaPage():
    return render_template('pneumonia.html')


@app.route("/predict", methods=["POST"])
def predictPage():
    try:
        name, values = parse_features(request.form)
    except (ValueError, TypeError):
        return render_template("home.html", message="Please enter valid numeric data."), 400
    try:
        pred = get_model(name).predict(values)[0]
        return render_template("predict.html", pred=pred)
    except Exception:
        app.logger.exception("Tabular inference failed")
        return render_template("home.html", message="Model unavailable. Please try again later."), 503

def image_prediction(name):
    try:
        upload = request.files.get("image")
        if not upload or not upload.filename:
            raise ValueError("Missing image")
        with Image.open(upload.stream) as image:
            if image.width * image.height > 20000000:
                raise ValueError("Image too large")
            mode = "RGB" if name == "malaria" else "L"
            pixels = np.asarray(image.convert(mode).resize((36, 36)), dtype=np.float64)
        values = pixels.reshape(1, 36, 36, 3 if name == "malaria" else 1)
        if name == "pneumonia":
            values = values / 255.0
    except (OSError, ValueError, Image.DecompressionBombError):
        return render_template(name + ".html", message="Please upload a valid image."), 400
    try:
        pred = int(np.argmax(get_model(name).predict(values)[0]))
        return render_template(name + "_predict.html", pred=pred)
    except Exception:
        app.logger.exception("Image inference failed")
        return render_template(name + ".html", message="Model unavailable."), 503

@app.route("/malariapredict", methods=["POST"])
def malariapredictPage():
    return image_prediction("malaria")

@app.route("/pneumoniapredict", methods=["POST"])
def pneumoniapredictPage():
    return image_prediction("pneumonia")

if __name__ == "__main__":
    app.run()
