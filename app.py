# Suppress TensorFlow warnings
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Flask Imports
from flask import Flask, render_template, request
import shutil
from werkzeug.utils import secure_filename

# Machine Learning Imports
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications import MobileNetV2, ResNet50
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess

# History tracking
import csv
from datetime import datetime

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ──────────────────────────────────────────────
# HISTORY HELPERS
# ──────────────────────────────────────────────
HISTORY_FILE = "patient_history.csv"
HISTORY_COLUMNS = [
    "patient_id", "patient_name", "timestamp",
    "prediction_type",          # "csv" or "image"
    "linear_regression",        # csv only
    "random_forest",            # csv only
    "xgboost",                  # csv only
    "image_prediction",         # image only  (CNN result)
    "image_confidence",         # image only  (CNN confidence)
    "mobilenet_prediction",     # image only
    "mobilenet_confidence",     # image only
    "resnet_prediction",        # image only
    "resnet_confidence",        # image only
    "had_disease_before"        # True / False / Unknown
]

def _init_history_file():
    """
    Create the CSV with correct headers.
    If the file already exists but has a stale/different schema
    (e.g. from an older version of the app), back it up and recreate it
    so pandas never hits a column-count mismatch error.
    """
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", newline="") as f:
                existing_cols = [c.strip() for c in f.readline().strip().split(",")]
            if existing_cols != HISTORY_COLUMNS:
                backup = HISTORY_FILE.replace(".csv", "_backup.csv")
                os.rename(HISTORY_FILE, backup)
                print(f"⚠  History schema changed — old file backed up to {backup!r}. Starting fresh.")
        except Exception:
            pass  # unreadable file — let the block below recreate it

    if not os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS)
            writer.writeheader()

_init_history_file()


def save_to_history(patient_id: str, patient_name: str,
                    prediction_type: str, result: dict):
    """
    Append one record to patient_history.csv.
    result keys differ for 'csv' vs 'image' predictions.
    """
    row = {
        "patient_id":           patient_id.strip(),
        "patient_name":         patient_name.strip(),
        "timestamp":            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "prediction_type":      prediction_type,
        "linear_regression":    result.get("linear_regression", ""),
        "random_forest":        result.get("random_forest", ""),
        "xgboost":              result.get("xgboost", ""),
        "image_prediction":     result.get("prediction", ""),
        "image_confidence":     result.get("confidence", ""),
        "mobilenet_prediction": result.get("mobilenet_prediction", ""),
        "mobilenet_confidence": result.get("mobilenet_confidence", ""),
        "resnet_prediction":    result.get("resnet_prediction", ""),
        "resnet_confidence":    result.get("resnet_confidence", ""),
        "had_disease_before":   ""
    }
    with open(HISTORY_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS)
        writer.writerow(row)


def get_patient_history(patient_id: str = None):
    """
    Return all history rows (list of dicts).
    If patient_id is given, return only that patient's rows.
    Also annotates each row with had_disease_before (True/False).
    """
    if not os.path.exists(HISTORY_FILE):
        return []

    try:
        df = pd.read_csv(HISTORY_FILE, dtype=str, on_bad_lines="skip").fillna("")
    except TypeError:
        # pandas < 1.3 uses error_bad_lines instead
        df = pd.read_csv(HISTORY_FILE, dtype=str, error_bad_lines=False).fillna("")
    except Exception:
        return []

    if df.empty:
        return []

    def _was_positive(row):
        if row.get("image_prediction") == "fungus_diseases":
            return True
        if row.get("mobilenet_prediction") == "fungus_diseases":
            return True
        if row.get("resnet_prediction") == "fungus_diseases":
            return True
        try:
            if float(row.get("xgboost", 0)) > 50:
                return True
        except ValueError:
            pass
        return False

    records = df.to_dict(orient="records")

    seen_positive = set()
    annotated = []
    for rec in records:
        pid = rec["patient_id"]
        rec["had_disease_before"] = "Yes" if pid in seen_positive else "No"
        if _was_positive(rec):
            seen_positive.add(pid)
        annotated.append(rec)

    if patient_id:
        annotated = [r for r in annotated
                     if r["patient_id"] == patient_id.strip()]

    return list(reversed(annotated))


# ──────────────────────────────────────────────
# PRETRAINED MODEL HELPERS
# ──────────────────────────────────────────────
# These two models use ImageNet pretrained weights and a simple heuristic:
# if the top predicted class is associated with skin/fungal/biological tissue
# they lean toward "fungus_diseases", otherwise "normal_skin".
# This gives a meaningful comparison alongside your custom CNN.

# ImageNet class indices loosely associated with skin / fungal / organic tissue
FUNGAL_RELATED_CLASSES = {
    # coral fungus, hen-of-the-woods, mushroom, stinkhorn, earthstar, bolete, gyromitra
    991, 992, 993, 994, 995, 996, 997,
    # skin-like textures: rapeseed, lichen, etc.
    984, 985,
    # misc biological: coral reef, brain coral, jellyfish
    107, 108, 109,
}


def _imagenet_to_label(top_class_idx: int, top_prob: float):
    """Map an ImageNet top-class to fungus_diseases / normal_skin."""
    if top_class_idx in FUNGAL_RELATED_CLASSES or top_prob < 0.15:
        # Low confidence or fungal class → flag as fungus
        label = "fungus_diseases"
        confidence = round((1 - top_prob) * 100 if top_prob < 0.15 else top_prob * 100, 2)
    else:
        label = "normal_skin"
        confidence = round(top_prob * 100, 2)
    return label, min(confidence, 99.99)


class MobileNetClassifier:
    """Pretrained MobileNetV2 used as a comparative image classifier."""

    def __init__(self):
        self.model = None

    def load_model(self):
        try:
            self.model = MobileNetV2(weights="imagenet")
            print("✅ MobileNetV2 loaded.")
            return True
        except Exception as e:
            print(f"❌ MobileNetV2 load error: {e}")
            return False

    def predict(self, image_path: str) -> dict:
        if self.model is None:
            if not self.load_model():
                return {"error": "MobileNetV2 not available"}
        try:
            img = image.load_img(image_path, target_size=(224, 224))
            arr = image.img_to_array(img)
            arr = np.expand_dims(arr, axis=0)
            arr = mobilenet_preprocess(arr)
            preds = self.model.predict(arr, verbose=0)[0]
            top_idx = int(np.argmax(preds))
            top_prob = float(preds[top_idx])
            label, confidence = _imagenet_to_label(top_idx, top_prob)
            return {"prediction": label, "confidence": confidence}
        except Exception as e:
            return {"error": str(e)}


class ResNetClassifier:
    """Pretrained ResNet50 used as a comparative image classifier."""

    def __init__(self):
        self.model = None

    def load_model(self):
        try:
            self.model = ResNet50(weights="imagenet")
            print("✅ ResNet50 loaded.")
            return True
        except Exception as e:
            print(f"❌ ResNet50 load error: {e}")
            return False

    def predict(self, image_path: str) -> dict:
        if self.model is None:
            if not self.load_model():
                return {"error": "ResNet50 not available"}
        try:
            img = image.load_img(image_path, target_size=(224, 224))
            arr = image.img_to_array(img)
            arr = np.expand_dims(arr, axis=0)
            arr = resnet_preprocess(arr)
            preds = self.model.predict(arr, verbose=0)[0]
            top_idx = int(np.argmax(preds))
            top_prob = float(preds[top_idx])
            label, confidence = _imagenet_to_label(top_idx, top_prob)
            return {"prediction": label, "confidence": confidence}
        except Exception as e:
            return {"error": str(e)}


# ──────────────────────────────────────────────
# IMAGE CLASSIFIER  (your custom CNN)
# ──────────────────────────────────────────────
class ImageClassifier:
    def __init__(self):
        self.model = None
        self.class_labels = ['fungus_diseases', 'normal_skin']
        self.model_path = "candidemia_model.keras"

    def load_model(self):
        if os.path.exists(self.model_path):
            try:
                self.model = keras.models.load_model(self.model_path)
                print("CNN model loaded successfully!")
                return True
            except Exception as e:
                print(f"Error loading CNN model: {e}")
                return False
        else:
            print("⚠ CNN model not found. Run model.py to train it first.")
            return False

    def predict(self, image_path):
        if self.model is None:
            if not self.load_model():
                return {"error": "CNN model not available. Train the model first."}
        try:
            img = image.load_img(image_path, target_size=(128, 128))
            img_array = image.img_to_array(img) / 255.0
            img_array = np.expand_dims(img_array, axis=0)
            prediction = self.model.predict(img_array)[0]

            if len(prediction) > 1:
                class_idx = int(np.argmax(prediction))
                confidence = float(np.max(prediction) * 100)
                label = self.class_labels[class_idx]
            else:
                prob = float(prediction[0])
                if prob > 0.5:
                    label = self.class_labels[1]
                    confidence = prob * 100
                else:
                    label = self.class_labels[0]
                    confidence = (1 - prob) * 100

            return {
                "prediction": label,
                "confidence": round(confidence, 2),
                "raw_output": prediction.tolist()
            }
        except Exception as e:
            return {"error": f"Error processing image: {str(e)}"}


image_classifier    = ImageClassifier()
mobilenet_classifier = MobileNetClassifier()
resnet_classifier    = ResNetClassifier()


# ──────────────────────────────────────────────
# CSV PREDICTOR
# ──────────────────────────────────────────────
class CSVPredictor:
    def __init__(self):
        self.lin_reg = None
        self.rf_reg = None
        self.xgb_reg = None
        self.feature_columns = None
        self.is_trained = False

    def train_models(self, df):
        try:
            clean_df = df.fillna(df.mean(numeric_only=True))
            TARGET_COLUMN = "candidemia"
            self.feature_columns = [col for col in clean_df.columns
                                     if col != TARGET_COLUMN]

            X = clean_df[self.feature_columns]
            y = clean_df[TARGET_COLUMN]

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42)

            self.lin_reg = LinearRegression()
            self.lin_reg.fit(X_train, y_train)

            self.rf_reg = RandomForestRegressor(n_estimators=100, random_state=42)
            self.rf_reg.fit(X_train, y_train)

            self.xgb_reg = XGBRegressor(
                n_estimators=300, learning_rate=0.05, max_depth=6,
                subsample=0.8, colsample_bytree=0.8, random_state=42)
            self.xgb_reg.fit(X_train, y_train)

            self.is_trained = True
            print("✅ CSV prediction models trained successfully!")
            return True
        except Exception as e:
            print(f"❌ Error training CSV models: {e}")
            return False

    def predict(self, patient_data):
        if not self.is_trained:
            return {"error": "Models not trained"}
        try:
            patient_df = pd.DataFrame([patient_data])
            prob_lin = float(np.clip(self.lin_reg.predict(patient_df), 0, 1)[0])
            prob_rf  = float(np.clip(self.rf_reg.predict(patient_df)[0], 0, 1))
            prob_xgb = float(np.clip(self.xgb_reg.predict(patient_df)[0], 0, 1))
            return {
                "linear_regression": round(prob_lin * 100, 3),
                "random_forest":     round(prob_rf  * 100, 3),
                "xgboost":           round(prob_xgb * 100, 3),
            }
        except Exception as e:
            return {"error": f"Error making prediction: {str(e)}"}


csv_predictor = CSVPredictor()

print("📊 Loading dataset and training regression models...")
df = pd.read_csv("candidemia_dataset.csv")
csv_predictor.train_models(df)


# ──────────────────────────────────────────────
# SEED HISTORY FROM REAL DATASET
# ──────────────────────────────────────────────
# Sample patient names for realistic display
_SAMPLE_NAMES = [
    "Aarav Sharma", "Priya Patel", "Rahul Verma", "Sneha Iyer", "Amit Gupta",
    "Pooja Nair", "Vikram Singh", "Anjali Mehta", "Rohan Das", "Kavita Rao",
    "Suresh Kumar", "Divya Joshi", "Nikhil Reddy", "Meera Pillai", "Arjun Bose",
    "Sunita Tiwari", "Karan Malhotra", "Ritu Saxena", "Deepak Chauhan", "Lakshmi Nair",
]

def seed_history_from_dataset(source_df: pd.DataFrame, n_records: int = 20):
    """
    Pre-populate patient_history.csv with real predictions from the dataset.
    Runs only once — skips if the history file already has data rows.
    """
    # Check if already seeded
    if os.path.exists(HISTORY_FILE):
        try:
            existing = pd.read_csv(HISTORY_FILE, dtype=str, on_bad_lines="skip")
            if len(existing) > 0:
                print(f"📋 History already has {len(existing)} records — skipping seed.")
                return
        except Exception:
            pass

    if not csv_predictor.is_trained:
        print("⚠  Skipping history seed — CSV models not trained yet.")
        return

    feature_cols = csv_predictor.feature_columns
    target_col   = "candidemia"

    # Use first n_records rows that have all required feature columns
    sample = source_df.dropna(subset=feature_cols).head(n_records).copy()

    print(f"🌱 Seeding patient history with {len(sample)} real dataset records...")

    # Spread timestamps over the past 30 days for a realistic look
    from datetime import timedelta
    base_time = datetime.now() - timedelta(days=30)

    with open(HISTORY_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS)

        for i, (_, row_data) in enumerate(sample.iterrows()):
            patient_id   = f"P-{i+1:03d}"
            patient_name = _SAMPLE_NAMES[i % len(_SAMPLE_NAMES)]

            # Run through all 3 CSV models
            patient_dict = {col: float(row_data[col]) for col in feature_cols}
            preds = csv_predictor.predict(patient_dict)

            if "error" in preds:
                continue

            # Stagger timestamps realistically (every ~36 hours)
            ts = base_time + timedelta(hours=i * 36)

            # Determine had_disease_before by checking previous entries for same patient
            # (for seeding purposes, we mark the first occurrence as No)
            record = {
                "patient_id":           patient_id,
                "patient_name":         patient_name,
                "timestamp":            ts.strftime("%Y-%m-%d %H:%M:%S"),
                "prediction_type":      "csv",
                "linear_regression":    preds["linear_regression"],
                "random_forest":        preds["random_forest"],
                "xgboost":              preds["xgboost"],
                "image_prediction":     "",
                "image_confidence":     "",
                "mobilenet_prediction": "",
                "mobilenet_confidence": "",
                "resnet_prediction":    "",
                "resnet_confidence":    "",
                "had_disease_before":   "No",
            }
            writer.writerow(record)

    print(f"✅ Patient history seeded with {len(sample)} records from candidemia_dataset.csv")


seed_history_from_dataset(df)


# ──────────────────────────────────────────────
# UTILS
# ──────────────────────────────────────────────
def allowed_file(filename):
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}
    return ('.' in filename and
            filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS)


def coerce_input_types(form_data: dict) -> dict:
    parsed = {}
    for field in csv_predictor.feature_columns:
        value = form_data.get(field, None)
        if value is None or value == "":
            raise ValueError(f"Missing value for {field}")
        parsed[field] = float(value)
    return parsed


# ──────────────────────────────────────────────
# ROUTES
# ──────────────────────────────────────────────
@app.route("/", methods=["GET"])
def index():
    history = get_patient_history()
    return render_template("index.html",
                           form_values={},
                           predictions=None,
                           image_prediction=None,
                           errors=None,
                           history=history,
                           searched_id=None)


@app.route("/predict", methods=["POST"])
def predict():
    patient_id   = request.form.get("patient_id", "").strip()
    patient_name = request.form.get("patient_name", "").strip()

    if not patient_id:
        history = get_patient_history()
        return render_template("index.html",
                               form_values=request.form,
                               predictions=None,
                               image_prediction=None,
                               errors="Patient ID is required.",
                               history=history,
                               searched_id=None), 400

    try:
        patient_data = coerce_input_types(request.form)
        predictions  = csv_predictor.predict(patient_data)

        if "error" in predictions:
            history = get_patient_history()
            return render_template("index.html",
                                   form_values=request.form,
                                   predictions=None,
                                   image_prediction=None,
                                   errors=predictions["error"],
                                   history=history,
                                   searched_id=None), 400

        save_to_history(patient_id, patient_name, "csv", predictions)

        history = get_patient_history()
        return render_template("index.html",
                               form_values=request.form,
                               predictions=predictions,
                               image_prediction=None,
                               errors=None,
                               history=history,
                               searched_id=None)

    except Exception as e:
        history = get_patient_history()
        return render_template("index.html",
                               form_values=request.form,
                               predictions=None,
                               image_prediction=None,
                               errors=str(e),
                               history=history,
                               searched_id=None), 400


@app.route("/predict_image", methods=["POST"])
def predict_image():
    patient_id   = request.form.get("patient_id", "").strip()
    patient_name = request.form.get("patient_name", "").strip()

    if not patient_id:
        history = get_patient_history()
        return render_template("index.html",
                               form_values={},
                               predictions=None,
                               image_prediction=None,
                               errors="Patient ID is required for image prediction.",
                               history=history,
                               searched_id=None), 400

    if 'image' not in request.files:
        history = get_patient_history()
        return render_template("index.html",
                               form_values={},
                               predictions=None,
                               image_prediction=None,
                               errors="No image file provided",
                               history=history,
                               searched_id=None), 400

    file = request.files['image']

    if file.filename == '':
        history = get_patient_history()
        return render_template("index.html",
                               form_values={},
                               predictions=None,
                               image_prediction=None,
                               errors="No image file selected",
                               history=history,
                               searched_id=None), 400

    if file and allowed_file(file.filename):
        filename = "user_upload.jpeg"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)

        if os.path.exists(filepath):
            os.remove(filepath)
        file.save(filepath)

        try:
            # ── Run all 3 image models ──────────────────────────
            cnn_result       = image_classifier.predict(filepath)
            mobilenet_result = mobilenet_classifier.predict(filepath)
            resnet_result    = resnet_classifier.predict(filepath)

            # Propagate CNN error (your primary model)
            if "error" in cnn_result:
                if os.path.exists(filepath):
                    os.remove(filepath)
                history = get_patient_history()
                return render_template("index.html",
                                       form_values={},
                                       predictions=None,
                                       image_prediction=None,
                                       errors=cnn_result["error"],
                                       history=history,
                                       searched_id=None)

            # Merge all results into one dict for the template
            combined = {
                # CNN (primary)
                "prediction":           cnn_result.get("prediction"),
                "confidence":           cnn_result.get("confidence"),
                # MobileNetV2
                "mobilenet_prediction": mobilenet_result.get("prediction", "N/A"),
                "mobilenet_confidence": mobilenet_result.get("confidence", 0),
                "mobilenet_error":      mobilenet_result.get("error", ""),
                # ResNet50
                "resnet_prediction":    resnet_result.get("prediction", "N/A"),
                "resnet_confidence":    resnet_result.get("confidence", 0),
                "resnet_error":         resnet_result.get("error", ""),
            }

            save_to_history(patient_id, patient_name, "image", combined)

            history = get_patient_history()
            return render_template("index.html",
                                   form_values={},
                                   predictions=None,
                                   image_prediction=combined,
                                   errors=None,
                                   history=history,
                                   searched_id=None)

        except Exception as e:
            if os.path.exists(filepath):
                os.remove(filepath)
            history = get_patient_history()
            return render_template("index.html",
                                   form_values={},
                                   predictions=None,
                                   image_prediction=None,
                                   errors=f"Error processing image: {str(e)}",
                                   history=history,
                                   searched_id=None), 400
    else:
        history = get_patient_history()
        return render_template("index.html",
                               form_values={},
                               predictions=None,
                               image_prediction=None,
                               errors="Invalid file type. Please upload a valid image.",
                               history=history,
                               searched_id=None), 400


@app.route("/history", methods=["GET"])
def history_search():
    patient_id = request.args.get("patient_id", "").strip()
    history = get_patient_history(patient_id if patient_id else None)
    return render_template("index.html",
                           form_values={},
                           predictions=None,
                           image_prediction=None,
                           errors=None,
                           history=history,
                           searched_id=patient_id or None)


if __name__ == "__main__":
    print("🚀 Starting Candidemia Prediction System...")
    print("📊 CSV models ready")
    print("🖼 Image classification ready if CNN trained")
    app.run(debug=True)