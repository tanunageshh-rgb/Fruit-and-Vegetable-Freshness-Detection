
from pathlib import Path
import uuid

from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from inference import FreshnessPredictor

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}
MAX_CONTENT_LENGTH = 10 * 1024 * 1024

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.config["UPLOAD_FOLDER"] = str(UPLOAD_DIR)

predictor = None
predictor_error = None

try:
    predictor = FreshnessPredictor(
        checkpoint_path=BASE_DIR / "artifacts" / "best_resnet_partial_finetuning.pth",
        mapping_path=BASE_DIR / "artifacts" / "milestone2_class_mapping.json",
    )
except Exception as exc:
    predictor_error = str(exc)


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = predictor_error

    if request.method == "POST":
        if predictor is None:
            error = "The trained model could not be loaded: " + str(predictor_error)

        elif "image" not in request.files:
            error = "Please choose an image before selecting Analyse freshness."

        else:
            file = request.files["image"]

            if not file or file.filename == "":
                error = "No file was selected. Please choose an image."

            elif not allowed_file(file.filename):
                error = "Unsupported file type. Upload JPG, JPEG, PNG, WEBP or BMP."

            else:
                safe_name = secure_filename(file.filename)
                saved_name = f"{uuid.uuid4().hex}_{safe_name}"
                save_path = UPLOAD_DIR / saved_name

                try:
                    file.save(save_path)
                    result = predictor.predict(save_path)
                    result["image_url"] = f"/static/uploads/{saved_name}"

                except (ValueError, OSError) as exc:
                    error = str(exc)
                    if save_path.exists():
                        save_path.unlink()

                except Exception:
                    error = "The image could not be processed. Please try another image."
                    if save_path.exists():
                        save_path.unlink()

    return render_template("index.html", result=result, error=error)


@app.route("/predict-frame", methods=["POST"])
def predict_frame():
    """Receive a camera frame and return a model prediction."""

    if predictor is None:
        return jsonify({
            "error": "The trained model could not be loaded."
        }), 503

    if "image" not in request.files:
        return jsonify({"error": "No camera frame received."}), 400

    frame = request.files["image"]

    if not frame or frame.filename == "":
        return jsonify({"error": "Empty camera frame."}), 400

    # Save the temporary camera frame so the existing predictor can process it.
    temp_path = UPLOAD_DIR / f"camera_{uuid.uuid4().hex}.jpg"

    try:
        frame.save(temp_path)

        result = predictor.predict(temp_path)

        return jsonify({
            "predicted_class": result["predicted_class"],
            "confidence": result["confidence"],
            "prediction_time_ms": result["prediction_time_ms"],
            "top_predictions": result["top_predictions"],
            "selected_model": result["selected_model"],
        })

    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    except Exception:
        app.logger.exception("Camera prediction failed")
        return jsonify({
            "error": "Could not analyse this camera frame. Please try again."
        }), 500

    finally:
        if temp_path.exists():
            temp_path.unlink()


@app.errorhandler(413)
def too_large(_error):
    return render_template(
        "index.html",
        result=None,
        error="The selected file is too large. Please upload an image smaller than 10 MB.",
    ), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

