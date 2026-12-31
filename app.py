import logging
import os
import time
import uuid

import cv2
from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from beauty_analyzer import analyze_image
from landmark_drawer import draw_all_faces, draw_landmarks
from model_manager import BASE_DIR, ensure_model, get_model_path, model_exists

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)

UPLOAD_FOLDER = os.environ.get("UPLOAD_FOLDER") or os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app = Flask(
    __name__,
    template_folder=os.path.join(BASE_DIR, "templates"),
    static_folder=os.path.join(BASE_DIR, "static"),
)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
ALLOWED = {"png", "jpg", "jpeg", "webp"}

# Processed images are served to the browser after the response, so they cannot
# be deleted instantly. Instead we purge anything older than this window so the
# uploads folder does not accumulate files indefinitely.
UPLOAD_RETENTION_SECONDS = int(os.environ.get("UPLOAD_RETENTION_SECONDS", "600"))  # 10 minutes


def cleanup_uploads():
    """Delete uploaded/processed files older than the retention window."""
    folder = app.config["UPLOAD_FOLDER"]
    if not os.path.isdir(folder):
        return
    cutoff = time.time() - UPLOAD_RETENTION_SECONDS
    for name in os.listdir(folder):
        path = os.path.join(folder, name)
        try:
            if os.path.isfile(path) and os.path.getmtime(path) < cutoff:
                os.remove(path)
                log.info("Cleaned up old upload: %s", name)
        except OSError:
            pass


def allowed(f):
    return bool(f) and "." in f and f.rsplit(".", 1)[1].lower() in ALLOWED


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    """Sunucu ve dlib model durumu kontrolü (Linux/Windows uyumlu)."""
    exists = model_exists()
    return jsonify({
        "status": "ok" if exists else "missing_model",
        "model_ready": exists,
        "model_path": get_model_path(),
    }), (200 if exists else 503)


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


@app.route("/analyze", methods=["POST"])
def analyze():
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400
    file = request.files["file"]
    if not file.filename == "" and not allowed(file.filename):
        return jsonify({"error": "Invalid type"}), 400
    if not file.filename:
        return jsonify({"error": "Invalid type"}), 400

    cleanup_uploads()

    filename = secure_filename(file.filename)
    # Türkçe/Unicode dosya adlarında secure_filename uzantıyı silebildiği için orijinal addan al
    ext = file.filename.rsplit(".", 1)[1].lower() if "." in file.filename else "jpg"
    if ext not in ALLOWED:
        ext = "jpg"
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(filepath)

    gender = request.form.get("gender", "male")
    face_index_raw = request.form.get("face_index", None)

    if face_index_raw is not None:
        try:
            face_index = int(face_index_raw)
        except (TypeError, ValueError):
            try:
                os.remove(filepath)
            except Exception:
                pass
            return jsonify({"error": "Invalid face_index"}), 400
    else:
        face_index = None

    # Reject unreadable/corrupt files before they reach dlib.
    if cv2.imread(filepath) is None:
        try:
            os.remove(filepath)
        except Exception:
            pass
        return jsonify({"error": "Invalid or unreadable image file"}), 400

    try:
        results, img, total_faces = analyze_image(filepath, gender, face_index)
    except FileNotFoundError as e:
        log.error("dlib model missing: %s", e)
        try:
            os.remove(filepath)
        except Exception:
            pass
        return jsonify({"error": str(e)}), 503
    except IndexError as e:
        log.warning("Invalid face_index for %s: %s", unique_name, e)
        try:
            os.remove(filepath)
        except Exception:
            pass
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        log.exception("Analysis failed for %s", unique_name)
        try:
            os.remove(filepath)
        except Exception:
            pass
        return jsonify({"error": f"Analysis failed: {str(e)}"}), 500

    if not results:
        try:
            os.remove(filepath)
        except Exception:
            pass
        log.info("No face detected in %s", unique_name)
        return jsonify({"error": "No face detected", "total_faces": 0}), 400

    out_name = "marked_" + unique_name
    out_path = os.path.join(app.config["UPLOAD_FOLDER"], out_name)

    # Draw landmarks FIRST, then save
    if total_faces == 1 or face_index is not None:
        img = draw_landmarks(img, results[0], face_index if face_index is not None else 0)
        response_data = {
            "success": True,
            "analysis": results[0]["analysis"],
            "total_faces": total_faces,
            "face_index": face_index if face_index is not None else 0,
        }
    else:
        draw_all_faces(img, results)
        analyses = [r["analysis"] for r in results]
        response_data = {
            "success": True,
            "analyses": analyses,
            "total_faces": total_faces,
        }

    if not cv2.imwrite(out_path, img):
        try:
            os.remove(filepath)
        except Exception:
            pass
        return jsonify({"error": "Failed to save processed image"}), 500
    response_data["image"] = "/uploads/" + out_name

    try:
        os.remove(filepath)
    except Exception:
        pass

    log.info("Analysis complete: %s -> %s", unique_name, out_name)
    return jsonify(response_data)


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

    # İlk açılışta model eksikse otomatik indirmeyi dene (AUTO_DOWNLOAD_MODEL=0 ile kapatılabilir)
    try:
        ensure_model()
    except FileNotFoundError as exc:
        log.warning("%s", exc)

    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    print(f"Face Beauty Analyzer çalışıyor: http://{host}:{port}")
    app.run(debug=debug, host=host, port=port)
