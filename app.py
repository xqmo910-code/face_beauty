import base64
import logging
import os
import sys
import time

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
import uuid

import cv2
from flask import Flask, jsonify, render_template, request, send_from_directory

from beauty_analyzer import analyze_image_bytes
from landmark_drawer import draw_all_faces, draw_landmarks
from model_manager import BASE_DIR, ensure_model, get_model_path, model_exists

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


def load_dotenv(extra_paths=None):
    """Load key=value pairs from .env without external dependencies (Linux & Windows safe)."""
    candidates = [os.path.join(BASE_DIR, ".env")]
    cwd_env = os.path.join(os.getcwd(), ".env")
    if os.path.realpath(cwd_env) != os.path.realpath(candidates[0]):
        candidates.append(cwd_env)
    if extra_paths:
        candidates.extend(extra_paths)

    for env_path in candidates:
        if not os.path.isfile(env_path):
            continue
        try:
            with open(env_path, encoding="utf-8-sig") as fh:
                for raw_line in fh:
                    line = raw_line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if line.startswith("export "):
                        line = line[7:].strip()
                    if "=" not in line:
                        continue
                    key, _, val = line.partition("=")
                    key = key.strip()
                    val = val.strip()
                    if not key:
                        continue
                    # Strip inline quotes while preserving '#' inside quotes
                    if (val.startswith('"') and val.endswith('"') and len(val) >= 2) or (
                        val.startswith("'") and val.endswith("'") and len(val) >= 2
                    ):
                        val = val[1:-1]
                    if key not in os.environ:
                        os.environ[key] = val
        except OSError as exc:
            log.warning("Could not read .env (%s): %s", env_path, exc)


# Load .env BEFORE reading any configuration environment variables
load_dotenv()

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

# Legacy retention window for any pre-existing disk files in uploads/
UPLOAD_RETENTION_SECONDS = int(os.environ.get("UPLOAD_RETENTION_SECONDS", "600"))


def cleanup_uploads():
    """Delete any legacy uploaded/processed files on disk older than the retention window."""
    folder = app.config["UPLOAD_FOLDER"]
    if not os.path.isdir(folder):
        return
    cutoff = time.time() - UPLOAD_RETENTION_SECONDS
    for name in os.listdir(folder):
        if name == ".gitkeep":
            continue
        path = os.path.join(folder, name)
        try:
            if os.path.isfile(path) and os.path.getmtime(path) < cutoff:
                os.remove(path)
                log.info("Cleaned up expired upload: %s", name)
        except OSError:
            pass


def allowed(filename):
    return bool(filename) and "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED


def _encode_image_data_url(img):
    """Encode annotated OpenCV image in memory as a JPEG data URL (zero disk writes)."""
    ok, encoded = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("Failed to encode processed image")
    b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    """Server and dlib model readiness check."""
    exists = model_exists()
    return jsonify({
        "status": "ok" if exists else "missing_model",
        "model_ready": exists,
        "model_path": get_model_path(),
    }), (200 if exists else 503)


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    """Hardened legacy endpoint: purge expired files and prevent caching."""
    if filename == ".gitkeep":
        return jsonify({"error": "Not found"}), 404
    folder = app.config["UPLOAD_FOLDER"]
    path = os.path.join(folder, filename)
    if not os.path.isfile(path):
        return jsonify({"error": "Not found"}), 404
    try:
        if UPLOAD_RETENTION_SECONDS <= 0 or (time.time() - os.path.getmtime(path)) >= UPLOAD_RETENTION_SECONDS:
            os.remove(path)
            log.info("Rejected and removed expired upload: %s", filename)
            return jsonify({"error": "File expired and deleted"}), 404
    except OSError:
        return jsonify({"error": "Not found"}), 404

    resp = send_from_directory(folder, filename)
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, private"
    return resp


@app.route("/analyze", methods=["POST"])
def analyze():
    if "file" not in request.files:
        return jsonify({"error": "No file"}), 400
    file = request.files["file"]
    if not file.filename or not allowed(file.filename):
        return jsonify({"error": "Invalid type"}), 400

    face_index_raw = request.form.get("face_index", None)
    if face_index_raw is not None and str(face_index_raw).strip() != "":
        try:
            face_index = int(face_index_raw)
        except (TypeError, ValueError):
            return jsonify({"error": "Invalid face_index"}), 400
    else:
        face_index = None

    # Process completely in memory — original photo is never written to disk
    raw_bytes = file.read()
    if not raw_bytes:
        return jsonify({"error": "Invalid or unreadable image file"}), 400

    gender = request.form.get("gender", "male")

    try:
        results, img, total_faces = analyze_image_bytes(raw_bytes, gender, face_index)
    except ValueError:
        return jsonify({"error": "Invalid or unreadable image file"}), 400
    except FileNotFoundError as e:
        log.error("dlib model missing: %s", e)
        return jsonify({"error": str(e)}), 503
    except IndexError as e:
        log.warning("Invalid face_index: %s", e)
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        log.exception("Analysis failed")
        return jsonify({"error": f"Analysis failed: {str(e)}"}), 500
    finally:
        # Drop raw uploaded bytes from memory immediately after decoding
        del raw_bytes

    if not results:
        log.info("No face detected in uploaded image")
        return jsonify({"error": "No face detected", "total_faces": 0}), 400

    try:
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
        response_data["image"] = _encode_image_data_url(img)
    except Exception as e:
        log.exception("Failed to render or encode result image")
        return jsonify({"error": f"Failed to render processed image: {str(e)}"}), 500
    finally:
        del img

    log.info("Analysis complete in memory (faces=%d, gender=%s)", total_faces, gender)
    resp = jsonify(response_data)
    resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, private"
    return resp


def get_server_config():
    """Resolve Flask host/port/debug from environment (with .env loaded)."""
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "0").strip().lower() in ("1", "true", "yes")
    return host, port, debug


if __name__ == "__main__":
    host, port, debug = get_server_config()
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    cleanup_uploads()

    # Auto-download model on first launch if missing (disable with AUTO_DOWNLOAD_MODEL=0)
    try:
        ensure_model()
    except FileNotFoundError as exc:
        log.warning("%s", exc)

    print(f"Face Beauty Analyzer çalışıyor: http://{host}:{port}")
    app.run(debug=debug, host=host, port=port)
