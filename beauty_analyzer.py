import os
import cv2
import dlib
import numpy as np
from face_math import analyze_face
from model_manager import BASE_DIR, MODEL_FILENAME, ensure_model, get_model_path

_MODEL_PATH = os.path.join(BASE_DIR, MODEL_FILENAME)

_detector = None
_predictor = None


def _init_dlib():
    """Lazy init dlib detector and predictor (avoids crash at import time)."""
    global _detector, _predictor
    if _detector is None:
        _detector = dlib.get_frontal_face_detector()
    if _predictor is None:
        model_path = get_model_path()
        if not os.path.isfile(model_path):
            model_path = ensure_model()
        _predictor = dlib.shape_predictor(model_path)


def get_detector():
    """Return dlib face detector (lazy init)."""
    _init_dlib()
    return _detector


def get_predictor():
    """Return dlib shape predictor (lazy init)."""
    _init_dlib()
    return _predictor


def preprocess_image(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    img = cv2.filter2D(img, -1, kernel)
    return img


def analyze_image_bytes(image_bytes, gender="male", face_index=None):
    """Decode and analyze an image directly from in-memory bytes (zero disk writes)."""
    buf = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid or unreadable image file")

    img = preprocess_image(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    det = get_detector()
    pred = get_predictor()
    faces = det(gray, 1)
    total_faces = len(faces)

    if total_faces == 0:
        return None, img, 0

    results = []
    for face in faces:
        landmarks = pred(gray, face)
        points = [(landmarks.part(i).x, landmarks.part(i).y) for i in range(68)]
        bbox = (face.left(), face.top(), face.right(), face.bottom())
        analysis = analyze_face(points, gender, bbox)
        face_data = {
            "landmarks": points,
            "analysis": analysis,
            "bbox": bbox,
        }
        results.append(face_data)

    # Always return consistent structure: (results_list, img, total_faces)
    # When face_index is given, return just that single face (but always as a list
    # for consistent handling in app.py)
    if face_index is not None:
        if face_index < 0 or face_index >= total_faces:
            raise IndexError(
                f"face_index {face_index} out of range (0..{total_faces - 1})"
            )
        return [results[face_index]], img, total_faces
    return results, img, total_faces


def analyze_image(image_path, gender="male", face_index=None):
    """Analyze an image file from disk (delegates to in-memory analyze_image_bytes)."""
    with open(image_path, "rb") as fh:
        data = fh.read()
    return analyze_image_bytes(data, gender=gender, face_index=face_index)
