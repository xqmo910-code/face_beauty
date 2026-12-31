"""
Regression test suite for Face Beauty Analyzer (runs with python3 test_face_beauty.py or pytest).
Covers all 6 reported issues: privacy/zero-disk, 26-pair symmetry, tilt invariance,
model license docs, golden ratio (1.618), and .env PORT loading.
"""

import importlib
import io
import math
import os
import shutil
import tempfile
import time
import unittest.mock as mock

import cv2
import numpy as np

import app as app_module
import face_math


def make_symmetric_face(cx=120.0, cy=140.0):
    """Build a mathematically exact left-right symmetric 68-landmark face."""
    p = [(cx, cy)] * 68
    # Jawline (0-16)
    jaw_offsets = [
        (-60, 10), (-52, 28), (-42, 42), (-30, 54), (-16, 62),
        (-45, 35), (-28, 48), (-12, 57),
        (0, 60),
        (12, 57), (28, 48), (45, 35),
        (16, 62), (30, 54), (42, 42), (52, 28), (60, 10),
    ]
    for i, (dx, dy) in enumerate(jaw_offsets):
        p[i] = (cx + dx, cy + dy)

    # Eyebrows (17-26)
    brow_offsets = [
        (-35, -48), (-25, -52), (-15, -54), (-8, -52), (-4, -49),
        (4, -49), (8, -52), (15, -54), (25, -52), (35, -48),
    ]
    for i, (dx, dy) in enumerate(brow_offsets, 17):
        p[i] = (cx + dx, cy + dy)

    # Nose bridge (27-30) & nose base (31-35)
    p[27] = (cx, cy - 30)
    p[28] = (cx, cy - 18)
    p[29] = (cx, cy - 5)
    p[30] = (cx, cy + 5)
    p[31] = (cx - 12, cy + 8)
    p[32] = (cx - 6, cy + 10)
    p[33] = (cx, cy + 12)
    p[34] = (cx + 6, cy + 10)
    p[35] = (cx + 12, cy + 8)

    # Eyes (36-41 left eye, 42-47 right eye) — exact mirror pairs!
    # 36(-46,-30), 37(-41,-35), 38(-31,-35), 39(-26,-30), 40(-31,-25), 41(-41,-25)
    # 42(+26,-30), 43(+31,-35), 44(+41,-35), 45(+46,-30), 46(+41,-25), 47(+31,-25)
    eye_offsets = {
        36: (-46, -30), 37: (-41, -35), 38: (-31, -35), 39: (-26, -30), 40: (-31, -25), 41: (-41, -25),
        42: (26, -30),  43: (31, -35),  44: (41, -35),  45: (46, -30),  46: (41, -25),  47: (31, -25),
    }
    for idx, (dx, dy) in eye_offsets.items():
        p[idx] = (cx + dx, cy + dy)

    # Mouth outer lip (48-54)
    mouth_offsets = [
        (-22, 30), (-16, 26), (-8, 24), (0, 23), (8, 24), (16, 26), (22, 30),
    ]
    for i, (dx, dy) in enumerate(mouth_offsets, 48):
        p[i] = (cx + dx, cy + dy)

    # Inner lip (60-67)
    inner_lip = {
        60: (-14, 30), 61: (-6, 28), 62: (0, 27), 63: (6, 28), 64: (14, 30),
        65: (8, 33), 66: (0, 34), 67: (-8, 33),
    }
    for idx, (dx, dy) in inner_lip.items():
        p[idx] = (cx + dx, cy + dy)

    bbox = (cx - 65.0, cy - 65.0, cx + 65.0, cy + 65.0)
    return p, bbox


def rotate_points(points, angle_deg, cx=120.0, cy=140.0):
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    return [
        (cx + (x - cx) * ca - (y - cy) * sa, cy + (x - cx) * sa + (y - cy) * ca)
        for x, y in points
    ]


# ── Issue 2: Perfect symmetry must score 100.0 (fixed 5 eye pairs) ──

def test_perfect_symmetric_face_scores_100():
    pts, bbox = make_symmetric_face()
    sym = face_math.calc_symmetry(pts)
    scores = face_math.analyze_face(pts, "male", bbox)
    assert sym == 100.0, f"Expected 100.0 symmetry, got {sym}"
    assert scores["symmetry_score"] == 100.0, scores
    assert scores["eye_symmetry_score"] == 100.0, scores


def test_asymmetric_eye_detected_properly():
    pts, bbox = make_symmetric_face()
    # Shift right eye (42..47) down by 10 px -> must lower both eye_symmetry and symmetry
    for i in range(42, 48):
        pts[i] = (pts[i][0], pts[i][1] + 10.0)
    scores = face_math.analyze_face(pts, "male", bbox)
    assert scores["symmetry_score"] < 95.0, scores
    assert scores["eye_symmetry_score"] < 25.0, scores

    # Shift right jaw/eye horizontally -> must strongly lower symmetry_score
    pts2, bbox2 = make_symmetric_face()
    for idx in (45, 46, 14, 15, 16, 12, 11):
        pts2[idx] = (pts2[idx][0] + 12.0, pts2[idx][1])
    scores2 = face_math.analyze_face(pts2, "male", bbox2)
    assert scores2["symmetry_score"] < 95.0, scores2


# ── Issue 3: Head tilt (10 deg, -15 deg, 25 deg) must NOT drop scores ──

def test_head_tilt_invariance_for_symmetric_and_asymmetric_faces():
    pts, bbox = make_symmetric_face()
    base = face_math.analyze_face(pts, "male", bbox)
    for angle in (10.0, -10.0, 25.0):
        rpts = rotate_points(pts, angle)
        tilted = face_math.analyze_face(rpts, "male", bbox)
        assert tilted["eye_symmetry_score"] == 100.0, f"Tilt {angle} deg gave eye_symmetry={tilted}"
        assert tilted["symmetry_score"] == 100.0, f"Tilt {angle} deg gave symmetry={tilted}"
        assert abs(tilted["overall_score"] - base["overall_score"]) < 0.2, (angle, base, tilted)

    # Also verify an asymmetric face rotated by 10 deg preserves its score!
    apts, abbox = make_symmetric_face()
    apts[16] = (apts[16][0] + 15.0, apts[16][1] - 4.0)
    apts[45] = (apts[45][0], apts[45][1] + 5.0)
    abase = face_math.analyze_face(apts, "male", abbox)
    arpts = rotate_points(apts, 10.0)
    arot = face_math.analyze_face(arpts, "male", abbox)
    for key in abase:
        assert abs(arot[key] - abase[key]) < 0.3, f"{key} changed under 10 deg tilt: {abase[key]} vs {arot[key]}"


# ── Issue 5: Golden Ratio (1.618) explicitly computed & documented ──

def test_golden_ratio_score_present_and_uses_1_618():
    pts, bbox = make_symmetric_face()
    male_scores = face_math.analyze_face(pts, "male", bbox)
    female_scores = face_math.analyze_face(pts, "female", bbox)
    assert "golden_ratio_score" in male_scores
    assert "golden_ratio_score" in female_scores
    assert male_scores["golden_ratio_score"] == female_scores["golden_ratio_score"]
    assert 0.0 <= male_scores["golden_ratio_score"] <= 100.0
    assert abs(face_math.GOLDEN_RATIO - 1.61803398875) < 1e-9
    # Verify ratio_score directly against 1.618 gives 100.0 at exact Phi
    assert face_math.ratio_score(1.61803398875, face_math.GOLDEN_RATIO, 0.6) == 100.0

    readme = open(os.path.join(os.path.dirname(__file__), "README.md"), encoding="utf-8").read()
    assert "Imperial College London" in readme
    assert "iBUG 300-W" in readme
    assert "commercial" in readme.lower()


# ── Issue 1: Zero disk writes & expired legacy files rejected ──

def test_analyze_never_writes_to_disk_and_returns_data_url():
    tmp_uploads = tempfile.mkdtemp(prefix="fb-uploads-")
    try:
        app_module.app.config["UPLOAD_FOLDER"] = tmp_uploads
        client = app_module.app.test_client()

        # Create a valid synthetic JPEG in memory (no face -> 400 when model exists, 503 when missing in CI)
        img = np.zeros((120, 120, 3), dtype=np.uint8)
        ok, buf = cv2.imencode(".png", img)
        assert ok
        data_bytes = buf.tobytes()

        old_auto = os.environ.get("AUTO_DOWNLOAD_MODEL")
        os.environ["AUTO_DOWNLOAD_MODEL"] = "0"
        try:
            resp = client.post(
                "/analyze",
                data={"file": (io.BytesIO(data_bytes), "yüz.png"), "gender": "male"},
                content_type="multipart/form-data",
            )
            assert resp.status_code in (400, 503), (resp.status_code, resp.get_json())
            # ZERO files written to uploads/!
            assert os.listdir(tmp_uploads) == []
        finally:
            if old_auto is None:
                os.environ.pop("AUTO_DOWNLOAD_MODEL", None)
            else:
                os.environ["AUTO_DOWNLOAD_MODEL"] = old_auto

        # Now mock analyze_image_bytes to return a synthetic face and verify data URL + ZERO disk writes
        pts, bbox = make_symmetric_face()
        fake_face = [{"landmarks": pts, "analysis": face_math.analyze_face(pts, "male", bbox), "bbox": bbox}]
        canvas = np.zeros((260, 260, 3), dtype=np.uint8)
        with mock.patch.object(app_module, "analyze_image_bytes", return_value=(fake_face, canvas, 1)):
            resp2 = client.post(
                "/analyze",
                data={"file": (io.BytesIO(data_bytes), "face.png"), "gender": "male"},
                content_type="multipart/form-data",
            )
            assert resp2.status_code == 200
            body = resp2.get_json()
            assert body["success"] is True
            assert body["image"].startswith("data:image/jpeg;base64,")
            assert resp2.headers.get("Cache-Control") == "no-store, no-cache, must-revalidate, private"
            assert os.listdir(tmp_uploads) == []

        # Verify legacy 2-hour-old file on disk is rejected with 404 and purged
        old_file = os.path.join(tmp_uploads, "marked_legacy.jpg")
        with open(old_file, "wb") as fh:
            fh.write(data_bytes)
        two_hours_ago = time.time() - 7200
        os.utime(old_file, (two_hours_ago, two_hours_ago))
        app_module.UPLOAD_RETENTION_SECONDS = 600
        legacy_resp = client.get("/uploads/marked_legacy.jpg")
        assert legacy_resp.status_code == 404
        assert not os.path.exists(old_file)
    finally:
        shutil.rmtree(tmp_uploads, ignore_errors=True)


# ── Issue 6: .env is loaded properly (PORT=5999) ──

def test_dotenv_loading_reads_port_5999():
    tmp_dir = tempfile.mkdtemp(prefix="fb-env-")
    env_file = os.path.join(tmp_dir, ".env")
    try:
        with open(env_file, "w", encoding="utf-8") as fh:
            fh.write("# test env\r\nPORT=5999\r\nHOST=\"127.0.0.1\"\r\nFLASK_DEBUG=0\r\n")
        clean_env = {k: v for k, v in os.environ.items() if k not in ("PORT", "HOST", "FLASK_DEBUG")}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            app_module.load_dotenv(extra_paths=[env_file])
            host, port, debug = app_module.get_server_config()
            assert host == "127.0.0.1"
            assert port == 5999
            assert debug is False
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    tests = [
        test_perfect_symmetric_face_scores_100,
        test_asymmetric_eye_detected_properly,
        test_head_tilt_invariance_for_symmetric_and_asymmetric_faces,
        test_golden_ratio_score_present_and_uses_1_618,
        test_analyze_never_writes_to_disk_and_returns_data_url,
        test_dotenv_loading_reads_port_5999,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"ALL {len(tests)} FACE_BEAUTY REGRESSION TESTS PASSED!")
