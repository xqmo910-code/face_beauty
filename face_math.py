"""
============================================================
FACE BEAUTY ANALYZER - MATHEMATICAL CALCULATION MODULE
============================================================
Uses 68 dlib facial landmarks to compute aligned facial geometry,
bilateral symmetry, anatomical proportion ratios, and a dedicated
golden-ratio (1.618) comparison score.

All measurements are computed in a canonical upright coordinate
frame after translating and rotating landmarks to correct head
tilt (roll), making scores invariant to position, scale, and tilt.

Libraries: numpy
============================================================
"""

import numpy as np

# Classical golden ratio constant (Phi)
GOLDEN_RATIO = 1.61803398875

# Bilaterally mirrored landmark pairs in dlib's 68-point iBUG layout:
#   Jawline:   (0,16), (1,15), (2,14), (3,13), (4,12), (5,11), (6,10), (7,9)
#   Eyebrows:  (17,26), (18,25), (19,24), (20,23), (21,22)
#   Eyes:      (36,45), (37,44), (38,43), (39,42), (40,47), (41,46)
#   Nose base: (31,35), (32,34)
#   Mouth:     (48,54), (49,53), (50,52)
SYMMETRY_PAIRS = (
    (0, 16), (1, 15), (2, 14), (3, 13), (4, 12), (5, 11), (6, 10), (7, 9),
    (17, 26), (18, 25), (19, 24), (20, 23), (21, 22),
    (36, 45), (37, 44), (38, 43), (39, 42), (40, 47), (41, 46),
    (31, 35), (32, 34),
    (48, 54), (49, 53), (50, 52),
)

# Anatomical reference ratios (separate from the classical 1.618 golden ratio)
IDEALS = {
    "male": {
        "face_hw": 1.30,        # Face bbox height / jaw width (dlib bbox excludes hairline)
        "vertical": 1.0,        # Eyebrow-to-nose / nose-to-chin
        "eye_nose": 1.0,        # Inner eye distance / nose width
        "eye_face": 0.13,       # Eye width / face width
        "mouth_nose": 1.60,     # Mouth width / nose width (male reference)
        "mouth_hw": 0.28,       # Lip height / lip width
        "jaw_width": 0.80,      # Jaw width (5-11) / face width (0-16)
        "cheek_ratio": 0.85,    # Cheek contour (2-14) / face width (0-16)
    },
    "female": {
        "face_hw": 1.35,        # Face bbox height / jaw width (female reference)
        "vertical": 1.0,        # Eyebrow-to-nose / nose-to-chin
        "eye_nose": 1.0,        # Inner eye distance / nose width
        "eye_face": 0.14,       # Eye width / face width
        "mouth_nose": GOLDEN_RATIO,  # Classical golden ratio (1.618)
        "mouth_hw": 0.25,       # Lip height / lip width
        "jaw_width": 0.76,      # Jaw width / face width
        "cheek_ratio": 0.82,    # Cheek contour / face width
    },
}


# ----------------------------------------------------------
# HELPER FUNCTIONS
# ----------------------------------------------------------

def distance(p1, p2):
    """Euclidean distance between two (x, y) points."""
    return float(np.linalg.norm(np.asarray(p1, dtype=np.float64) - np.asarray(p2, dtype=np.float64)))


def ratio_score(actual_ratio, ideal=GOLDEN_RATIO, tolerance=0.5):
    """Score how close actual_ratio is to ideal on a 0-100 scale."""
    if actual_ratio <= 0:
        return 50.0
    diff = abs(actual_ratio - ideal)
    score = max(0.0, 100.0 - (diff / tolerance * 100.0))
    return round(min(100.0, score), 1)


# ----------------------------------------------------------
# CANONICAL FACE ALIGNMENT (ROLL / TILT NORMALIZATION)
# ----------------------------------------------------------

def align_landmarks(points, bbox=None):
    """
    Translate and rotate the 68 facial landmarks into a canonical upright
    coordinate frame before measurement so head tilt (e.g. 10 deg roll)
    does not artificially penalize symmetry, eye alignment, or proportions.

    Returns:
        (aligned_points, aligned_bbox)
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape != (68, 2) or not np.all(np.isfinite(pts)):
        return list(points), bbox

    left_eye_center = pts[36:42].mean(axis=0)
    right_eye_center = pts[42:48].mean(axis=0)
    eye_midpoint = 0.5 * (left_eye_center + right_eye_center)
    chin = pts[8]

    # Primary vertical axis: midpoint between eyes -> chin tip (8)
    origin = eye_midpoint
    vec = chin - origin
    if np.linalg.norm(vec) < 1e-6 or vec[1] <= 1e-6:
        # Fallback: nose bridge top (27) -> chin tip (8)
        origin = pts[27]
        vec = chin - origin

    if np.linalg.norm(vec) >= 1e-6 and vec[1] > 1e-6:
        # Rotate vertical vector (dx, dy) onto straight down (0, 1)
        angle = float(np.arctan2(vec[0], vec[1]))
    else:
        # Fallback: rotate inter-ocular vector onto horizontal (1, 0)
        eye_vec = right_eye_center - left_eye_center
        if np.linalg.norm(eye_vec) < 1e-6:
            return [(float(p[0]), float(p[1])) for p in pts], bbox
        angle = float(np.arctan2(eye_vec[1], eye_vec[0]))

    cos_a = float(np.cos(-angle))
    sin_a = float(np.sin(-angle))
    rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float64)

    # Row vectors: [x, y] @ rot rotates by -angle
    aligned = (pts - origin) @ rot

    aligned_bbox = None
    if bbox is not None:
        left, top, right, bottom = bbox
        corners = np.array([
            [left, top], [right, top], [right, bottom], [left, bottom],
        ], dtype=np.float64)
        rot_corners = (corners - origin) @ rot
        aligned_bbox = (
            float(rot_corners[:, 0].min()),
            float(rot_corners[:, 1].min()),
            float(rot_corners[:, 0].max()),
            float(rot_corners[:, 1].max()),
        )

    return [(float(p[0]), float(p[1])) for p in aligned], aligned_bbox


# ----------------------------------------------------------
# BILATERAL SYMMETRY CALCULATION
# ----------------------------------------------------------

def _facial_midline_x(points):
    """Compute the horizontal x-coordinate of the facial vertical midline."""
    pts = np.asarray(points, dtype=np.float64)
    eye_mid_x = float(0.5 * (pts[36:42, 0].mean() + pts[42:48, 0].mean()))
    anchors = [
        pts[27, 0],    # nasion (nose bridge top)
        pts[30, 0],    # nose tip
        pts[33, 0],    # subnasale (nose base center)
        pts[8, 0],     # chin center
        eye_mid_x,     # midpoint between left and right eye centers
    ]
    return float(np.mean(anchors))


def calc_symmetry(points, already_aligned=False):
    """
    Measure left-right bilateral facial symmetry across 26 true mirrored
    landmark pairs (including correctly paired eye landmarks 36-41 <-> 45-42).

    Aligns the face to an upright frame first unless already_aligned=True,
    and compares full 2D horizontal reflection distances across the facial
    midline. A perfectly symmetric face scores 100.0.
    """
    aligned = list(points) if already_aligned else align_landmarks(points)[0]

    center_x = _facial_midline_x(aligned)
    face_w = distance(aligned[0], aligned[16])

    if face_w <= 1e-6:
        return 50.0

    diffs = []
    for li, ri in SYMMETRY_PAIRS:
        lx, ly = aligned[li]
        rx, ry = aligned[ri]
        # Reflected left point across x = center_x is (2*center_x - lx, ly)
        err = np.hypot((2.0 * center_x - lx) - rx, ly - ry)
        diffs.append(err)

    avg_diff = float(np.mean(diffs))
    norm_diff = avg_diff / face_w
    score = max(0.0, 100.0 - norm_diff * 300.0)
    return round(min(100.0, score), 1)


# ----------------------------------------------------------
# MAIN ANALYSIS FUNCTION
# ----------------------------------------------------------

def analyze_face(points, gender="male", bbox=None):
    """
    Align the 68 dlib facial landmarks to a canonical upright frame and
    compute 10 geometric/symmetry metrics plus a dedicated golden-ratio
    (1.618) score and overall average score.

    Returns a dictionary of 11 metric scores + overall_score.
    """
    aligned_pts, aligned_bbox = align_landmarks(points, bbox)
    results = {}
    ideals = IDEALS.get(gender, IDEALS["male"])

    jaw_left, jaw_right = aligned_pts[0], aligned_pts[16]
    chin = aligned_pts[8]
    nose_tip = aligned_pts[30]
    brow_top = aligned_pts[19]
    right_brow_top = aligned_pts[24]
    left_eye_inner = aligned_pts[39]
    right_eye_inner = aligned_pts[42]
    left_eye_outer = aligned_pts[36]
    right_eye_outer = aligned_pts[45]
    mouth_left = aligned_pts[48]
    mouth_right = aligned_pts[54]
    mouth_top = aligned_pts[51]
    mouth_bottom = aligned_pts[57]
    nose_left = aligned_pts[31]
    nose_right = aligned_pts[35]
    left_cheek = aligned_pts[2]
    right_cheek = aligned_pts[14]

    # Face height computed from aligned landmarks so axis-aligned dlib bbox
    # inflation under head tilt (e.g. 10 deg roll) does not skew face proportions.
    brow_mid = ((brow_top[0] + right_brow_top[0]) / 2.0,
                (brow_top[1] + right_brow_top[1]) / 2.0)
    brow_to_chin_y = abs(chin[1] - brow_mid[1])
    bbox_h = (brow_to_chin_y * 1.15) if brow_to_chin_y > 0 else distance(brow_mid, chin)

    face_w = distance(jaw_left, jaw_right)
    nose_w = distance(nose_left, nose_right)
    mouth_w = distance(mouth_left, mouth_right)
    mouth_h = distance(mouth_top, mouth_bottom)

    # 1. Face shape ratio
    if face_w > 0:
        results["face_shape_score"] = round(
            ratio_score(bbox_h / face_w, ideals["face_hw"], 0.8), 1
        )
    else:
        results["face_shape_score"] = 50.0

    # 2. Vertical proportion (eyebrow -> nose vs nose -> chin)
    upper = distance(brow_mid, nose_tip)
    lower = distance(nose_tip, chin)
    if lower > 0:
        results["vertical_score"] = round(
            ratio_score(upper / lower, ideals["vertical"], 0.7), 1
        )
    else:
        results["vertical_score"] = 50.0

    # 3. Eye-to-nose ratio
    eye_dist = distance(left_eye_inner, right_eye_inner)
    if nose_w > 0:
        results["eye_nose_score"] = round(
            ratio_score(eye_dist / nose_w, ideals["eye_nose"], 0.35), 1
        )
    else:
        results["eye_nose_score"] = 50.0

    # 4. Eye spacing (eye width / face width)
    avg_eye_w = (distance(left_eye_outer, left_eye_inner) +
                 distance(right_eye_inner, right_eye_outer)) / 2.0
    if face_w > 0:
        results["eye_face_score"] = round(
            ratio_score(avg_eye_w / face_w, ideals["eye_face"], 0.12), 1
        )
    else:
        results["eye_face_score"] = 50.0

    # 5. Mouth-to-nose width ratio
    if nose_w > 0 and mouth_w > 0:
        results["mouth_nose_score"] = round(
            ratio_score(mouth_w / nose_w, ideals["mouth_nose"], 0.6), 1
        )
    else:
        results["mouth_nose_score"] = 50.0

    # 6. Lip shape ratio (lip height / lip width)
    if mouth_w > 0:
        results["mouth_shape_score"] = round(
            ratio_score(mouth_h / mouth_w, ideals["mouth_hw"], 0.2), 1
        )
    else:
        results["mouth_shape_score"] = 50.0

    # 7. Jawline width ratio (points 5-11 / face width 0-16)
    jaw_w = distance(aligned_pts[5], aligned_pts[11])
    if face_w > 0:
        results["jawline_score"] = round(
            ratio_score(jaw_w / face_w, ideals["jaw_width"], 0.14), 1
        )
    else:
        results["jawline_score"] = 50.0

    # 8. Cheek contour ratio (points 2-14 / face width 0-16)
    cheek_w = distance(left_cheek, right_cheek)
    if face_w > 0:
        results["cheekbone_score"] = round(
            ratio_score(cheek_w / face_w, ideals["cheek_ratio"], 0.14), 1
        )
    else:
        results["cheekbone_score"] = 50.0

    # 9. Bilateral facial symmetry (aligned, 26 exact mirrored pairs)
    results["symmetry_score"] = calc_symmetry(aligned_pts, already_aligned=True)

    # 10. Eye horizontal alignment (in canonical upright frame)
    left_eye_y = float(np.mean([aligned_pts[i][1] for i in range(36, 42)]))
    right_eye_y = float(np.mean([aligned_pts[i][1] for i in range(42, 48)]))
    eye_tilt = abs(left_eye_y - right_eye_y)
    if face_w > 0:
        tilt_ratio = eye_tilt / face_w
        results["eye_symmetry_score"] = round(max(0.0, 100.0 - tilt_ratio * 1000.0), 1)
    else:
        results["eye_symmetry_score"] = 50.0

    # 11. Dedicated Golden Ratio (1.618) comparison score
    # Evaluates classical golden-ratio proportions explicitly against Phi (1.618034):
    #   - mouth width / nose width vs 1.618
    #   - face height / face width vs 1.618
    #   - total brow-to-chin height / lower face (nose-to-chin) vs 1.618
    golden_parts = []
    if nose_w > 0 and mouth_w > 0:
        golden_parts.append(ratio_score(mouth_w / nose_w, GOLDEN_RATIO, 0.6))
    if face_w > 0 and bbox_h > 0:
        golden_parts.append(ratio_score(bbox_h / face_w, GOLDEN_RATIO, 0.8))
    brow_to_chin = distance(brow_mid, chin)
    if lower > 0 and brow_to_chin > lower:
        golden_parts.append(ratio_score(brow_to_chin / lower, GOLDEN_RATIO, 0.8))
    results["golden_ratio_score"] = (
        round(float(np.mean(golden_parts)), 1) if golden_parts else 50.0
    )

    all_scores = [v for k, v in results.items() if k.endswith("_score")]
    results["overall_score"] = round(sum(all_scores) / len(all_scores), 1) if all_scores else 50.0

    return results
