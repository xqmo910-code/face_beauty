import cv2

KEY_POINTS = {
    "Forehead": 27, "L-Eye": 36, "R-Eye": 45,
    "Nose": 30, "Chin": 8, "L-Lip": 48, "R-Lip": 54,
    "L-Jaw": 0, "R-Jaw": 16, "L-Brow": 19, "R-Brow": 24
}

COLORS = [
    (0, 255, 100),    # yesil
    (255, 100, 0),    # turuncu
    (100, 0, 255),    # mor
    (0, 200, 255),    # mavi
    (255, 0, 150),    # pembe
]

def draw_landmarks(img, face_data, index=0):
    return draw_single_face(img, face_data, COLORS[index % len(COLORS)])

def draw_all_faces(img, faces_data):
    for i, face in enumerate(faces_data):
        color = COLORS[i % len(COLORS)]
        points = face["landmarks"]
        draw_single_face(img, face, color)
        # Yuz numarasi
        x, y = (int(round(v)) for v in points[27])
        cv2.putText(img, f"Face {i+1}", (x - 20, y - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return img

def draw_single_face(img, face_data, color):
    overlay = img.copy()
    points = [(int(round(p[0])), int(round(p[1]))) for p in face_data["landmarks"]]

    for name, idx in KEY_POINTS.items():
        x, y = points[idx]
        cv2.circle(overlay, (x, y), 5, color, -1)
        cv2.putText(overlay, name, (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

    jawline = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16]
    for i in range(len(jawline)-1):
        cv2.line(overlay, points[jawline[i]], points[jawline[i+1]], color, 2)

    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
    return img
