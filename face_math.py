"""
============================================================
FACE BEAUTY ANALYZER - MATEMATIKSEL HESAPLAMA MODULU
============================================================
Bu modul, yuz uzerindeki 68 landmark noktasini kullanarak
altin oran, simetri ve estetik metriklerini hesaplar.

Kullanilan Kutuphaneler: numpy (vektor/matris islemleri)
============================================================
"""

import numpy as np

# Altin oran sabiti (Fi sayisi)
# Dogada, sanatta ve insan yuzunde estetik olarak kabul edilen
# ideal oran degeridir. 1.61803398875...
GOLDEN_RATIO = 1.61803398875


# ----------------------------------------------------------
# CINSIYETE GORE IDEAL ORANLAR
# ----------------------------------------------------------
# Erkek ve kadin yuzu icin ideal oranlar farklidir.
# Erkeklerde cene daha genis, kaslar daha belirgin,
# kadinlarda gozler daha buyuk, dudaklar daha dolgundur.
# ----------------------------------------------------------

IDEALS = {
    "male": {
        "face_hw": 1.30,        # Yuz bbox_h / yuz genislik (dlib bbox = kas-cene, sac cizgisi YOK)
        "vertical": 1.0,        # Alin-burun / burun-cene (eyebrow-to-nose / nose-to-chin)
        "eye_nose": 1.0,        # Goz arasi / burun genisligi: ~1.0 ideal
        "eye_face": 0.13,       # Goz genisligi / yuz genisligi (~%13)
        "mouth_nose": 1.6,      # Dudak genisligi / burun genisligi: erkekte daha genis agiz
        "mouth_hw": 0.28,       # Dudak yukseklik/genislik: erkekte daha ince dudak
        "jaw_width": 0.80,      # Cene genisligi (5-11) / yuz genisligi (0-16): belirgin cene
        "cheek_ratio": 0.85,    # Elmacik genisligi (2-14) / yuz genisligi (0-16)
    },
    "female": {
        "face_hw": 1.35,        # dlib bbox: kadinda alin daha kisa → oran biraz daha yuksek
        "vertical": 1.0,        # Eyebrow-nose / nose-chin
        "eye_nose": 1.0,        # Goz arasi burun genisligine esit
        "eye_face": 0.14,       # Kadinda gozler daha buyuk -> 0.14
        "mouth_nose": 1.618,    # Altin oran
        "mouth_hw": 0.25,       # Kadinda daha dolgun dudak -> 0.25
        "jaw_width": 0.76,      # Daha sivri cene -> 0.76
        "cheek_ratio": 0.82,    # Daha cikik elmacik kemigi
    }
}


# ----------------------------------------------------------
# YARDIMCI FONKSIYONLAR
# ----------------------------------------------------------

def distance(p1, p2):
    """
    Iki nokta arasi Oklid mesafesini hesaplar.
    p1, p2: (x, y) koordinat tuple'lari
    """
    return np.linalg.norm(np.array(p1) - np.array(p2))


def ratio_score(actual_ratio, ideal=GOLDEN_RATIO, tolerance=0.5):
    """
    Gercek orani ideal oranla karsilastirip 0-100 arasi puan verir.
    
    Parametreler:
        actual_ratio: Olculen gercek oran
        ideal: Hedef ideal oran (varsayilan: altin oran)
        tolerance: Sapma toleransi (dusuk = daha strict puanlama)
    
    Formul:
        diff = |gercek - ideal|
        score = 100 - (diff / tolerance * 100)
        score = max(0, min(100, score))
    
    Ornek:
        Gercek oran: 1.5, Ideal: 1.618, Tolerans: 0.5
        diff = 0.118
        score = 100 - (0.118/0.5 * 100) = 76.4
    """
    if actual_ratio <= 0:
        return 50  # Olcum yapilamadiysa notr puan
    diff = abs(actual_ratio - ideal)
    score = max(0, 100 - (diff / tolerance * 100))
    return round(min(100, score), 1)


# ----------------------------------------------------------
# SIMETRI HESAPLAMA
# ----------------------------------------------------------

def calc_symmetry(points):
    """
    Yuzun sag ve sol tarafinin simetrisini olcer.
    
    Yontem:
        1. Yuzun orta hatti (burun koprusu) referans alinir
        2. Sol ve sag taraftaki es noktalarin orta hatta olan
           uzakliklari karsilastirilir
        3. Farklarin ortalamasi yuz genisligine normalize edilir
           (yuz buyuklugunden bagimsiz puanlama)
    
    Kullanilan noktalar (Dlib 68 landmark):
        Sol: 0,1,2,3,4,17,18,19,20,36,37,38,39,40,41,48,49,31
        Sag: 16,15,14,13,12,26,25,24,23,45,46,47,44,43,42,54,53,35
        Merkez: 27 (burun koprusu)
    """
    left_side = [points[i] for i in [0, 1, 2, 3, 4, 17, 18, 19, 20, 36, 37, 38, 39, 40, 41, 48, 49, 31]]
    right_side = [points[i] for i in [16, 15, 14, 13, 12, 26, 25, 24, 23, 45, 46, 47, 44, 43, 42, 54, 53, 35]]

    # Burun koprusu X koordinati (orta hat)
    center_line = points[27][0]
    # Yuz genisligi (normalizasyon icin)
    face_w = distance(points[0], points[16])

    # Her nokta cifti icin orta hatta olan uzaklik farkini hesapla
    diffs = []
    for l, r in zip(left_side, right_side):
        dist_l = abs(l[0] - center_line)  # Sol noktanin orta hatta uzakligi
        dist_r = abs(r[0] - center_line)  # Sag noktanin orta hatta uzakligi
        diffs.append(abs(dist_l - dist_r))  # Fark (mutlak deger)

    # Ortalama fark, yuz genisligine normalize edilir
    # norm_diff = ortalama_asimetri / yuz_genisligi (0 = mukemmel, ~0.1 = cok asimetrik)
    avg_diff = np.mean(diffs)
    if face_w > 0:
        norm_diff = avg_diff / face_w
        # %1 asimetri = 97, %5 asimetri = 85, %10 asimetri = 70
        score = max(0, 100 - norm_diff * 300)
    else:
        score = 50
    return round(score, 1)


# ----------------------------------------------------------
# ANA ANALIZ FONKSIYONU
# ----------------------------------------------------------

def analyze_face(points, gender="male", bbox=None):
    """
    68 adet Dlib yuz landmark noktasini kullanarak
    10 farkli estetik metrigi hesaplar.
    
    Parametreler:
        points: [(x1,y1), (x2,y2), ...] seklinde 68 nokta listesi
        gender: "male" veya "female"
        bbox: (left, top, right, bottom) — dlib yuz dikdortgeni.
              Forehead dahil tam yuz yuksekligi icin kullanilir.
              None ise eyebrow-to-chin kullanilir (geriye uyumlu).
    
    Hesaplanan Metrikler:
        1. Yuz Sekli Orani: Yuz yukseklik / yuz genislik (ideali altin oran)
        2. Dikey Oran: Kas ustu-burun / burun-cene (ideali altin oran)
        3. Goz-Burun Orani: Goz arasi mesafe / burun genisligi (ideali ~1.0)
        4. Goz Araligi: Goz genisligi / yuz genisligi (ideali ~0.22)
        5. Agiz-Burun Orani: Dudak genisligi / burun genisligi (ideali altin oran)
        6. Dudak Sekli: Dudak yuksekligi / dudak genisligi
        7. Cene Hatti: Cene genisligi / yuz genisligi
        8. Elmacik Kemigi: Cene konturu genisligi / yuz genisligi (68 modelinde elmacik yok)
        9. Yuz Simetrisi: Sag-sol yuz simetrisi
        10. Goz Hizasi: Iki gozun yatay hizalanmasi
    
    Dondurulen: {metrik_adi: puan, ...} sozlugu + overall_score
    """
    results = {}
    ideals = IDEALS.get(gender, IDEALS["male"])

    # ==========================================
    # 68 NOKTADAN KRITIK LANDMARK'LARI SEC
    # ==========================================
    # Dlib 68 nokta indeks referansi:
    #   0-16: Cene hatti (jawline)
    #   17-21: Sol kas (left eyebrow)
    #   22-26: Sag kas (right eyebrow)
    #   27-30: Burun koprusu (nose bridge)
    #   31-35: Burun alti (nose)
    #   36-41: Sol goz (left eye)
    #   42-47: Sag goz (right eye)
    #   48-59: Dis dudak (outer lip)
    #   60-67: Ic dudak (inner lip)

    jaw_left, jaw_right = points[0], points[16]       # Cene uclari
    chin = points[8]                                   # Cene alti
    nose_tip = points[30]                              # Burun ucu
    brow_top = points[19]                              # Sol kas ustu (68 nokta modelinde alin/hairline yok)
    left_eye_inner = points[39]                        # Sol goz ic kose
    right_eye_inner = points[42]                       # Sag goz ic kose
    left_eye_outer = points[36]                        # Sol goz dis kose
    right_eye_outer = points[45]                       # Sag goz dis kose
    mouth_left = points[48]                            # Dudak sol
    mouth_right = points[54]                           # Dudak sag
    mouth_top = points[51]                             # Dudak ust orta
    mouth_bottom = points[57]                          # Dudak alt orta
    nose_left = points[31]                             # Burun sol
    nose_right = points[35]                            # Burun sag
    left_cheek = points[2]                              # Sol cene konturu (68 modelinde gercek elmacik yok)
    right_cheek = points[14]                           # Sag cene konturu (68 modelinde gercek elmacik yok)

    # ==========================================
    # TEMEL OLCUMLER
    # ==========================================
    # Bbox'tan tam yuz yuksekligi (hairline yok, bu yuzden dlib bbox ust sınırı kullanılır)
    # yoksa eyebrow-to-chin kullan (daha dusuk dogruluk)
    if bbox is not None:
        bbox_h = bbox[3] - bbox[1]  # bottom - top
    else:
        bbox_h = distance(brow_top, chin)

    face_w = distance(jaw_left, jaw_right)                 # Yuz genisligi
    nose_w = distance(nose_left, nose_right)               # Burun genisligi
    mouth_w = distance(mouth_left, mouth_right)            # Dudak genisligi

    # ==========================================
    # METRIK 1: YUZ SEKLI ORANI
    # ==========================================
    # Ideal: Yuz yuksekligi / yuz genisligi = altin oran (1.618)
    if face_w > 0:
        results["face_shape_score"] = round(
            ratio_score(bbox_h / face_w, ideals["face_hw"], 0.8), 1
        )
    else:
        results["face_shape_score"] = 50

    # ==========================================
    # METRIK 2: DIKEY ORAN (KAS-BURUN-CENE)
    # ==========================================
    # Ideal: Kas ustu-burun arasi / burun-cene arasi = altin oran
    upper = distance(brow_top, nose_tip)
    lower = distance(nose_tip, chin)
    if lower > 0:
        results["vertical_score"] = round(
            ratio_score(upper / lower, ideals["vertical"], 0.7), 1
        )
    else:
        results["vertical_score"] = 50

    # ==========================================
    # METRIK 3: GOZ-BURUN ORANI
    # ==========================================
    # Ideal: Goz arasi mesafe = burun genisligi (oran ~1.0)
    eye_dist = distance(left_eye_inner, right_eye_inner)
    if nose_w > 0:
        results["eye_nose_score"] = round(
            ratio_score(eye_dist / nose_w, ideals["eye_nose"], 0.35), 1
        )
    else:
        results["eye_nose_score"] = 50

    # ==========================================
    # METRIK 4: GOZ ARALIGI
    # ==========================================
    # Ideal: Goz genisligi / yuz genisligi = 0.21-0.23
    avg_eye_w = (distance(left_eye_outer, left_eye_inner) +
                 distance(right_eye_inner, right_eye_outer)) / 2
    if face_w > 0:
        results["eye_face_score"] = round(
            ratio_score(avg_eye_w / face_w, ideals["eye_face"], 0.12), 1
        )
    else:
        results["eye_face_score"] = 50

    # ==========================================
    # METRIK 5: AGIZ-BURUN ORANI
    # ==========================================
    # Ideal: Dudak genisligi / burun genisligi = altin oran
    if nose_w > 0 and mouth_w > 0:
        results["mouth_nose_score"] = round(
            ratio_score(mouth_w / nose_w, ideals["mouth_nose"], 0.6), 1
        )
    else:
        results["mouth_nose_score"] = 50

    # ==========================================
    # METRIK 6: DUDAK SEKLI
    # ==========================================
    # Ideal: Dudak yuksekligi / dudak genisligi = 0.35-0.40
    mouth_h = distance(mouth_top, mouth_bottom)
    if mouth_w > 0:
        results["mouth_shape_score"] = round(
            ratio_score(mouth_h / mouth_w, ideals["mouth_hw"], 0.2), 1
        )
    else:
        results["mouth_shape_score"] = 50

    # ==========================================
    # METRIK 7: CENE HATTI
    # ==========================================
    # Cene genisligi (5-11) / yuz genisligi (0-16)
    # Daha yuksek = daha genis/genis cene (erkekte ideal 0.83)
    jaw_left = points[5]                               # Sol cene kenari
    jaw_right = points[11]                             # Sag cene kenari
    jaw_w = distance(jaw_left, jaw_right)
    if face_w > 0:
        results["jawline_score"] = round(
            ratio_score(jaw_w / face_w, ideals["jaw_width"], 0.14), 1
        )
    else:
        results["jawline_score"] = 50

    # ==========================================
    # METRIK 8: ELMACIK KEMIGI
    # ==========================================
    # Elmacik genisligi / yuz genisligi
    cheek_w = distance(left_cheek, right_cheek)
    if face_w > 0:
        results["cheekbone_score"] = round(
            ratio_score(cheek_w / face_w, ideals["cheek_ratio"], 0.14), 1
        )
    else:
        results["cheekbone_score"] = 50

    # ==========================================
    # METRIK 9: YUZ SIMETRISI
    # ==========================================
    results["symmetry_score"] = calc_symmetry(points)

    # ==========================================
    # METRIK 10: GOZ HIZASI
    # ==========================================
    # Iki gozun Y koordinatlarinin ortalamasi arasindaki fark
    # Sifir fark = mukemmel yatay hizalama
    left_eye_y = sum(points[i][1] for i in [36, 37, 38, 39, 40, 41]) / 6
    right_eye_y = sum(points[i][1] for i in [42, 43, 44, 45, 46, 47]) / 6
    eye_tilt = abs(left_eye_y - right_eye_y)
    # Normalize tilt by face width so the score is independent of photo size.
    if face_w > 0:
        tilt_ratio = eye_tilt / face_w
        results["eye_symmetry_score"] = round(max(0, 100 - tilt_ratio * 1000), 1)
    else:
        results["eye_symmetry_score"] = 50

    # ==========================================
    # GENEL PUAN HESAPLAMA
    # ==========================================
    # Tum 10 metrigin aritmetik ortalamasi
    all_scores = [v for k, v in results.items() if k.endswith("_score")]
    results["overall_score"] = round(sum(all_scores) / len(all_scores), 1) if all_scores else 50

    return results
