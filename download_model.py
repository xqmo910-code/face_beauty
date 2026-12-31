#!/usr/bin/env python3
"""
shape_predictor_68_face_landmarks.dat modelini indirir ve hazırlar.

Kullanım (Linux):
    python3 download_model.py

Kullanım (Windows):
    python download_model.py
"""

import logging
import sys

from model_manager import MODEL_URL, download_model, model_exists, get_model_path


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if model_exists():
        print(f"Model zaten mevcut: {get_model_path()}")
        return 0
    print(f"dlib 68 yüz noktası modeli indiriliyor...\nKaynak: {MODEL_URL}")
    try:
        path = download_model()
        print(f"Başarılı: {path}")
        return 0
    except Exception as exc:
        print(f"Model indirilemedi: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
