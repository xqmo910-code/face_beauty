"""
dlib 68 yüz noktası modeli (shape_predictor_68_face_landmarks.dat) için
platform bağımsız yol çözümleme ve otomatik indirme modülü (Linux & Windows uyumlu).
"""

import bz2
import logging
import os
import shutil
import sys
import urllib.request

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

log = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILENAME = "shape_predictor_68_face_landmarks.dat"
MODEL_URL = "https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"


def get_model_path():
    """Model dosyasının bulunabileceği yolu döndürür (öncelik sırasıyla)."""
    env_path = os.environ.get("DLIB_LANDMARK_MODEL")
    if env_path and os.path.isfile(env_path):
        return env_path

    candidates = [
        os.path.join(BASE_DIR, MODEL_FILENAME),
        os.path.join(BASE_DIR, "models", MODEL_FILENAME),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path

    return candidates[0]


def model_exists():
    """Model dosyası diskte mevcut mu?"""
    return os.path.isfile(get_model_path())


def download_model(dest_path=None, url=MODEL_URL, timeout=120):
    """
    dlib 68 landmark modelini indirir ve .dat.bz2 arşivini açarak kaydeder.
    Hem Linux hem Windows üzerinde harici araç gerektirmeden çalışır.
    """
    target = dest_path or os.path.join(BASE_DIR, MODEL_FILENAME)
    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)

    bz2_tmp = target + ".bz2.tmp"
    dat_tmp = target + ".tmp"

    try:
        log.info("dlib modeli indiriliyor: %s", url)
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "face-beauty-setup/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(bz2_tmp, "wb") as out_f:
            total = int(resp.headers.get("Content-Length") or 0)
            downloaded = 0
            last_pct = -1
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                out_f.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = int(downloaded * 100 / total)
                    if pct >= last_pct + 10:
                        last_pct = pct
                        print(f"  İndiriliyor... %{pct} ({downloaded // (1024 * 1024)} MB)", flush=True)

        print("  Arşiv açılıyor (bz2)...", flush=True)
        with bz2.open(bz2_tmp, "rb") as src, open(dat_tmp, "wb") as dst:
            shutil.copyfileobj(src, dst)

        if os.path.exists(target):
            os.remove(target)
        os.replace(dat_tmp, target)
        print(f"  Model hazır: {target} ({os.path.getsize(target) // (1024 * 1024)} MB)", flush=True)
        return target
    finally:
        for tmp in (bz2_tmp, dat_tmp):
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass


def ensure_model(auto_download=None):
    """
    Modelin diskte olduğundan emin olur; yoksa ve auto_download açıksa indirir.
    """
    path = get_model_path()
    if os.path.isfile(path):
        return path

    if auto_download is None:
        auto_download = os.environ.get("AUTO_DOWNLOAD_MODEL", "1").strip().lower() in ("1", "true", "yes")

    if auto_download:
        try:
            return download_model(dest_path=path)
        except Exception as exc:
            raise FileNotFoundError(
                f"dlib model dosyası bulunamadı ('{path}') ve otomatik indirme başarısız oldu: {exc}\n"
                f"Manuel indirmek için: python download_model.py\n"
                f"Veya elle indirin: {MODEL_URL}"
            ) from exc

    raise FileNotFoundError(
        f"dlib model dosyası bulunamadı: '{path}'.\n"
        f"Otomatik indirmek için: python download_model.py\n"
        f"Manuel adres: {MODEL_URL}"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        dest = download_model()
        sys.exit(0 if os.path.isfile(dest) else 1)
    except Exception as err:
        print(f"Hata: {err}", file=sys.stderr)
        sys.exit(1)
