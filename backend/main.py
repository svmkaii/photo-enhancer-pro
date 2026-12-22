"""
Noqta Enhancer — Serveur API + frontend statique
Lance avec : python main.py
"""

import io
import sys
import threading
import time
import webbrowser
from pathlib import Path

# Force UTF-8 sur la console Windows (sinon les emoji crashent en cp1252)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):
    pass

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
import cv2
import numpy as np

from enhance import PhotoEnhancer

app = FastAPI(title="Photo Enhancer Pro")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy-loading : on ne charge les modèles qu'au premier appel
_enhancer: PhotoEnhancer | None = None
_loading_lock = threading.Lock()


def get_enhancer() -> PhotoEnhancer:
    global _enhancer
    if _enhancer is None:
        with _loading_lock:
            if _enhancer is None:
                print("\n🔄 Chargement des modèles IA...")
                print("   (1ère fois : ~400 MB à télécharger)\n")
                _enhancer = PhotoEnhancer()
                print("\n✅ Modèles prêts. L'app est utilisable.\n")
    return _enhancer


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "models_loaded": _enhancer is not None,
        "device": _enhancer.device_kind if _enhancer else None,
    }


@app.post("/api/warmup")
async def warmup():
    """Force le chargement des modèles. Utile à appeler dès le frontend prêt."""
    get_enhancer()
    return {"status": "ready"}


@app.post("/api/enhance")
async def enhance_endpoint(
    file: UploadFile = File(...),
    scale: float = Form(2.0),
    enhance_face: bool = Form(True),
    quality: str = Form("balanced"),
    face_fidelity: float = Form(0.5),
    output_format: str = Form("jpeg"),
    detail_boost: float = Form(0.0),
    colorize: bool = Form(False),
    use_gpu: bool = Form(False),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Le fichier doit être une image (jpg, png, webp...)")

    contents = await file.read()
    if not contents:
        raise HTTPException(400, "Fichier vide")

    np_arr = np.frombuffer(contents, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(400, "Impossible de décoder l'image")

    h, w = img_bgr.shape[:2]
    if h * w > 4000 * 4000:
        raise HTTPException(
            400,
            f"Image trop grande ({w}x{h}). Maximum : 16 mégapixels."
        )

    try:
        enhancer = get_enhancer()
        t0 = time.time()
        output = enhancer.enhance(
            img_bgr,
            scale=scale,
            enhance_face=enhance_face,
            quality=quality,
            face_fidelity=face_fidelity,
            detail_boost=detail_boost,
            colorize=colorize,
            use_gpu=use_gpu,
        )
        dt = time.time() - t0
        print(f"✨ Image améliorée en {dt:.1f}s "
              f"({w}x{h} → {output.shape[1]}x{output.shape[0]})")
    except Exception as e:
        print(f"❌ Erreur d'inférence : {e}")
        raise HTTPException(500, f"Erreur lors de l'amélioration : {e}")

    fmt = (output_format or "jpeg").lower()
    if fmt == "png":
        success, buf = cv2.imencode(".png", output, [cv2.IMWRITE_PNG_COMPRESSION, 6])
        media_type = "image/png"
    else:
        success, buf = cv2.imencode(".jpg", output, [cv2.IMWRITE_JPEG_QUALITY, 96])
        media_type = "image/jpeg"

    if not success:
        raise HTTPException(500, "Échec de l'encodage")

    return Response(
        content=buf.tobytes(),
        media_type=media_type,
        headers={
            "X-Process-Time": f"{dt:.2f}",
            "X-Output-Width": str(output.shape[1]),
            "X-Output-Height": str(output.shape[0]),
            "X-Output-Format": fmt,
        },
    )


# ============================================================
# Frontend statique (servi par le même serveur)
# ============================================================
FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


def _open_browser_delayed(url: str, delay: float = 1.5):
    def _open():
        time.sleep(delay)
        try:
            webbrowser.open(url)
        except Exception:
            pass
    threading.Thread(target=_open, daemon=True).start()


if __name__ == "__main__":
    import uvicorn

    HOST = "127.0.0.1"
    PORT = 7860
    URL = f"http://{HOST}:{PORT}"

    print("=" * 60)
    print("  📸  PHOTO ENHANCER PRO")
    print("=" * 60)
    print(f"  🌐  Interface : {URL}")
    print("  ⏹️   Ctrl+C pour arrêter")
    print("=" * 60)

    if "--no-browser" not in sys.argv:
        _open_browser_delayed(URL)

    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
