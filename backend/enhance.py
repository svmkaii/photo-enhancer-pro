"""
Photo Enhancer Pro — Pipeline IA
Real-ESRGAN (upscale général) + GFPGAN (restauration de visage)

Détecte automatiquement le meilleur device disponible :
- CUDA (NVIDIA)
- MPS (Apple Silicon M1/M2/M3/M4)
- CPU (fallback)
"""

import os
import sys
import urllib.request
from pathlib import Path

# Force UTF-8 sur la console Windows (sinon les emoji crashent en cp1252)
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):
    pass

# ============================================================
# Patch torchvision >= 0.17 / basicsr (bug d'import connu)
# basicsr essaie d'importer torchvision.transforms.functional_tensor
# qui a été déplacé dans torchvision.transforms.functional
# ============================================================
def _patch_basicsr_import():
    import torchvision
    try:
        import torchvision.transforms.functional_tensor  # noqa: F401
    except ImportError:
        import torchvision.transforms.functional as _f
        sys.modules["torchvision.transforms.functional_tensor"] = _f


_patch_basicsr_import()

# Imports lourds après le patch
import cv2
import numpy as np
import torch
from realesrgan import RealESRGANer
from realesrgan.archs.srvgg_arch import SRVGGNetCompact
from basicsr.archs.rrdbnet_arch import RRDBNet
from gfpgan import GFPGANer

# ============================================================
# Thread tuning CPU — fait DÈS l'import, avant toute op torch.
# torch.set_num_interop_threads doit être fixé avant la 1ère op
# parallèle, sinon torch émet un warning et garde la valeur par défaut.
# Sur Ryzen/Intel, utiliser le nombre de cœurs PHYSIQUES (pas SMT/HT)
# donne en général la meilleure perf d'inférence (les unités FPU/AVX
# sont partagées entre threads HT — l'oversubscription ralentit).
# ============================================================
def _tune_cpu_threads():
    try:
        import psutil
        physical = psutil.cpu_count(logical=False) or os.cpu_count() or 4
    except ImportError:
        # psutil absent : on tombe sur logique // 2 comme estimation pragmatique
        logical = os.cpu_count() or 4
        physical = max(1, logical // 2)
    n_threads = max(1, int(os.environ.get("ENHANCER_THREADS", physical)))
    try:
        torch.set_num_threads(n_threads)
        torch.set_num_interop_threads(min(2, n_threads))
    except RuntimeError:
        pass  # déjà initialisé
    # Active oneDNN si dispo (micro-archi optimisée)
    try:
        torch.backends.mkldnn.enabled = True
    except AttributeError:
        pass
    return n_threads

_CPU_THREADS = _tune_cpu_threads()


MODELS_DIR = Path(__file__).parent / "models"

MODEL_URLS = {
    # Real-ESRGAN — modèle généraliste, rapide, ~5 MB
    "realesr-general-x4v3.pth": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/"
        "v0.2.5.0/realesr-general-x4v3.pth"
    ),
    # Real-ESRGAN x4plus — qualité supérieure, plus lent, ~64 MB
    "RealESRGAN_x4plus.pth": (
        "https://github.com/xinntao/Real-ESRGAN/releases/download/"
        "v0.1.0/RealESRGAN_x4plus.pth"
    ),
    # GFPGAN v1.4 — restauration de visage, ~333 MB
    "GFPGANv1.4.pth": (
        "https://github.com/TencentARC/GFPGAN/releases/download/"
        "v1.3.0/GFPGANv1.4.pth"
    ),
}


def _download_with_progress(url: str, dest: Path) -> None:
    """Téléchargement avec barre de progression simple."""
    def _hook(blocknum, blocksize, totalsize):
        if totalsize > 0:
            pct = min(100, blocknum * blocksize * 100 // totalsize)
            sys.stdout.write(f"\r   {pct:3d}% ({blocknum * blocksize // 1024 // 1024} MB)")
            sys.stdout.flush()

    urllib.request.urlretrieve(url, dest, _hook)
    sys.stdout.write("\n")


def _ensure_model(filename: str) -> Path:
    """Télécharge le modèle si absent, retourne son chemin."""
    path = MODELS_DIR / filename
    if path.exists():
        return path
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"📥 Téléchargement de {filename}...")
    _download_with_progress(MODEL_URLS[filename], path)
    print(f"✅ {filename} prêt.")
    return path


def _detect_device():
    """Détecte le meilleur device disponible.

    Returns:
        (kind, torch_device, label) où :
          - kind: str courte ("cuda" / "mps" / "dml" / "cpu") pour la logique métier
          - torch_device: ce qu'on passe à .to() — string ou torch.device
          - label: nom lisible pour les logs

    Notes:
        DirectML (AMD/Intel sur Windows) est testable via la variable
        d'environnement ENHANCER_TRY_DML=1, mais il ne fonctionne PAS avec
        Real-ESRGAN ni GFPGAN à cause de la limite "rank <= 8" de DML
        (certaines couches dépassent cette limite et provoquent un crash
        natif non rattrapable). On le garde derrière un flag pour
        expérimentation future.
    """
    if torch.cuda.is_available():
        return ("cuda", "cuda", f"CUDA ({torch.cuda.get_device_name(0)})")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return ("mps", "mps", "Apple Silicon (MPS)")
    if os.environ.get("ENHANCER_TRY_DML") == "1":
        try:
            import torch_directml
            if torch_directml.is_available():
                dml_dev = torch_directml.device()
                try:
                    gpu_name = torch_directml.device_name(0)
                except Exception:
                    gpu_name = "GPU"
                return ("dml", dml_dev, f"DirectML ({gpu_name}) [EXPERIMENTAL]")
        except ImportError:
            pass
    return ("cpu", "cpu", "CPU (lent — pense à un GPU pour de meilleures perfs)")


class PhotoEnhancer:
    """Pipeline d'amélioration de photos (upscale + restauration de visage)."""

    def __init__(self):
        kind, torch_device, label = _detect_device()
        self.device_kind = kind          # "cuda" / "mps" / "dml" / "cpu"
        self.device = torch_device       # ce qu'on passe aux modèles
        self.use_half = (kind == "cuda") # FP16 stable seulement sur CUDA

        print(f"🖥️  Périphérique : {label}")
        if kind == "cpu":
            print(f"   🧵 Threads CPU : {_CPU_THREADS} (override avec ENHANCER_THREADS=N)")
        if kind == "dml":
            print("   ℹ️  DirectML actif. Si tu vois des warnings de fallback CPU, c'est normal.")

        self._colorizer = None      # lazy : chargé au 1er appel à colorize()
        self._ncnn_upscaler = None  # lazy : chargé au 1er appel à enhance(use_gpu=True)
        self._init_models()

    def _init_models(self):
        # 1. Upsampler généraliste (rapide)
        general_path = _ensure_model("realesr-general-x4v3.pth")
        general_arch = SRVGGNetCompact(
            num_in_ch=3, num_out_ch=3, num_feat=64,
            num_conv=32, upscale=4, act_type="prelu",
        )
        self.upsampler_fast = RealESRGANer(
            scale=4,
            model_path=str(general_path),
            model=general_arch,
            tile=400,           # tuile = découpe l'image pour économiser la VRAM
            tile_pad=10,
            pre_pad=0,
            half=self.use_half,
            device=self.device,
        )

        # 2. Upsampler haute qualité (plus lent mais meilleur sur photos détaillées)
        plus_path = _ensure_model("RealESRGAN_x4plus.pth")
        plus_arch = RRDBNet(
            num_in_ch=3, num_out_ch=3, num_feat=64,
            num_block=23, num_grow_ch=32, scale=4,
        )
        self.upsampler_high = RealESRGANer(
            scale=4,
            model_path=str(plus_path),
            model=plus_arch,
            tile=400,
            tile_pad=10,
            pre_pad=0,
            half=self.use_half,
            device=self.device,
        )

        # 3. Restaurateur de visage GFPGAN
        gfpgan_path = _ensure_model("GFPGANv1.4.pth")
        self.face_enhancer = GFPGANer(
            model_path=str(gfpgan_path),
            upscale=2,                  # défaut, sera ajusté à l'inférence
            arch="clean",
            channel_multiplier=2,
            bg_upsampler=self.upsampler_fast,
            device=self.device,
        )

    def enhance(
        self,
        img_bgr: np.ndarray,
        scale: float = 2.0,
        enhance_face: bool = True,
        quality: str = "balanced",
        face_fidelity: float = 0.5,
        detail_boost: float = 0.0,
        colorize: bool = False,
        use_gpu: bool = False,
    ) -> np.ndarray:
        """
        Améliore une image.

        Args:
            img_bgr: Image au format BGR (cv2).
            scale: Facteur d'agrandissement (1.0 - 4.0).
            enhance_face: Activer la restauration de visage GFPGAN.
            quality: "fast" ou "high" — choix du modèle Real-ESRGAN.
            face_fidelity: Poids de fidélité GFPGAN (0=créatif, 1=fidèle).
            detail_boost: 0.0 (off) à 1.0 (max). Post-process qui ajoute
                de la texture aux vêtements/cheveux/fond.
            colorize: Coloriser l'image (utile pour photos N&B / anciennes).
                S'applique AVANT l'upscale et la restauration de visage.
            use_gpu: Utiliser le backend NCNN-Vulkan pour l'upscale Real-ESRGAN.
                Active l'accélération GPU sur n'importe quelle carte Vulkan
                (AMD/Intel/NVIDIA) sans CUDA. GFPGAN reste sur CPU
                (déjà rapide, et pas de port NCNN officiel). Si l'init NCNN
                échoue, fallback silencieux sur CPU.

        Returns:
            Image améliorée (BGR).
        """
        # Sécurise les entrées
        scale = max(1.0, min(4.0, float(scale)))
        face_fidelity = max(0.0, min(1.0, float(face_fidelity)))
        detail_boost = max(0.0, min(1.0, float(detail_boost)))

        # Étape 0 : colorisation (si demandée). Travaille à la résolution
        # d'origine — le modèle siggraph17 prend une L 256x256 en interne
        # et upscale les ab vers la résolution d'entrée.
        if colorize:
            img_bgr = self._colorize_image(img_bgr)

        # Tile size dynamique selon taille image (réduit l'overhead sur petites images)
        h, w = img_bgr.shape[:2]
        adaptive_tile = self._adapt_tile(h, w)
        self.upsampler_fast.tile = adaptive_tile
        self.upsampler_high.tile = adaptive_tile

        # Choix de l'upsampler de fond
        bg_upsampler = None
        if use_gpu:
            bg_upsampler = self._get_ncnn_upscaler()  # None si init Vulkan échoue
        if bg_upsampler is None:
            bg_upsampler = (
                self.upsampler_high if quality == "high" else self.upsampler_fast
            )

        upscale_int = int(round(scale))

        if enhance_face:
            self.face_enhancer.bg_upsampler = bg_upsampler
            self.face_enhancer.upscale = upscale_int
            _, _, output = self.face_enhancer.enhance(
                img_bgr,
                has_aligned=False,
                only_center_face=False,
                paste_back=True,
                weight=face_fidelity,
            )
        else:
            output, _ = bg_upsampler.enhance(img_bgr, outscale=scale)

        # ====================================================================
        # Post-process "Détail" — boost vêtements / cheveux / fond
        # ====================================================================
        if detail_boost > 0.01:
            face_mask = None
            if enhance_face:
                face_bboxes = self._get_face_bboxes_in_output(upscale_int)
                if face_bboxes:
                    face_mask = _build_face_mask(output.shape, face_bboxes)
            output = _apply_detail_boost(output, detail_boost, face_mask)

        return output

    def _get_ncnn_upscaler(self):
        """Charge (lazy) le wrapper NCNN-Vulkan. Retourne None si Vulkan KO.

        Le 1er appel initialise le runtime Vulkan + le modèle realesrgan-x4plus
        sur la 1ère GPU Vulkan détectée. ~1-2 s d'init, puis instantané.
        """
        if self._ncnn_upscaler is False:  # init déjà tentée et échouée
            return None
        if self._ncnn_upscaler is not None:
            return self._ncnn_upscaler
        try:
            self._ncnn_upscaler = _NcnnGpuUpscaler(gpu_id=0, model=3)
            print(f"🚀 NCNN-Vulkan GPU prêt : {self._ncnn_upscaler.gpu_name}")
        except Exception as e:
            print(f"⚠️  Impossible d'initialiser NCNN-Vulkan : {e}")
            print("    → fallback CPU pour cette session")
            self._ncnn_upscaler = False
            return None
        return self._ncnn_upscaler

    def _adapt_tile(self, h: int, w: int) -> int:
        """Tile size optimal selon la taille image.

        Rationale CPU : chaque tuile a un overhead fixe (padding 10px,
        appel forward, reassembly). Pour les petites images, mieux vaut
        désactiver le tiling. Pour les grosses, garder un tile raisonnable
        pour éviter d'exploser la RAM.
        """
        pixels = h * w
        if pixels <= 768 * 768:
            return 0     # pas de tiling — un seul forward
        if pixels <= 1536 * 1536:
            return 512
        return 400       # par défaut historique pour les très grosses

    def _colorize_image(self, img_bgr: np.ndarray) -> np.ndarray:
        """Colorise une image (B&W ou couleur) via siggraph17.

        Le modèle est lazy-loaded au 1er appel via torch.hub
        (téléchargement ~135 MB depuis github.com/richzhang/colorization).
        """
        if self._colorizer is None:
            print("📥 Chargement du modèle de colorisation (siggraph17)...")
            print("   1ère fois : ~135 MB téléchargés depuis colorizers.s3.amazonaws.com")
            try:
                # Package colorizers vendoré dans backend/colorizers/
                # (le repo richzhang/colorization n'expose pas de hubconf.py
                # donc on l'importe directement)
                from colorizers import siggraph17
                model = siggraph17(pretrained=True).eval()
                if hasattr(model, "to"):
                    model = model.to(self.device)
                self._colorizer = model
                print("✅ Modèle de colorisation prêt.")
            except Exception as e:
                raise RuntimeError(
                    f"Impossible de charger le colorizer : {e}. "
                    "Vérifie ta connexion internet (premier lancement uniquement)."
                )

        # 1. BGR → RGB float [0, 1]
        rgb_orig = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        H, W = rgb_orig.shape[:2]

        # 2. RGB → LAB (skimage : L=[0,100], a/b=[-128,127])
        from skimage import color as skcolor
        lab_orig = skcolor.rgb2lab(rgb_orig)
        L_orig = lab_orig[:, :, 0]  # H × W, range [0, 100]

        # 3. Resize à 256×256 pour le modèle
        rgb_rs = cv2.resize(rgb_orig, (256, 256), interpolation=cv2.INTER_AREA)
        lab_rs = skcolor.rgb2lab(rgb_rs)
        L_rs = lab_rs[:, :, 0]  # 256 × 256

        # 4. Inférence (le modèle prend la L brute, pas normalisée — il
        #    fait la normalisation en interne via BaseColor)
        L_t = torch.from_numpy(L_rs).float().unsqueeze(0).unsqueeze(0).to(self.device)
        with torch.no_grad():
            ab_pred = self._colorizer(L_t)  # (1, 2, 256, 256)

        # 5. Upsample ab à la résolution d'origine
        ab_full = torch.nn.functional.interpolate(
            ab_pred, size=(H, W), mode="bilinear", align_corners=False
        )
        ab_np = ab_full.cpu().numpy()[0].transpose(1, 2, 0)  # (H, W, 2)

        # 6. Recombine avec L original puis LAB → RGB → BGR
        lab_out = np.concatenate([L_orig[..., None], ab_np], axis=2)
        rgb_out = skcolor.lab2rgb(lab_out)
        rgb_out = np.clip(rgb_out * 255.0, 0, 255).astype(np.uint8)
        return cv2.cvtColor(rgb_out, cv2.COLOR_RGB2BGR)

    def _get_face_bboxes_in_output(self, upscale: int):
        """Extrait les bboxes des visages détectés par GFPGAN, en coords sortie."""
        try:
            fh = self.face_enhancer.face_helper
            det = getattr(fh, "det_faces", None)
            if not det:
                return []
            out = []
            for d in det:
                # det_faces[i] = [x1, y1, x2, y2, conf, landmarks...]
                try:
                    x1 = float(d[0]) * upscale
                    y1 = float(d[1]) * upscale
                    x2 = float(d[2]) * upscale
                    y2 = float(d[3]) * upscale
                    if x2 > x1 and y2 > y1:
                        out.append((x1, y1, x2, y2))
                except (IndexError, TypeError, ValueError):
                    continue
            return out
        except AttributeError:
            return []


class _NcnnGpuUpscaler:
    """Adapter NCNN-Vulkan compatible avec l'API RealESRGANer.

    Expose `.enhance(img_bgr, outscale=N)` → `(img_out, alpha)` exactement
    comme RealESRGANer, ce qui permet de remplacer transparemment
    `bg_upsampler` dans GFPGANer sans toucher à son code.

    Modèle utilisé : realesrgan-x4plus (même poids que la version CPU PyTorch).
    Backend : NCNN+Vulkan via realesrgan-ncnn-py.
    """

    NATIVE_SCALE = 4  # le modèle est entraîné x4

    def __init__(self, gpu_id: int = 0, model: int = 3):
        # Import paresseux pour ne pas pénaliser le démarrage si GPU jamais utilisé
        from realesrgan_ncnn_py import Realesrgan
        self._gan = Realesrgan(gpuid=gpu_id, model=model, tta_mode=False, tilesize=0)
        self.gpu_id = gpu_id
        # Tente de récupérer le nom de la GPU pour le log
        self.gpu_name = f"GPU {gpu_id}"
        try:
            import subprocess  # noqa  (placeholder, NCNN ne donne pas le nom directement)
        except ImportError:
            pass

    def enhance(self, img_bgr: np.ndarray, outscale: float = 4.0):
        """API compatible RealESRGANer."""
        # Le modèle est x4 natif. Si l'utilisateur veut x2, on downsample après.
        out = self._gan.process_cv2(img_bgr)
        if abs(float(outscale) - self.NATIVE_SCALE) > 0.01:
            h, w = img_bgr.shape[:2]
            target_h = int(h * outscale)
            target_w = int(w * outscale)
            out = cv2.resize(out, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4)
        return out, None  # (image, alpha) — alpha pas utilisé par GFPGAN


def _build_face_mask(shape, face_bboxes, padding_x=0.18, padding_y=0.30):
    """Masque float32 [H, W] : 1.0 sur les visages (à protéger), 0.0 ailleurs.
    Transitions douces via flou gaussien.
    """
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.float32)
    for x1, y1, x2, y2 in face_bboxes:
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        rx = (x2 - x1) * 0.5 * (1.0 + padding_x)
        ry = (y2 - y1) * 0.5 * (1.0 + padding_y)
        face = np.zeros_like(mask)
        cv2.ellipse(face, (int(cx), int(cy)), (int(rx), int(ry)),
                    0, 0, 360, 1.0, thickness=-1)
        sigma = max(rx, ry) * 0.22
        if sigma > 1:
            face = cv2.GaussianBlur(face, (0, 0), sigma)
        mask = np.maximum(mask, face)
    return np.clip(mask, 0.0, 1.0)


def _apply_detail_boost(img_bgr: np.ndarray, strength: float,
                        face_mask: np.ndarray = None) -> np.ndarray:
    """Boost de détail edge-preserving + unsharp luminance.

    strength: 0.0–1.0
    face_mask: optionnel, masque float32 [H, W] où 1.0 = zone à protéger.

    Stratégie :
      1. cv2.detailEnhance (domain transform) → amplifie le micro-détail
         sans créer de halos sur les bords nets (parfait pour fabric/hair)
      2. Unsharp mask sur la luminance (Y de YCrCb) pour ajouter du croquant
      3. Si face_mask, blend avec l'image originale sur les zones de visage
    """
    if strength <= 0.01:
        return img_bgr

    # 1. Detail enhance — sigma_s = lissage spatial, sigma_r = lissage range
    sigma_s = 6.0 + 8.0 * strength    # 6 (low) → 14 (high)
    sigma_r = 0.06 + 0.10 * strength  # 0.06 → 0.16
    boosted = cv2.detailEnhance(img_bgr, sigma_s=sigma_s, sigma_r=sigma_r)

    # 2. Unsharp mask sur Y (préserve les couleurs)
    ycc = cv2.cvtColor(boosted, cv2.COLOR_BGR2YCrCb)
    y = ycc[:, :, 0].astype(np.float32)
    radius = 1.2 + 0.6 * strength
    amount = 0.35 + 0.55 * strength
    blur = cv2.GaussianBlur(y, (0, 0), radius)
    y = cv2.addWeighted(y, 1.0 + amount, blur, -amount, 0)
    ycc[:, :, 0] = np.clip(y, 0, 255).astype(np.uint8)
    boosted = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)

    # 3. Blend avec original sur zones visages (préserve GFPGAN)
    if face_mask is not None:
        m = face_mask[:, :, None].astype(np.float32)
        return (boosted.astype(np.float32) * (1.0 - m) +
                img_bgr.astype(np.float32) * m).astype(np.uint8)
    return boosted
