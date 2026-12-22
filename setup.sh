#!/usr/bin/env bash
# =====================================================
# Photo Enhancer Pro — Installation (macOS / Linux)
#
# Auto-détecte le GPU et installe la bonne version de PyTorch :
#   - Apple Silicon  -> torch standard (MPS auto)
#   - NVIDIA Linux   -> torch CUDA 12.1
#   - AMD Linux      -> torch ROCm 6.0
#   - Intel/Aucun    -> torch CPU + Vulkan via NCNN
# =====================================================
set -e

cd "$(dirname "$0")"

GREEN="\033[1;32m"
YELLOW="\033[1;33m"
CYAN="\033[1;36m"
RED="\033[1;31m"
RESET="\033[0m"

echo -e "${CYAN}═══════════════════════════════════════════════════"
echo -e "  📸 Photo Enhancer Pro — Installation"
echo -e "═══════════════════════════════════════════════════${RESET}"
echo

# 1. Vérifier Python 3.10+
if ! command -v python3 >/dev/null 2>&1; then
  echo -e "${RED}❌${RESET} Python 3 introuvable. Installe-le depuis https://www.python.org/downloads/"
  exit 1
fi

PY_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
PY_MAJOR=$(python3 -c 'import sys; print(sys.version_info.major)')
PY_MINOR=$(python3 -c 'import sys; print(sys.version_info.minor)')

echo -e "${GREEN}✓${RESET} Python ${PY_VERSION} détecté"

if [ "$PY_MAJOR" -lt 3 ] || ([ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 10 ]); then
  echo -e "${RED}❌${RESET} Python 3.10+ requis. Tu utilises Python ${PY_VERSION}."
  exit 1
fi

if [ "$PY_MINOR" -gt 12 ]; then
  echo -e "${YELLOW}⚠${RESET}  Python ${PY_VERSION} : les packages basicsr/realesrgan/gfpgan (2022)"
  echo -e "    n'ont pas de wheels pour 3.13+. L'installation va probablement échouer."
  echo -e "    Recommandé : Python 3.11 ou 3.12."
  read -p "Continuer quand même ? (o/N) " -n 1 -r
  echo
  [[ ! $REPLY =~ ^[OoYy]$ ]] && exit 1
fi

# 2. Détection GPU
echo
echo -e "${CYAN}→${RESET} Détection du GPU..."

GPU_VENDOR="none"
GPU_NAME="aucun"

if [[ "$(uname -s)" == "Darwin" ]]; then
  if [[ "$(uname -m)" == "arm64" ]]; then
    GPU_VENDOR="apple"
    GPU_NAME="Apple Silicon (MPS)"
  else
    GPU_VENDOR="cpu"
    GPU_NAME="Mac Intel (CPU)"
  fi
elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  GPU_VENDOR="nvidia"
  GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader,nounits 2>/dev/null | head -n1 || echo "NVIDIA GPU")
elif command -v lspci >/dev/null 2>&1; then
  LSPCI_OUT=$(lspci 2>/dev/null | grep -iE 'vga|3d|display' || true)
  if echo "$LSPCI_OUT" | grep -qiE 'amd|radeon'; then
    GPU_VENDOR="amd"
    GPU_NAME=$(echo "$LSPCI_OUT" | grep -iE 'amd|radeon' | head -n1 | sed 's/.*: //')
  elif echo "$LSPCI_OUT" | grep -qi 'intel'; then
    GPU_VENDOR="intel"
    GPU_NAME=$(echo "$LSPCI_OUT" | grep -i 'intel' | head -n1 | sed 's/.*: //')
  fi
fi

echo -e "${GREEN}✓${RESET} GPU détecté : ${GPU_NAME} (vendor: ${GPU_VENDOR})"

# 3. Créer le virtualenv
echo
if [ ! -d ".venv" ]; then
  echo -e "${CYAN}→${RESET} Création de l'environnement virtuel (.venv)..."
  python3 -m venv .venv
fi

# shellcheck source=/dev/null
source .venv/bin/activate
echo -e "${GREEN}✓${RESET} Environnement virtuel activé"

# 4. pip à jour
echo -e "${CYAN}→${RESET} Mise à jour de pip..."
python -m pip install --upgrade pip --quiet

# 5. PyTorch selon le GPU
echo
case "$GPU_VENDOR" in
  nvidia)
    echo -e "${CYAN}→${RESET} Installation de PyTorch CUDA 12.1 (~2.5 GB)..."
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121 \
      || { echo -e "${YELLOW}⚠${RESET}  Échec CUDA, fallback CPU"; pip install torch torchvision; }
    ;;
  amd)
    echo -e "${CYAN}→${RESET} Installation de PyTorch ROCm 6.0..."
    pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.0 \
      || { echo -e "${YELLOW}⚠${RESET}  Échec ROCm, fallback CPU + Vulkan"; pip install torch torchvision; }
    ;;
  apple|intel|cpu|none|*)
    echo -e "${CYAN}→${RESET} Installation de PyTorch standard..."
    pip install torch torchvision
    ;;
esac

# 6. Reste des dépendances
echo
echo -e "${CYAN}→${RESET} Installation des autres dépendances (2-3 min)..."
pip install -r backend/requirements.txt

echo
echo -e "${GREEN}═══════════════════════════════════════════════════"
echo -e "  ✅ Installation terminée"
echo -e "═══════════════════════════════════════════════════${RESET}"
echo
echo -e "Pour lancer l'app :"
echo -e "   ${CYAN}./start.sh${RESET}"
echo
echo -e "${YELLOW}Note :${RESET} les modèles IA (~400 Mo) seront téléchargés au premier lancement."
echo
