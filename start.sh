#!/usr/bin/env bash
# =====================================================
# Photo Enhancer Pro — Lancement (macOS / Linux)
# =====================================================
set -e
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "❌ Environnement virtuel introuvable. Lance d'abord ./setup.sh"
  exit 1
fi

# shellcheck source=/dev/null
source .venv/bin/activate

cd backend
python main.py
