@echo off
REM =====================================================
REM Photo Enhancer Pro - Lancement (Windows)
REM =====================================================
cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo [X] Environnement virtuel introuvable. Lance d'abord setup.bat
    pause
    exit /b 1
)

call .venv\Scripts\activate.bat

REM Force UTF-8 (sinon les emoji crashent sur la console Windows en cp1252)
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

REM Verification rapide : python du venv repond et FastAPI est installe
python -c "import fastapi, uvicorn" 2>nul
if errorlevel 1 (
    echo [X] Dependances manquantes dans le venv.
    echo     Relance setup.bat pour les installer.
    pause
    exit /b 1
)

cd backend
python main.py

if errorlevel 1 (
    echo.
    echo [X] L'app s'est arretee avec une erreur.
    pause
)
