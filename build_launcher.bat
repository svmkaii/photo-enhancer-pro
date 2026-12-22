@echo off
REM =====================================================
REM Photo Enhancer Pro - Rebuild du launcher (.exe)
REM
REM A lancer apres modification de launcher\launcher.py.
REM Genere PhotoEnhancerPro.exe a la racine du projet.
REM
REM Pre-requis : .venv deja cree (lance setup.bat sinon).
REM =====================================================
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\pyinstaller.exe" (
    echo [..] PyInstaller absent du venv - installation...
    call .venv\Scripts\activate.bat
    pip install pyinstaller --quiet
    if errorlevel 1 (
        echo [X] Echec installation PyInstaller. Lance setup.bat avant.
        pause
        exit /b 1
    )
)

echo [..] Build de PhotoEnhancerPro.exe...
.venv\Scripts\pyinstaller.exe ^
    --distpath . ^
    --workpath launcher\build ^
    --noconfirm ^
    launcher\PhotoEnhancerPro.spec

if errorlevel 1 (
    echo [X] Build echoue.
    pause
    exit /b 1
)

REM Nettoyage des intermediaires PyInstaller
if exist "launcher\build" rmdir /s /q "launcher\build"

echo.
echo [OK] PhotoEnhancerPro.exe genere.
echo.
pause
