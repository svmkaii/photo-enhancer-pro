@echo off
REM =====================================================
REM Photo Enhancer Pro - Installation (Windows)
REM
REM Auto-detecte le GPU (NVIDIA / AMD / Intel) et installe
REM la version de PyTorch la plus performante :
REM   - NVIDIA  -> torch CUDA 12.1 (acceleration native)
REM   - AMD     -> torch CPU + NCNN-Vulkan (acceleration GPU)
REM   - Intel   -> torch CPU + NCNN-Vulkan (acceleration GPU)
REM   - Aucun   -> torch CPU
REM =====================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ==========================================================
echo   Photo Enhancer Pro - Installation
echo ==========================================================
echo.

REM ----------------------------------------------------------
REM 1. Trouver un Python utilisable (priorite 3.12 ^> 3.11 ^> 3.10)
REM    Le stub Microsoft Store 'python.exe' ouvre le Store et
REM    retourne 'Python was not found' avec exit code 49.
REM    Le launcher py -3 par defaut pointe parfois sur 3.13/3.14
REM    qui ne sont PAS supportes (packages 2022 sans wheels).
REM ----------------------------------------------------------
set "PY_CMD="

REM 1a. Versions supportees explicitement via 'py'
where py >nul 2>nul
if not errorlevel 1 (
    for %%V in (3.12 3.11 3.10) do (
        if "!PY_CMD!"=="" (
            py -%%V --version >nul 2>nul
            if not errorlevel 1 (
                set "PY_CMD=py -%%V"
            )
        )
    )
)

REM 1b. Sinon, tenter 'python' direct (en filtrant le stub Store)
if "!PY_CMD!"=="" (
    where python >nul 2>nul
    if not errorlevel 1 (
        for /f "tokens=*" %%v in ('python --version 2^>^&1') do set "PY_OUT=%%v"
        echo !PY_OUT! | findstr /B /C:"Python " >nul
        if not errorlevel 1 (
            set "PY_CMD=python"
        )
    )
)

REM 1c. Dernier recours : py -3 par defaut (peut tomber sur 3.13+)
if "!PY_CMD!"=="" (
    where py >nul 2>nul
    if not errorlevel 1 (
        py -3 --version >nul 2>nul
        if not errorlevel 1 (
            set "PY_CMD=py -3"
        )
    )
)

if "!PY_CMD!"=="" (
    echo [X] Python introuvable.
    echo.
    echo     Telecharge-le depuis https://www.python.org/downloads/
    echo     IMPORTANT : prends Python 3.11 ou 3.12 ^(3.10 OK aussi^).
    echo                 Python 3.13+ NE FONCTIONNE PAS avec ce projet.
    echo.
    echo     Pendant l'installation : coche "Add Python to PATH".
    echo.
    pause
    exit /b 1
)

for /f "tokens=2" %%v in ('!PY_CMD! --version 2^>^&1') do set "PY_VERSION=%%v"
echo [OK] Python !PY_VERSION! detecte ^(via "!PY_CMD!"^)

REM ----------------------------------------------------------
REM 2. Verifier la version (doit etre 3.10 - 3.12)
REM ----------------------------------------------------------
for /f "tokens=1,2 delims=." %%a in ("!PY_VERSION!") do (
    set "PY_MAJOR=%%a"
    set "PY_MINOR=%%b"
)

if !PY_MAJOR! NEQ 3 (
    echo [X] Python 3 requis, tu as Python !PY_VERSION!.
    pause
    exit /b 1
)

if !PY_MINOR! LSS 10 (
    echo [X] Python 3.10 minimum requis, tu as Python !PY_VERSION!.
    echo     Mets a jour depuis https://www.python.org/downloads/
    pause
    exit /b 1
)

if !PY_MINOR! GTR 12 (
    echo.
    echo [!] ATTENTION : Python !PY_VERSION! detecte.
    echo     Les packages IA ^(basicsr/realesrgan/gfpgan, datant de 2022^)
    echo     n'ont pas de wheels precompiles pour Python 3.13+.
    echo     L'installation va probablement echouer.
    echo.
    echo     RECOMMANDE : installe Python 3.11 ou 3.12 en parallele :
    echo       https://www.python.org/downloads/release/python-3128/
    echo.
    echo     Veux-tu continuer quand meme ^(O/N^) ?
    set /p CONTINUE="    > "
    if /i not "!CONTINUE!"=="O" if /i not "!CONTINUE!"=="Y" (
        echo Installation annulee.
        pause
        exit /b 1
    )
)

REM ----------------------------------------------------------
REM 3. Detection automatique du GPU (via launcher\detect_gpu.ps1)
REM    On delegue a un .ps1 dedie pour eviter l'enfer de l'escaping
REM    cmd.exe -^> PowerShell. Le script ecrit 2 lignes : vendor + nom.
REM    Priorite : NVIDIA ^> AMD ^> Intel ^> aucun.
REM ----------------------------------------------------------
echo.
echo [..] Detection du GPU...
set "GPU_VENDOR=none"
set "GPU_NAME=inconnu"
set "GPU_LINE=0"
for /f "delims=" %%G in ('powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0launcher\detect_gpu.ps1"') do (
    set /a GPU_LINE+=1
    if "!GPU_LINE!"=="1" set "GPU_VENDOR=%%G"
    if "!GPU_LINE!"=="2" set "GPU_NAME=%%G"
)

echo [OK] GPU detecte : !GPU_NAME! ^(vendor: !GPU_VENDOR!^)

REM ----------------------------------------------------------
REM 4. Creer le venv
REM ----------------------------------------------------------
echo.
if not exist ".venv" (
    echo [..] Creation de l'environnement virtuel...
    !PY_CMD! -m venv .venv
    if errorlevel 1 (
        echo [X] Echec de la creation du venv.
        pause
        exit /b 1
    )
)

call .venv\Scripts\activate.bat
if errorlevel 1 (
    echo [X] Echec de l'activation du venv.
    pause
    exit /b 1
)
echo [OK] Environnement virtuel active

REM ----------------------------------------------------------
REM 5. Mettre a jour pip
REM ----------------------------------------------------------
echo [..] Mise a jour de pip...
python -m pip install --upgrade pip --quiet

REM ----------------------------------------------------------
REM 6. Installer PyTorch selon le GPU detecte
REM    On installe torch EN PREMIER, depuis le bon index. Quand
REM    pip processera requirements.txt ensuite, la contrainte
REM    torch^>=2.0.0 sera deja satisfaite et il ne reinstallera pas.
REM ----------------------------------------------------------
echo.
if /i "!GPU_VENDOR!"=="nvidia" (
    echo [..] Installation de PyTorch CUDA 12.1 ^(GPU NVIDIA^)...
    echo      Cela peut prendre 5-10 min - le wheel CUDA fait ~2.5 GB
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
    if errorlevel 1 (
        echo [!] Echec install CUDA - fallback sur PyTorch CPU
        pip install torch torchvision
    )
) else (
    echo [..] Installation de PyTorch ^(CPU + Vulkan via NCNN pour GPU^)...
    pip install torch torchvision
)

if errorlevel 1 (
    echo [X] Echec de l'installation de PyTorch.
    pause
    exit /b 1
)

REM ----------------------------------------------------------
REM 7. Installer le reste des dependances
REM ----------------------------------------------------------
echo.
echo [..] Installation des autres dependances ^(2-3 min^)...
pip install -r backend\requirements.txt

if errorlevel 1 (
    echo.
    echo [X] Echec de l'installation des dependances.
    echo     Causes courantes :
    echo       - Python trop recent ^(utilise 3.11 ou 3.12^)
    echo       - Compilateur C++ manquant pour basicsr
    echo         Installe "Microsoft C++ Build Tools" depuis :
    echo         https://visualstudio.microsoft.com/visual-cpp-build-tools/
    pause
    exit /b 1
)

REM ----------------------------------------------------------
REM 8. Verification finale
REM ----------------------------------------------------------
echo.
echo [..] Verification de l'installation...
python -c "import torch, fastapi, uvicorn, cv2, numpy; print('   PyTorch:', torch.__version__); print('   CUDA dispo:', torch.cuda.is_available()); print('   GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU/Vulkan')" 2>nul
if errorlevel 1 (
    echo [!] Verification echouee mais l'install a peut-etre marche - lance start.bat pour tester
)

echo.
echo ==========================================================
echo   [OK] Installation terminee
echo ==========================================================
echo.
echo Pour lancer l'app : double-clique sur PhotoEnhancerPro.exe
echo                     ^(ou start.bat si l'exe n'est pas la^)
echo.
echo Note : les modeles IA ^(~400 Mo^) seront telecharges au
echo        premier lancement.
echo.
pause
