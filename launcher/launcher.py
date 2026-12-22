"""
Noqta Enhancer - Launcher
==========================
Point d'entrée double-clic. Compilé en .exe avec PyInstaller.

Comportement :
  1. Trouve son propre dossier (.exe ou .py).
  2. Si .venv absent  -> lance setup.bat (installation auto, 5-10 min).
  3. Tue tout python orphelin sur le port 7860 (sinon le serveur fail).
  4. Lance backend/main.py via le python du venv.
  5. Affiche les erreurs dans la console et attend une touche.
"""
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

# ============================================================
# UTF-8 sur la console Windows (les emoji crashent en cp1252)
# ============================================================
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):
    pass

# Active les codes ANSI sur Windows 10+
if sys.platform == "win32":
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
    except Exception:
        pass

# Couleurs ANSI minimalistes
class C:
    R = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    GOLD = "\033[38;2;212;175;55m"     # #D4AF37 - couleur Noqta
    GOLD_DIM = "\033[38;2;156;134;73m"
    GREEN = "\033[38;2;111;184;126m"
    RED = "\033[38;2;224;79;95m"
    GREY = "\033[38;2;156;143;132m"


PORT = 7860


def find_project_root() -> Path:
    """Trouve la racine du projet (où vivent setup.bat / backend / frontend)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).parent.resolve()
    return Path(__file__).parent.parent.resolve()


def banner():
    print()
    print(f"  {C.GOLD}{C.BOLD}Noqta{C.R} {C.GOLD_DIM}•{C.R} {C.GREY}ENHANCER{C.R}")
    print(f"  {C.DIM}{'─' * 32}{C.R}")
    print()


def die(msg: str, code: int = 1) -> None:
    print()
    print(f"  {C.RED}✗ {msg}{C.R}")
    print()
    if sys.platform == "win32":
        print(f"  {C.DIM}Appuie sur Entrée pour fermer...{C.R}")
        try:
            input()
        except (EOFError, KeyboardInterrupt):
            pass
    sys.exit(code)


def venv_python(root: Path) -> Path:
    """Chemin vers le python du venv selon la plateforme."""
    if sys.platform == "win32":
        return root / ".venv" / "Scripts" / "python.exe"
    return root / ".venv" / "bin" / "python"


def venv_exists_and_works(root: Path) -> bool:
    """Vérifie que le venv est présent ET que les deps de base sont installées.

    On ne teste PAS realesrgan/gfpgan/basicsr ici : leur import naïf
    déclenche un bug torchvision (functional_tensor déplacé en 0.17+)
    qui est patché à runtime par backend/enhance.py.
    """
    py = venv_python(root)
    if not py.exists():
        return False
    try:
        result = subprocess.run(
            [str(py), "-c", "import fastapi, uvicorn, torch, cv2, numpy"],
            capture_output=True,
            timeout=30,
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return False


def is_port_in_use(port: int) -> bool:
    """True si le port est déjà bindé en LISTEN."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            return s.connect_ex(("127.0.0.1", port)) == 0
    except OSError:
        return False


def kill_python_on_port(port: int) -> int:
    """Tue les processus python qui écoutent sur le port (Windows seulement).
    Retourne le nombre de processus tués.

    Pourquoi : un lancement précédent a pu laisser un python.exe du venv
    en orphelin (l'utilisateur a fermé la console sans Ctrl+C). Il bloque
    alors le port 7860 et le nouveau démarrage échoue silencieusement.
    """
    if sys.platform != "win32":
        return 0
    killed = 0
    try:
        # Liste les PIDs qui écoutent sur le port
        ps_cmd = (
            f"$pids = (Get-NetTCPConnection -LocalPort {port} "
            f"-State Listen -ErrorAction SilentlyContinue).OwningProcess; "
            f"if ($pids) {{ $pids | ForEach-Object {{ "
            f"  $p = Get-Process -Id $_ -ErrorAction SilentlyContinue; "
            f"  if ($p -and $p.ProcessName -match '^python|uvicorn$') {{ "
            f"    Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue; "
            f"    Write-Output $_ }} }} }}"
        )
        result = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", ps_cmd],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0 and result.stdout.strip():
            killed = len([line for line in result.stdout.splitlines() if line.strip()])
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        pass
    return killed


def run_setup(root: Path) -> None:
    """Lance setup.bat (Windows) ou setup.sh (Unix) en streaming."""
    if sys.platform == "win32":
        setup = root / "setup.bat"
        cmd = ["cmd.exe", "/c", str(setup)]
    else:
        setup = root / "setup.sh"
        cmd = ["bash", str(setup)]

    if not setup.exists():
        die(f"Script d'installation introuvable : {setup}")

    print(f"  {C.GOLD}⚙{C.R}  {C.BOLD}Première installation détectée{C.R}")
    print(f"  {C.DIM}→ {setup.name} — peut prendre 5-10 min selon la connexion{C.R}")
    print()

    try:
        proc = subprocess.run(cmd, cwd=str(root))
    except KeyboardInterrupt:
        die("Installation interrompue par l'utilisateur.")
    except OSError as e:
        die(f"Impossible de lancer le setup : {e}")

    if proc.returncode != 0:
        die(f"Setup échoué (code {proc.returncode}). Relis les messages ci-dessus.")

    print()
    print(f"  {C.GREEN}✓{C.R} Installation terminée.")
    print()


def launch_app(root: Path) -> int:
    """Lance backend/main.py via le python du venv en flux direct."""
    py = venv_python(root)
    main_py = root / "backend" / "main.py"

    if not main_py.exists():
        die(f"backend/main.py introuvable à : {main_py}")

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"   # voir les logs en temps réel

    try:
        proc = subprocess.run(
            [str(py), str(main_py)],
            cwd=str(main_py.parent),
            env=env,
        )
        return proc.returncode
    except KeyboardInterrupt:
        return 0
    except OSError as e:
        die(f"Impossible de lancer main.py : {e}")
        return 1


def main() -> int:
    banner()
    root = find_project_root()

    # Sanity check : structure attendue
    if not (root / "backend" / "main.py").exists():
        die(
            f"Ce launcher doit être placé à la racine du projet Noqta Enhancer\n"
            f"   (à côté du dossier backend/). Dossier actuel : {root}"
        )

    # 1. Setup au besoin
    if not venv_exists_and_works(root):
        run_setup(root)
        if not venv_exists_and_works(root):
            die("Le venv n'est toujours pas fonctionnel après le setup.")

    # 2. Tuer les orphelins sur le port (un lancement précédent a pu laisser
    #    un python.exe en arrière-plan qui bloque le bind du nouveau serveur).
    if is_port_in_use(PORT):
        n = kill_python_on_port(PORT)
        if n > 0:
            print(f"  {C.GOLD_DIM}↻{C.R} {n} processus python orphelin(s) sur :{PORT} terminé(s)")
            time.sleep(1.5)  # laisse le port se libérer (TIME_WAIT court)
        elif is_port_in_use(PORT):
            print(f"  {C.RED}!{C.R} Port {PORT} déjà utilisé par une autre app.")
            print(f"  {C.DIM}  Ferme l'app qui écoute sur :{PORT} puis relance.{C.R}")
            print()
            if sys.platform == "win32":
                print(f"  {C.DIM}Appuie sur Entrée pour fermer...{C.R}")
                try:
                    input()
                except (EOFError, KeyboardInterrupt):
                    pass
            return 1

    # 3. Démarre le serveur (main.py imprime sa propre bannière + ouvre le navigateur)
    print(f"  {C.GOLD_DIM}→{C.R} Démarrage du serveur sur {C.BOLD}http://127.0.0.1:{PORT}{C.R}")
    print(f"  {C.DIM}  Premier lancement : ~30s pour charger les modèles IA{C.R}")
    print()

    code = launch_app(root)

    if code != 0 and code is not None:
        print()
        print(f"  {C.RED}✗ L'app s'est arrêtée avec le code {code}.{C.R}")
        if sys.platform == "win32":
            print(f"  {C.DIM}Appuie sur Entrée pour fermer...{C.R}")
            try:
                input()
            except (EOFError, KeyboardInterrupt):
                pass

    return code or 0


if __name__ == "__main__":
    sys.exit(main())
