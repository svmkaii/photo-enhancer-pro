# -*- mode: python ; coding: utf-8 -*-
#
# PyInstaller spec pour le launcher Photo Enhancer Pro.
# Build : depuis la racine du projet, lance build_launcher.bat
# (ou : pyinstaller launcher/PhotoEnhancerPro.spec --noconfirm)
#

a = Analysis(
    ['launcher.py'],
    pathex=[],
    binaries=[],
    datas=[],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Modules Python lourds dont le launcher n'a pas besoin
        'numpy', 'pandas', 'scipy', 'PIL', 'cv2',
        'torch', 'torchvision', 'tkinter', 'matplotlib',
    ],
    noarchive=False,
    optimize=2,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='PhotoEnhancerPro',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
