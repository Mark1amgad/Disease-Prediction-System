# -*- mode: python ; coding: utf-8 -*-
import os
import xgboost

# Resolve xgboost package directory dynamically (portable across machines)
xgboost_dir = os.path.dirname(xgboost.__file__)

a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=[],
    datas=[
        (os.path.join(xgboost_dir, '*'), 'xgboost/'),
        ('1000308059.ico', '.'),   # bundle icon so it's accessible at runtime
    ],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['PySide6'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='Disease Prediction System',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    # Output EXE directly to the project root directory
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon='1000308059.ico',
)
