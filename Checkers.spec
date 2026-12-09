# -*- mode: python ; coding: utf-8 -*-
#
# Build do executavel (PyInstaller 6+):
#     py -3.10 -m pip install pyinstaller
#     py -3.10 -m PyInstaller Checkers.spec
#
# Os recursos visuais vao junto no bundle (datas). Os dados do usuario
# (training_*/ com os pesos e data/ com o dataset) NAO sao empacotados:
# eles ficam ao lado do executavel e sao lidos por DataBase.app_dir().

a = Analysis(
    ['Checkers.py'],
    pathex=[],
    binaries=[],
    datas=[('board_brown.png', '.'), ('FreeSansBold.ttf', '.')],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['matplotlib', 'pandas', 'scipy'],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='Checkers',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    name='Checkers',
)
