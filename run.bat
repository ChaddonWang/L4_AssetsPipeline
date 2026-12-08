@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0"
if errorlevel 1 exit /b 1
set "PYTHONUTF8=1"
set "APP_PYTHON=.venv-windows\Scripts\python.exe"
if exist "%APP_PYTHON%" goto dependencies

py -3.11-64 -c "import sys, sysconfig; sys.exit(sysconfig.get_platform() != 'win-amd64')" >nul 2>&1
if not errorlevel 1 goto create_with_launcher
python -c "import sys, sysconfig; sys.exit(not (sys.version_info >= (3, 11) and sysconfig.get_platform() == 'win-amd64'))" >nul 2>&1
if errorlevel 1 goto missing_python
python -m venv .venv-windows
if errorlevel 1 goto setup_failed
goto dependencies

:create_with_launcher
py -3.11-64 -m venv .venv-windows
if errorlevel 1 goto setup_failed

:dependencies
"%APP_PYTHON%" -c "import PySide6, requests, PIL, numpy, scipy, skimage, trimesh, xatlas, manifold3d, networkx, pymeshlab, tetgen, meshio, coacd, rtree, pxr, assimp_py, win32cred, win32job; from shapely import constrained_delaunay_triangles; from PySide6 import QtWebEngineWidgets; assert (6, 8) <= tuple(map(int, PySide6.__version__.split('.')[:2])) < (6, 13)" >nul 2>&1
if not errorlevel 1 goto launch
"%APP_PYTHON%" -m pip install --only-binary=:all: -e .
if errorlevel 1 goto setup_failed

:launch
"%APP_PYTHON%" main.py %*
set "APP_EXIT=%ERRORLEVEL%"
if not "%APP_EXIT%"=="0" if "%~1"=="" pause
popd
exit /b %APP_EXIT%

:missing_python
echo Install 64-bit Python 3.11 from python.org, then run this file again.
goto setup_failed

:setup_failed
echo Setup failed. See the messages above for details.
if "%~1"=="" pause
popd
exit /b 1
