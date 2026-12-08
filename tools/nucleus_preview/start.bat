@echo off
setlocal DisableDelayedExpansion
if not defined PREVIEW_PYTHON goto workbench_python
pushd "%~dp0..\.."
if errorlevel 1 exit /b 1
"%PREVIEW_PYTHON%" -X utf8 -m tools.nucleus_preview.server %*
set "PREVIEW_EXIT=%ERRORLEVEL%"
popd
exit /b %PREVIEW_EXIT%

:workbench_python
"%~dp0..\..\run.bat" --preview %*
