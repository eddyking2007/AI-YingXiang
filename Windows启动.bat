@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
pushd "%~dp0" || exit /b 1
title AI映像
set "WIN=runtime\win-x64"
set "PY=%WIN%\python\python.exe"
set "ARCHIVE=%WIN%\python311.tar.gz"
set "DIGEST=6d08094757f2f7a0dc7bd6f64bdbd4cab2210c4ba203344cd496b1d506c0379e"
set "URL=https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.11.18%%2B20261215-x86_64-pc-windows-msvc-install_only_stripped.tar.gz"
set "QT_PLUGIN_PATH="
set "QT_QPA_PLATFORM_PLUGIN_PATH="
if /i "%PROCESSOR_ARCHITECTURE%"=="AMD64" goto setup
if /i "%PROCESSOR_ARCHITEW6432%"=="AMD64" goto setup
echo 这个版本适用于 Intel 或 AMD 的 64 位 Windows 电脑。
goto failed

:setup
if not exist requirements.txt goto incomplete
if exist "%PY%" goto dependencies
if not exist "%WIN%" mkdir "%WIN%" || goto failed
if exist "%ARCHIVE%" goto verify
echo 正在从 Astral 下载独立版 Python 3.11，只会安装到当前文件夹。
"%SystemRoot%\System32\curl.exe" -fLsS --retry 3 --connect-timeout 20 --proto "=https" --proto-redir "=https" "%URL%" -o "%ARCHIVE%.part" || goto failed
move /y "%ARCHIVE%.part" "%ARCHIVE%" >nul || goto failed

:verify
echo 正在校验并展开 Python 运行环境…
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoProfile -NonInteractive -Command "if ((Get-FileHash -LiteralPath $env:ARCHIVE -Algorithm SHA256 -ErrorAction Stop).Hash -ne $env:DIGEST) { exit 1 }" || goto checksum
set "STAGE=%WIN%\unpack-%random%-%random%"
mkdir "%STAGE%" || goto failed
"%SystemRoot%\System32\tar.exe" -xzf "%ARCHIVE%" -C "%STAGE%" || goto failed
if not exist "%STAGE%\python\python.exe" goto incomplete
if exist "%WIN%\python" goto incomplete
move "%STAGE%\python" "%WIN%\python" >nul || goto failed
rmdir "%STAGE%"

:dependencies
if not exist "%WIN%\ready.txt" goto install
"%SystemRoot%\System32\fc.exe" /b "requirements.txt" "%WIN%\ready.txt" >nul 2>&1
if not errorlevel 1 goto launch

:install
if not exist "%WIN%\wheels\*.whl" goto online
echo 正在本地安装随附组件，首次启动可能需要几分钟。
"%PY%" -I -B -m pip --isolated --disable-pip-version-check install --no-input --no-cache-dir --no-compile --no-warn-script-location --only-binary=:all: --no-index --find-links "%WIN%\wheels" -r requirements.txt || goto failed
goto check

:online
echo 正在从 PyPI 下载应用组件，首次启动可能需要几分钟。
"%PY%" -I -B -m pip --isolated --disable-pip-version-check install --no-input --no-cache-dir --no-compile --no-warn-script-location --only-binary=:all: -r requirements.txt || goto failed

:check
"%PY%" -I -B -m pip --isolated --disable-pip-version-check check || goto failed
"%PY%" -I -B -c "from PySide6 import QtWidgets; import cv2, numpy, onnx, onnxruntime, pyvirtualcam, cv2_enumerate_cameras" || goto missingdll
copy /y "requirements.txt" "%WIN%\ready.txt" >nul || goto failed

:launch
if /i "%~1"=="--prepare-only" goto done
if not exist main.py goto incomplete
echo 正在启动AI映像…
"%PY%" -E -s -B -X utf8 "main.py" || goto failed
:done
popd
exit /b 0

:checksum
move "%ARCHIVE%" "%ARCHIVE%.invalid-%random%" >nul || goto failed
echo 运行包校验未通过。请重新启动以获取完整运行包。
goto failed
:incomplete
echo 文件不完整。请将整个压缩包解压至新的可写目录，再双击启动。
goto failed
:missingdll
echo 如提示缺少运行库，请检查 Microsoft Visual C++ x64 运行库。
echo https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist
:failed
echo 启动失败。请检查上方信息，确认目录可写、磁盘空间充足。
if /i not "%~1"=="--prepare-only" pause
popd
exit /b 1
