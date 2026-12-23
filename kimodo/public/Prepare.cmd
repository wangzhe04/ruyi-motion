@echo off
setlocal
cd /d "%~dp0" 2>nul || goto network
chcp 65001 >nul
if not exist "tools\uv.exe" goto unpack
echo Ruyi Motion Engine 2.1 - online preparation for Windows x64
echo Read README.md and RuyiMotion\NOTICE.md before use.
echo Keep this window open. The first download needs about 32 GB.
set "UV_HTTP_TIMEOUT=600"
if not defined UV_HTTP_RETRIES set "UV_HTTP_RETRIES=10"
set "UV_PYTHON_INSTALL_DIR=%~dp0tools\python"
if not defined UV_CACHE_DIR set "UV_CACHE_DIR=%~dp0tools\cache\uv"
set "UV_PYTHON_BIN_DIR=%~dp0tools\bin"
set "VIRTUAL_ENV="
set "HF_ENDPOINT=https://huggingface.co"
set "HF_HUB_DISABLE_XET=1"
set "HF_HUB_DOWNLOAD_TIMEOUT=120"
set "HF_DEBUG=0"
tools\uv.exe python install --no-config --no-bin --no-registry 3.11.15 || goto fail
set "RUN=tools\uv.exe run --no-config --no-project --managed-python --python 3.11.15 --with huggingface-hub==1.26.1"
if /I "%~1"=="login" (
    %RUN% hf auth login --no-add-to-git-credential || goto fail
    echo Login complete. Run Prepare.cmd to download and verify the models.
    pause
    exit /b 0
)
%RUN% python -I -X utf8 -u tools\prepare.py %~1 || goto fail
if /I "%~1"=="register" (
    RuyiMotion\runtime\python.exe -I -X utf8 RuyiMotion\install.py register || goto fail
    echo Registered. Restart Ruyi Workbench.
)
if /I not "%~1"=="register" echo To install here, run RuyiMotion\Register.cmd.
if /I not "%~1"=="unattended" pause
exit /b 0
:fail
echo Preparation failed. Check the message above, then run this file again to resume.
if /I not "%~1"=="unattended" pause
exit /b 1
:unpack
echo 请先把整个 ZIP 完整解压出来，再运行解压后的这个文件。
echo Extract the whole ZIP first, then run this file in the extracted folder.
if /I not "%~1"=="unattended" pause
exit /b 1
:network
chcp 65001 >nul
echo 不能在网络路径里运行。请把整个文件夹复制到本机硬盘，例如 D:\RM，再运行一次。
echo This cannot run from a network path. Copy the whole folder to a drive of this computer, such as D:\RM, and run this again.
if /I not "%~1"=="unattended" pause
exit /b 1
