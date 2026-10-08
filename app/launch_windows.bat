@echo off
setlocal enabledelayedexpansion

:: 0. DEBUG START
echo [1/3] Script has launched successfully.
echo [2/3] Folder path: "%~dp0"
echo [3/3] Searching for Anaconda...

:: 1. Define the Environment Name
set "ENV_NAME=xAutoGA"

:: 2. Search for Conda installation
set "CONDA_EXE="

for %%p in (
    "%ProgramData%\miniconda3\Scripts\conda.exe"
    "%ProgramData%\anaconda3\Scripts\conda.exe"
    "%USERPROFILE%\miniconda3\Scripts\conda.exe"
    "%USERPROFILE%\anaconda3\Scripts\conda.exe"
    "%LocalAppData%\miniconda3\Scripts\conda.exe"
    "%LocalAppData%\anaconda3\Scripts\conda.exe"
) do (
    if exist "%%~p" (
        set "CONDA_EXE=%%~p"
        goto :FOUND_CONDA
    )
)

:FOUND_CONDA
if "%CONDA_EXE%"=="" (
    echo [ERROR] Could not find Anaconda. Please ensure it is installed.
    pause
    exit /b
)

for %%i in ("%CONDA_EXE%") do set "SCRIPTS_DIR=%%~dpi"
set "ACTIVATE_BAT=%SCRIPTS_DIR%activate.bat"

:: 3. Check if Environment Exists
echo Checking for environment: %ENV_NAME%...
call "%CONDA_EXE%" env list | findstr /C:"%ENV_NAME%" >nul
if %errorlevel% neq 0 goto :INSTALL_ENV

:ACTIVATE_AND_RUN
echo [INFO] Activating environment...
call "%ACTIVATE_BAT%" "%ENV_NAME%"
goto :LAUNCH_APP

:INSTALL_ENV
echo [INFO] Environment '%ENV_NAME%' not found. Starting installation...
call "%CONDA_EXE%" config --set ssl_verify no
call "%CONDA_EXE%" create -n "%ENV_NAME%" python=3.10 -y

echo [2/4] Activating for installation...
call "%ACTIVATE_BAT%" "%ENV_NAME%"

echo [3/4] Installing GUI Engine...
pip install PyQt6==6.11.0 PyQt6-Qt6==6.11.1 PyQt6-sip==13.11.1

echo [4/4] Installing AI and Support Libraries...
pip install numpy==1.26.4 pandas==2.3.3 matplotlib==3.10.9 tensorflow==2.21.0
pip install markdown==3.10.2 rich==15.0.0 scikit-learn==1.7.2 scipy==1.15.3 watchdog==6.0.0 seaborn==0.13.2 openpyxl==3.1.5 natsort==8.4.0 typeguard==4.5.2 openai==2.41.1

goto :LAUNCH_APP

:LAUNCH_APP
echo Launching xAutoGA...
set "MPLCONFIGDIR=%TEMP%\matplotlib_cache"
if not exist "%MPLCONFIGDIR%" mkdir "%MPLCONFIGDIR%"

:: MOVE TO THE CURRENT DIRECTORY SAFELY
cd /d "%~dp0"

:: RUN THE APP
python gui.py

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Application crashed.
    pause
)
exit /b
