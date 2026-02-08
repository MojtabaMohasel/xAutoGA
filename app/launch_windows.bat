@echo off
setlocal enabledelayedexpansion

:: 1. Define the Environment Name
set ENV_NAME=xAutoGA

:: 2. Search for Conda installation
echo Searching for Conda...
set "CONDA_EXE="

:: Check common installation paths
for %%p in (
    "%ProgramData%\miniconda3\Scripts\conda.exe"
    "%ProgramData%\anaconda3\Scripts\conda.exe"
    "%USERPROFILE%\miniconda3\Scripts\conda.exe"
    "%USERPROFILE%\anaconda3\Scripts\conda.exe"
    "%LocalAppData%\miniconda3\Scripts\conda.exe"
    "%LocalAppData%\anaconda3\Scripts\conda.exe"
) do (
    if exist %%p (
        set "CONDA_EXE=%%~p"
        goto :FOUND_CONDA
    )
)

:FOUND_CONDA
if "%CONDA_EXE%"=="" (
    echo [ERROR] Could not find Anaconda or Miniconda.
    pause
    exit /b
)

:: 3. Get the path to activate.bat
:: If conda is in ...\Scripts\conda.exe, activate is in ...\Scripts\activate.bat
for %%i in ("%CONDA_EXE%") do set "SCRIPTS_DIR=%%~dpi"
set "ACTIVATE_BAT=%SCRIPTS_DIR%activate.bat"

echo Found Scripts at: %SCRIPTS_DIR%

:: 4. Activate Environment
echo Activating %ENV_NAME%...
call "%ACTIVATE_BAT%" %ENV_NAME%

call "%CONDA_EXE%" config --set ssl_verify no >nul 2>&1
call "%CONDA_EXE%" config --set channel_priority flexible >nul 2>&1


:: 5. Check if activation actually worked (check if python is now the conda one)
python -c "import sys; exit(0 if '%ENV_NAME%' in sys.prefix else 1)" >nul 2>&1
if %errorlevel% neq 0 (
    echo [INFO] Environment '%ENV_NAME%' not found or not active. Creating/Updating...
    :: Use 'call' with the base conda command to create the env
    call "%CONDA_EXE%" env create -f environment.yml

    echo Re-activating...
    call "%ACTIVATE_BAT%" %ENV_NAME%
    pip install "numpy==2.2.6" "ruleopt==1.1.4" "ortools==9.11.4210" "rulekit==2.1.24.2" "openai==2.6.1"
)

:: 6. Fix the Matplotlib Home Directory error
set MPLCONFIGDIR=%TEMP%\matplotlib_cache
if not exist "%MPLCONFIGDIR%" mkdir "%MPLCONFIGDIR%"

:: 7. Run the App
echo Launching xAutoGA...
:: Ensure we use the python inside the environment
python gui.py

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Application crashed or failed to start.
    pause
)
