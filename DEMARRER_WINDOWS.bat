@echo off
setlocal
cd /d "%~dp0"
title TimeGenBench Pro V3 - Demarrage
echo Verification des fichiers...
for %%F in (app.py requirements.txt benchmark.py workspace.py copilot.py pro_dashboard.py server_ai.py styles.css) do (
  if not exist "%%F" (
    echo ERREUR : %%F est manquant. Extraire le ZIP complet dans un nouveau dossier.
    pause
    exit /b 1
  )
)
where python >nul 2>&1
if errorlevel 1 (
  echo Python n'est pas disponible dans le PATH.
  echo Installer Python 3.11 ou 3.12 et cocher Add Python to PATH.
  pause
  exit /b 1
)
echo Installation / verification des dependances...
python -m pip install -r requirements.txt
if errorlevel 1 (
  echo L'installation a echoue. Verifier le message ci-dessus.
  pause
  exit /b 1
)
echo Lancement de Streamlit...
python -m streamlit run app.py
if errorlevel 1 pause
endlocal
