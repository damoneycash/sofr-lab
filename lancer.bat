@echo off
rem SOFR Lab : installe ce qu'il faut la premiere fois, puis lance le site et ouvre le navigateur.
rem Texte sans accents : l'encodage de la console Windows varie d'un poste a l'autre.
setlocal
title SOFR Lab
cd /d "%~dp0"
if errorlevel 1 goto nofolder
set "PYTHONUTF8=1"
set "VPY=.venv\Scripts\python.exe"

rem Environnement present et utilisable ?
if not exist "%VPY%" goto findpython
"%VPY%" -c "import sys" >nul 2>nul
if not errorlevel 1 goto packages

:findpython
rem Le lanceur py d'abord, puis python. Le faux python du Microsoft Store echoue a ce test.
set "PY=py -3"
%PY% -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>nul
if not errorlevel 1 goto makevenv
set "PY=python"
%PY% -c "import sys; sys.exit(sys.version_info < (3, 11))" >nul 2>nul
if not errorlevel 1 goto makevenv
echo.
echo Python 3.11 ou plus recent est introuvable.
echo 1. Installez-le depuis https://www.python.org/downloads/
echo 2. Cochez "Add python.exe to PATH" pendant l'installation.
echo 3. Relancez lancer.bat.
goto failed

:makevenv
echo Creation de l'environnement Python...
%PY% -m venv --clear .venv
if errorlevel 1 goto novenv

:packages
rem Reinstalle seulement si requirements.txt a change depuis la derniere installation reussie.
fc /b requirements.txt .venv\requirements.ok >nul 2>nul
if not errorlevel 1 goto run
echo Installation des bibliotheques. Comptez plusieurs minutes la premiere fois...
"%VPY%" -m pip install --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto nopackages
copy /y requirements.txt .venv\requirements.ok >nul

:run
"%VPY%" -m web.launch
if errorlevel 1 goto failed
goto end

:nofolder
echo Impossible d'ouvrir le dossier du projet. Copiez-le sur votre disque, par exemple dans Documents.
goto failed

:novenv
echo La creation de l'environnement a echoue. Verifiez que le dossier n'est pas en lecture seule.
goto failed

:nopackages
echo L'installation a echoue. Verifiez la connexion Internet, puis relancez lancer.bat.

:failed
echo.
pause
exit /b 1

:end
endlocal
