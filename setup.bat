@echo off
REM Script de setup pour Trading Analyzer sur Windows

echo 🚀 Installation de Trading Analyzer...
echo.

REM Vérifie Python >= 3.12 (requis par pandas-ta 0.4.x)
python -c "import sys; sys.exit(sys.version_info < (3, 12))" >nul 2>&1
if errorlevel 1 (
    echo ❌ Python 3.12 ou plus récent est requis. Télécharge-le depuis python.org
    pause
    exit /b 1
)

echo ✅ Python trouvé
echo.

REM Crée l'env virtuel
echo Création de l'environnement virtuel...
python -m venv venv

REM Active l'env
echo Activation de l'environnement...
call venv\Scripts\activate.bat

REM Installe les dépendances
echo Installation des dépendances Python...
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
    echo ❌ Échec de l'installation des dépendances
    pause
    exit /b 1
)

echo.
echo ================================
echo ✅ Installation complète!
echo ================================
echo.
echo Étapes suivantes :
echo.
echo 1. Installe Ollama depuis ollama.com (il tourne ensuite en arrière-plan)
echo.
echo 2. Télécharge le modèle Mistral (~4 Go, ~4,5 Gio de RAM libre nécessaires) :
echo    ollama pull mistral
echo.
echo 3. Vérifie l'installation :
echo    venv\Scripts\activate.bat
echo    python test_setup.py
echo.
echo 4. Lance l'app :
echo    streamlit run app.py
echo.
pause
