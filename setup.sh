#!/bin/bash
# Script de setup pour Trading Analyzer

echo "🚀 Installation de Trading Analyzer..."

# Vérifie Python >= 3.12 (requis par pandas-ta 0.4.x)
PYTHON=""
for candidate in python3.13 python3.12 python3; do
    if command -v "$candidate" &> /dev/null && "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
        PYTHON="$candidate"
        break
    fi
done
if [ -z "$PYTHON" ]; then
    echo "❌ Python 3.12 ou plus récent est requis. Télécharge-le depuis python.org"
    exit 1
fi

echo "✅ Python trouvé : $("$PYTHON" --version)"

# Crée l'env virtuel
echo "Création de l'environnement virtuel..."
"$PYTHON" -m venv venv || exit 1

# Active l'env
echo "Activation de l'environnement..."
source venv/bin/activate

# Installe les dépendances
echo "Installation des dépendances Python..."
pip install --upgrade pip
pip install -r requirements.txt || { echo "❌ Échec de l'installation des dépendances"; exit 1; }

echo ""
echo "================================"
echo "✅ Installation complète!"
echo "================================"
echo ""
echo "Étapes suivantes :"
echo ""
echo "1. Installe Ollama depuis ollama.com (il tourne ensuite en service ;"
echo "   sinon lance-le avec : ollama serve)"
echo ""
echo "2. Télécharge le modèle Mistral (~4 Go, ~4,5 Gio de RAM libre nécessaires) :"
echo "   ollama pull mistral"
echo ""
echo "3. Vérifie l'installation :"
echo "   source venv/bin/activate"
echo "   python test_setup.py"
echo ""
echo "4. Lance l'app :"
echo "   streamlit run app.py"
echo ""
