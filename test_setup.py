#!/usr/bin/env python3
"""
Script de diagnostic de l'installation de Trading AI Analyzer PRO.

Vérifie la version de Python, les imports, puis que le serveur Ollama répond
et que le modèle est installé. Ce n'est pas une suite de tests unitaires.
"""

import sys

OLLAMA_MODEL = "mistral"

print("=" * 60)
print("🧪 Vérification de l'installation Trading AI Analyzer PRO")
print("=" * 60)
print()

all_ok = True

# Version de Python (pandas-ta 0.4.x exige Python >= 3.12)
if sys.version_info >= (3, 12):  # noqa: UP036 — diagnostic volontaire
    print(f"✅ Python {sys.version.split()[0]}")
else:
    print(f"❌ Python {sys.version.split()[0]} — Python 3.12 ou plus récent est requis")
    all_ok = False
print()

# Imports Python
dependencies = [
    ("streamlit", "Streamlit"),
    ("yfinance", "yfinance"),
    ("pandas", "Pandas"),
    ("pandas_ta", "Pandas-TA"),
    ("plotly", "Plotly"),
    ("ollama", "Ollama (client Python)"),
    ("httpx", "httpx"),
    ("numpy", "NumPy"),
]

print("Vérification des packages Python :")
for module_name, display_name in dependencies:
    try:
        __import__(module_name)
        print(f"  ✅ {display_name}")
    except ImportError as e:
        print(f"  ❌ {display_name} — non installé ({e})")
        all_ok = False
print()

# Serveur Ollama et modèle
print("Vérification d'Ollama :")
try:
    import ollama

    ollama.list()  # échoue si le serveur ne répond pas
    print("  ✅ Serveur Ollama joignable")
    try:
        ollama.show(OLLAMA_MODEL)
        print(f"  ✅ Modèle '{OLLAMA_MODEL}' installé")
        print("  ℹ️  Le chargement du modèle demande environ 4,5 Gio de RAM libre.")
    except ollama.ResponseError as e:
        print(f"  ❌ Modèle '{OLLAMA_MODEL}' absent ({e.error}) → ollama pull {OLLAMA_MODEL}")
        all_ok = False
except ImportError:
    print("  ❌ Client Python 'ollama' non installé")
    all_ok = False
except Exception as e:  # noqa: BLE001 — diagnostic : on affiche toute erreur de connexion
    print(f"  ❌ Serveur Ollama injoignable : {e}")
    print("     → Installez Ollama (ollama.com) puis lancez-le : ollama serve")
    all_ok = False

print()
print("=" * 60)

if all_ok:
    print("✅ Installation complète.")
    print()
    print("Lancez l'application : streamlit run app.py")
else:
    print("❌ Certaines vérifications ont échoué.")
    print()
    print("Solutions :")
    print("1. Utilisez Python >= 3.12 et réinstallez : pip install -r requirements.txt")
    print("2. Installez Ollama depuis ollama.com, puis : ollama pull mistral")
    print("=" * 60)
    sys.exit(1)

print("=" * 60)
