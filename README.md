# 📊 Trading AI Analyzer PRO

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.50%2B-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Ollama](https://img.shields.io/badge/Ollama-Mistral-black?logo=ollama&logoColor=white)](https://ollama.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Tableau de bord d'analyse technique combinant des **données de marché Yahoo Finance** (yfinance) et un **commentaire rédigé par un LLM local** (Ollama / Mistral), sur Forex, Crypto, Actions et Indices. Gratuit ; le LLM tourne en local.

> ⚠️ **Outil éducatif, pas un conseil en investissement.** Le signal ACHAT / VENTE / ATTENTE est rédigé par un modèle de langage : il n'est ni déterministe, ni vérifié, ni backtesté. Ce n'est pas un bot de trading : aucun ordre n'est passé.

---

## ✨ Fonctionnalités

- 📈 **Données de marché** — Bougies OHLCV Yahoo Finance via `yfinance` (source non officielle, cotations possiblement différées selon la place ; la dernière bougie peut être en cours de formation)
- 🔢 **Indicateurs techniques** — EMA 20/50/200, RSI 14, MACD, Bandes de Bollinger calculés via `pandas-ta`
- 📊 **Graphiques interactifs** — Chandeliers japonais + indicateurs superposés via `Plotly`
- 🤖 **Commentaire IA** — Texte généré par **Mistral** via Ollama, en local. Si Ollama est indisponible, un avertissement s'affiche et seuls le graphique et les indicateurs sont présentés
- 🗂️ **Plusieurs timeframes** — 1d / 4h / 15m côte à côte (trois analyses indépendantes, sans synthèse entre elles) ou timeframe unique (5m, 15m, 1h, 4h, 1d)
- 🌍 **Large couverture** — 4 catégories d'actifs : Forex, Crypto, Actions (US & FR), Indices
- 🔒 **Confidentialité** — Le LLM tourne en local : aucune donnée n'est envoyée à un service d'IA. En revanche, chaque analyse interroge Yahoo Finance, qui reçoit le symbole demandé et votre adresse IP

---

## 🗂️ Actifs supportés

| Catégorie | Exemples |
|-----------|----------|
| **Forex** | EUR/USD, GBP/USD, USD/JPY, AUD/USD… (8 paires) |
| **Crypto** | Bitcoin, Ethereum, Solana, BNB, Cardano… (8 actifs) |
| **Actions** | Apple, NVIDIA, Tesla, LVMH, TotalEnergies… (10 titres) |
| **Indices** | S&P 500, Nasdaq 100, CAC 40, DAX 40, Dow Jones |

---

## 📁 Structure du projet

```
trading-analyzer/
├── app.py              # Interface Streamlit (uniquement l'interface)
├── trading_analyzer/   # Logique testable, sans Streamlit
│   ├── config.py       # Actifs, unités de temps, historiques, réglages Ollama
│   ├── data/yahoo.py   # Téléchargement Yahoo, bougies clôturées, MIN_BARS
│   ├── indicators.py   # EMA, RSI, MACD, Bollinger (pandas-ta)
│   └── llm/            # Prompt et appel d'Ollama
├── tests/              # Suite pytest (hors réseau ; -m network pour Yahoo réel)
├── test_setup.py       # Script de vérification d'installation
├── pyproject.toml      # Métadonnées, bornes des dépendances, config ruff/mypy/pytest
├── requirements.txt    # Versions figées (à utiliser pour installer)
├── requirements-dev.txt # Outils de développement figés (pytest, ruff, mypy)
├── setup.sh            # Script d'installation (Mac/Linux)
├── setup.bat           # Script d'installation (Windows)
├── LICENSE             # Licence MIT
├── docs/               # Audit technique
└── README.md
```

---

## 🚀 Installation

### Prérequis

| Composant | Version | Lien |
|-----------|---------|------|
| Python    | 3.12+ (requis par `pandas-ta` 0.4.x) | [python.org](https://python.org) |
| Ollama    | Latest  | [ollama.com](https://ollama.com) |
| RAM libre | ~4,5 Gio pour charger Mistral 7B | — |

### 1. Cloner le projet

```bash
git clone https://github.com/Bull1016/trading-analyzer.git
cd trading-analyzer
```

### 2. Installer les dépendances Python

**Mac/Linux :**

```bash
chmod +x setup.sh
./setup.sh
```

**Windows :**

```cmd
setup.bat
```

**Ou manuellement :**

```bash
python3.12 -m venv venv     # ou tout Python >= 3.12
source venv/bin/activate    # Mac/Linux
# venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

### 3. Installer et configurer Ollama

```bash
# Installer Ollama (si pas déjà fait)
# → https://ollama.com/download

# Télécharger le modèle Mistral (première fois : ~4 GB)
ollama pull mistral
```

---

## 🏃 Lancer l'application

**1. Vérifier qu'Ollama tourne.** Après installation, Ollama fonctionne en général comme service d'arrière-plan. Sinon, lancez-le dans un terminal dédié :

```bash
ollama serve
```

**2. Lancer l'application Streamlit :**

```bash
source venv/bin/activate    # Mac/Linux
# venv\Scripts\activate     # Windows
streamlit run app.py
```

L'application s'ouvre automatiquement sur **http://localhost:8501**

### Vérifier l'installation

```bash
python test_setup.py
```

### Configuration (variables d'environnement)

| Variable | Défaut | Rôle |
|----------|--------|------|
| `OLLAMA_MODEL` | `mistral` | Modèle Ollama utilisé |
| `OLLAMA_HOST` | `http://localhost:11434` | Adresse du serveur Ollama |
| `OLLAMA_TIMEOUT` | `180` | Délai maximal d'une réponse du LLM, en secondes |

### Tests et contrôles

```bash
pip install -r requirements-dev.txt
pytest              # tests hors réseau (Yahoo et Ollama simulés)
pytest -m network   # tests d'intégration avec Yahoo Finance
ruff check .
mypy
```

---

## 💡 Utilisation

1. **Choisir la catégorie** — Forex, Crypto, Actions ou Indices dans la barre latérale
2. **Sélectionner l'actif** — Parmi les actifs disponibles dans la catégorie
3. **Choisir le mode** — Multi-Timeframe (1D + 4H + 15m simultanés) ou Timeframe Unique
4. **Lancer l'analyse** — Cliquer sur 🚀 Lancer l'analyse
5. **Consulter les résultats** — Graphique interactif + analyse IA + tableau de données pour chaque timeframe. Les résultats restent affichés quand on modifie un réglage ; relancer l'analyse pour les mettre à jour.

Les indicateurs sont calculés sur les **bougies clôturées** uniquement : la bougie en cours de formation est écartée, et le dernier prix connu est affiché à part. L'historique téléchargé (5 ans en 1d, 730 jours en 1h/4h, 60 jours en 5m/15m) est plus long que la fenêtre affichée, pour que l'EMA 200 soit fiable. Un actif qui compte moins de 250 bougies clôturées est refusé avec un message explicite. Les téléchargements sont mis en cache 5 minutes.

### Ce que contient chaque rapport

- **Graphique** — Chandeliers + EMA 20/50/200 + Bandes de Bollinger + RSI
- **Analyse IA** — Tendance, momentum, niveaux clés et signal ACHAT / VENTE / ATTENTE
- **Tableau de données** — Les 10 dernières bougies avec tous les indicateurs calculés

---

## 🔧 Troubleshooting

| Erreur | Solution |
|--------|----------|
| `ModuleNotFoundError` | `pip install -r requirements.txt` |
| `pip install` échoue sur `pandas-ta` | Utiliser Python 3.12 ou plus récent |
| « Analyse IA indisponible » + `Failed to connect to Ollama` | Lancer Ollama : `ollama serve` |
| « Analyse IA indisponible » + `model 'mistral' not found` | `ollama pull mistral` |
| « Analyse IA indisponible » + `requires more system memory` | Libérer de la RAM (~4,5 Gio nécessaires) |
| « Données indisponibles » | Vérifier la connexion internet ou changer de timeframe ; Yahoo limite parfois le nombre de requêtes |
| « historique trop court » | L'actif compte moins de 250 bougies clôturées sur cette unité de temps |

---

## 🚀 Améliorations futures

- [ ] Reconnaissance de patterns graphiques (Head & Shoulders, Double Bottom…)
- [ ] Sauvegarde de l'historique d'analyses
- [ ] Export des analyses en PDF
- [ ] Support de modèles alternatifs (LLaMA 3, Gemma…)
- [ ] Alertes prix configurables
- [ ] Backtesting des signaux générés

---

## 🤝 Contributing

Les contributions sont les bienvenues ! Pour contribuer :

1. Fork le projet
2. Crée une branche (`git checkout -b feature/ma-feature`)
3. Commit tes changements (`git commit -m 'Ajout de ma feature'`)
4. Push (`git push origin feature/ma-feature`)
5. Ouvre une Pull Request

---

## ⚠️ Avertissement légal

Cette application est à titre **éducatif uniquement**. Ne l'utilisez pas comme conseil d'investissement. Les signaux générés par l'IA sont automatiques, non déterministes, non vérifiés et non backtestés. Les données Yahoo Finance ne sont pas garanties (source non officielle, délais possibles). Toute décision de trading doit être validée par un analyste humain qualifié.

---

## 📚 Ressources

- [Streamlit](https://docs.streamlit.io) — Framework UI
- [yfinance](https://github.com/ranaroussi/yfinance) — Données de marché
- [pandas-ta](https://github.com/twopirllc/pandas-ta) — Indicateurs techniques
- [Plotly](https://plotly.com/python/) — Graphiques interactifs
- [Ollama](https://github.com/ollama/ollama) — LLM local
- [Mistral](https://mistral.ai) — Modèle de langage

---

## 📝 Licence

Ce projet est sous licence [MIT](LICENSE).

---

**Questions ?** Crée une [issue](https://github.com/Bull1016/trading-analyzer/issues) sur GitHub.
