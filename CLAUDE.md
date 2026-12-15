# CLAUDE.md — Trading Analyzer

Ce fichier donne le contexte du projet à Claude Code.

## Ce qu'est le projet

Un tableau de bord Streamlit d'**analyse technique** :
1. il télécharge les bougies OHLCV depuis Yahoo Finance (`yfinance`) ;
2. il calcule les indicateurs EMA 20/50/200, RSI 14, MACD 12/26/9 et Bollinger 20/2 (`pandas-ta`) ;
3. il calcule un signal ACHAT/VENTE/ATTENTE déterministe, avec stop et objectif ATR, et une synthèse multi-timeframe (`signals/`) ;
4. il backteste la stratégie sur l'historique téléchargé, coûts inclus (`backtest.py`) ;
5. il affiche un graphique (`plotly`) ;
6. il demande à un LLM local, Mistral via Ollama, d'expliquer ce signal (sortie JSON, `temperature=0`, rejet si le signal diffère) ;
7. il ajoute chaque analyse à un journal SQLite en ajout seul (`journal.py`).

**Ce n'est pas un bot de trading.** Le projet ne contient aucune exécution d'ordres, aucun courtier et aucune gestion du risque. Le backtest est une simulation, pas une exécution.

`app.py` ne contient que l'interface Streamlit, exécutée au niveau du module : importer `app.py` lance donc l'interface. La logique testable est dans le paquet `trading_analyzer/` (`config`, `data/`, `indicators`, `signals/`, `llm/`, `backtest`, `journal`), sans aucun appel `st.*`. Les tests sont dans `tests/`.

L'audit complet et le plan de correction se trouvent dans [docs/AUDIT_2026-12-14.md](docs/AUDIT_2026-12-14.md). Consulte-le avant toute modification d'envergure.

## Commandes

```bash
python3.12 -m venv venv && source venv/bin/activate   # Python >= 3.12 requis (pandas-ta 0.4.x)
pip install -r requirements.txt
ollama pull mistral                                    # environ 4,5 Gio de RAM libre nécessaires
streamlit run app.py
python test_setup.py                                   # vérifie Python, les imports et Ollama
python -m trading_analyzer.backtest --interval 1d      # rapport de backtest par actif (appelle Yahoo)
python -m trading_analyzer.backtest --interval 1d --walk-forward   # validation hors échantillon
pip install -r requirements-dev.txt
pytest                                                 # hors réseau ; pytest -m network pour Yahoo réel
ruff check . && mypy
```

Les tests d'interface utilisent `streamlit.testing.v1.AppTest` (voir `tests/test_app.py`) : Yahoo est simulé en remplaçant `trading_analyzer.data.yahoo.yf.download`, Ollama en remplaçant `trading_analyzer.llm.client.default_client`. Vide `st.cache_data` entre deux tests. La fixture autouse `_isolated_journal` (`tests/conftest.py`) redirige le journal vers un fichier temporaire : aucun test ne doit écrire dans `journal/`.

## Règles impératives

- **Aucun ordre réel.** N'ajoute jamais de code qui transmet un ordre à un courtier ou à une plateforme d'échange sans que ces quatre conditions soient réunies :
  - un mode `paper` actif par défaut ;
  - un module de risque testé (limites de taille, d'exposition et de perte journalière) ;
  - un identifiant d'ordre idempotent ;
  - un accord explicite de l'utilisateur.
- **Aucun secret dans le code.** Les clés d'API passent par des variables d'environnement ou par `.streamlit/secrets.toml`, deux emplacements déjà ignorés par git.
- **Le LLM explique, il ne décide pas.** Tout signal ACHAT/VENTE/ATTENTE est calculé de façon déterministe en Python (`trading_analyzer.signals`). Le LLM reçoit ces faits et rédige une explication avec `temperature=0` et une sortie JSON structurée.
- **Ne jamais présenter une erreur comme une analyse.** Une indisponibilité d'Ollama ou de Yahoo doit s'afficher comme une erreur ou un avertissement.
- **Calculer les signaux sur des bougies clôturées.** La dernière bougie renvoyée par yfinance est souvent en cours de formation.
- **Pas de look-ahead dans le backtest.** Le signal de la bougie t n'utilise que les données ≤ t et l'entrée se fait à l'ouverture de t+1. Toute stratégie implémente `directions(df)`, qui doit coïncider avec `evaluate` sur chaque préfixe (test dans `tests/test_backtest.py`).
- **Garder `import pandas_ta as ta`.** ruff le signale comme inutilisé, mais il est nécessaire : il enregistre l'accesseur `df.ta`. Ajoute `# noqa: F401` plutôt que de le supprimer.

## Pièges connus (vérifiés)

- `yf.download` renvoie des colonnes **multi-index**. Elles sont aplaties avec `get_level_values(0)`.
- Les noms de colonnes de pandas-ta changent selon la version (`BBU_20_2.0_2.0` aujourd'hui). Cherche-les par préfixe, jamais par nom exact.
- Limites d'historique Yahoo : 60 jours maximum pour 5m et 15m, 730 jours maximum pour 1h et 4h.
- Le volume vaut 0 pour le Forex et certains indices.
- Sur les actions, Yahoo aligne les bougies 4h sur la séance : on obtient 2 bougies par jour, de durées inégales.
- Une EMA 200 calculée sur `period="1y"` en `1d` est biaisée (seulement environ 52 valeurs valides). Télécharge un historique plus long que la fenêtre affichée.
- Le paramètre Streamlit `use_container_width` est déprécié. Utilise `width="stretch"`.

## Conventions

- Code, commentaires et interface en **français**. Noms de fonctions et de variables en anglais, en snake_case.
- Fais des changements ciblés. Ne propose pas de réécriture complète quand un correctif suffit.
- Architecture cible (voir la section 9 de l'audit) : `config`, `data/`, `indicators`, `signals/`, `llm/`, `backtest`, `journal`, avec `app.py` réduit à l'interface. N'ajoute pas de complexité au-delà.
- Les fonctions de calcul doivent être pures (sans `st.*` à l'intérieur) pour rester testables.
- Avant de livrer, lance `ruff check .`, `mypy` et `pytest` (la CI GitHub Actions fait de même).

## Branches

`main` est la branche de référence. Le travail courant se fait sur `dev`, créée depuis `main`.
