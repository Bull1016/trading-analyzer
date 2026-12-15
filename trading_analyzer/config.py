"""Configuration : actifs, unités de temps, historiques et réglages du LLM."""

import os

import pandas as pd

ASSETS: dict[str, dict[str, str]] = {
    "Forex": {
        "EUR/USD": "EURUSD=X",
        "GBP/USD": "GBPUSD=X",
        "USD/JPY": "USDJPY=X",
        "AUD/USD": "AUDUSD=X",
        "USD/CHF": "USDCHF=X",
        "EUR/GBP": "EURGBP=X",
        "USD/CAD": "USDCAD=X",
        "AUD/JPY": "AUDJPY=X",
    },
    "Crypto": {
        "Bitcoin": "BTC-USD",
        "Ethereum": "ETH-USD",
        "Solana": "SOL-USD",
        "Binance Coin": "BNB-USD",
        "Cardano": "ADA-USD",
        "Ripple": "XRP-USD",
        "Polkadot": "DOT-USD",
        "Dogecoin": "DOGE-USD",
    },
    "Actions": {
        "Apple (US)": "AAPL",
        "NVIDIA (US)": "NVDA",
        "Microsoft (US)": "MSFT",
        "Tesla (US)": "TSLA",
        "Amazon (US)": "AMZN",
        "Google (US)": "GOOGL",
        "Meta (US)": "META",
        "LVMH (FR)": "MC.PA",
        "TotalEnergies (FR)": "TTE.PA",
        "Airbus (FR)": "AIR.PA",
    },
    "Indices": {
        "S&P 500": "^GSPC",
        "Nasdaq 100": "^NDX",
        "CAC 40": "^FCHI",
        "DAX 40": "^GDAXI",
        "Dow Jones": "^DJI",
    },
}

# Unités de temps proposées en mode « Timeframe unique », de la plus courte à la plus longue.
TIMEFRAMES: tuple[str, ...] = ("5m", "15m", "1h", "4h", "1d")
# Unités de temps du mode multi-timeframe, de la plus longue à la plus courte.
MULTI_TIMEFRAMES: tuple[str, ...] = ("1d", "4h", "15m")

# Durée nominale d'une bougie, pour savoir si la dernière est clôturée.
BAR_DURATION: dict[str, pd.Timedelta] = {
    "5m": pd.Timedelta(minutes=5),
    "15m": pd.Timedelta(minutes=15),
    "1h": pd.Timedelta(hours=1),
    "4h": pd.Timedelta(hours=4),
    "1d": pd.Timedelta(days=1),
}

# Historique téléchargé pour le calcul des indicateurs. Il est plus long que la fenêtre
# affichée pour que l'EMA 200 ait convergé (audit B-09). 730d et 60d sont les limites Yahoo.
CALC_PERIOD: dict[str, str] = {
    "5m": "60d",
    "15m": "60d",
    "1h": "730d",
    "4h": "730d",
    "1d": "5y",
}

# Fenêtre affichée dans le graphique : seul l'affichage est tronqué, pas le calcul.
DISPLAY_LOOKBACK: dict[str, pd.Timedelta] = {
    "5m": pd.Timedelta(days=60),
    "15m": pd.Timedelta(days=60),
    "1h": pd.Timedelta(days=60),
    "4h": pd.Timedelta(days=365),
    "1d": pd.Timedelta(days=365),
}

# Nombre minimal de bougies clôturées : EMA 200 et marge de convergence (audit B-08).
MIN_BARS = 250

# Durée de vie du cache des téléchargements Yahoo, en secondes.
DATA_CACHE_TTL = 300

# LLM local, configurable par variables d'environnement.
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "mistral")
OLLAMA_HOST: str | None = os.environ.get("OLLAMA_HOST") or None
OLLAMA_TIMEOUT = float(os.environ.get("OLLAMA_TIMEOUT", "180"))

# Niveaux de risque des signaux (audit A13) : stop et objectif en multiples de l'ATR 14.
ATR_STOP_MULTIPLE = 1.5
ATR_TARGET_MULTIPLE = 3.0

# Coût supposé par ordre (spread + commission + glissement), en fraction du prix, appliqué
# à l'entrée et à la sortie de chaque trade du backtest (audit A14). Ordres de grandeur
# pour un particulier ; ajustables dans l'interface.
COST_PER_SIDE: dict[str, float] = {
    "Forex": 0.0002,  # ~1 pip de spread sur EUR/USD, plus glissement
    "Crypto": 0.001,  # frais « taker » courants d'une plateforme
    "Actions": 0.001,  # commission et spread d'un courtier en ligne
    "Indices": 0.0005,  # CFD ou ETF répliquant l'indice
}

# Validation walk-forward du backtest : la période évaluable est découpée en fenêtres
# glissantes « apprentissage → test ». Sur chaque fenêtre d'apprentissage, on retient le
# couple (stop, objectif) ATR au meilleur Sharpe, puis on le juge sur la fenêtre de test
# suivante, jamais vue. Seules les fenêtres de test forment le résultat hors échantillon.
WALK_FORWARD_FOLDS = 5
WALK_FORWARD_TRAIN_RATIO = 3  # apprentissage = 3 × la longueur d'une fenêtre de test
WALK_FORWARD_MIN_TEST_BARS = 20
WALK_FORWARD_STOP_GRID: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5)
WALK_FORWARD_TARGET_GRID: tuple[float, ...] = (1.5, 2.0, 3.0, 4.0)

# Journal SQLite des analyses (audit A15). Variable d'environnement lue à chaque écriture.
JOURNAL_ENV_VAR = "TRADING_ANALYZER_JOURNAL"
DEFAULT_JOURNAL_PATH = "journal/analyses.sqlite3"

# Bornes du RSI pour le déclencheur de la stratégie « tendance + momentum ».
RSI_OVERBOUGHT = 70.0
RSI_OVERSOLD = 30.0
RSI_MIDLINE = 50.0

# Nombre de clôtures récentes transmises au LLM pour situer la dernière bougie.
LLM_RECENT_CLOSES = 10
# Graine fixe : avec temperature=0, la même entrée produit le même texte.
OLLAMA_SEED = 42
