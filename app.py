import logging

import httpx
import streamlit as st
import yfinance as yf
import pandas as pd
import pandas_ta as ta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import ollama
from datetime import datetime, timedelta
import numpy as np

# Configuration Streamlit
st.set_page_config(page_title="Trading AI Analyzer", layout="wide", initial_sidebar_state="expanded")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s : %(message)s")
logger = logging.getLogger(__name__)

OLLAMA_MODEL = "mistral"


class LLMUnavailableError(Exception):
    """Le LLM n'a pas pu produire d'analyse (serveur arrêté, modèle absent, mémoire insuffisante…)."""

# ====================
# CONFIGURATION & ASSETS
# ====================
ASSETS = {
    "Forex": {
        "EUR/USD": "EURUSD=X",
        "GBP/USD": "GBPUSD=X",
        "USD/JPY": "USDJPY=X",
        "AUD/USD": "AUDUSD=X",
        "USD/CHF": "USDCHF=X",
        "EUR/GBP": "EURGBP=X",
        "USD/CAD": "USDCAD=X",
        "AUD/JPY": "AUDJPY=X"
    },
    "Crypto": {
        "Bitcoin": "BTC-USD",
        "Ethereum": "ETH-USD",
        "Solana": "SOL-USD",
        "Binance Coin": "BNB-USD",
        "Cardano": "ADA-USD",
        "Ripple": "XRP-USD",
        "Polkadot": "DOT-USD",
        "Dogecoin": "DOGE-USD"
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
        "Airbus (FR)": "AIR.PA"
    },
    "Indices": {
        "S&P 500": "^GSPC",
        "Nasdaq 100": "^NDX",
        "CAC 40": "^FCHI",
        "DAX 40": "^GDAXI",
        "Dow Jones": "^DJI"
    }
}

TIMEFRAMES = {
    "15m": "15m",
    "1h": "1h",
    "4h": "4h",
    "1d": "1d"
}

# ====================
# RÉCUPÉRATION DONNÉES
# ====================
def fetch_data(symbol, interval, period=None):
    """Récupère les données historiques via yfinance"""
    if period is None:
        period = "1y" if interval in ["1d", "4h"] else "60d"
    try:
        data = yf.download(symbol, period=period, interval=interval, progress=False)
        if data.empty:
            return None
        # Fix multi-index columns if they exist
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)
        return data
    except Exception as e:
        logger.exception("Échec du téléchargement yfinance (%s, %s)", symbol, interval)
        st.error(f"Erreur lors de la récupération des données : {e}")
        return None

def add_indicators(df):
    """Calcule les indicateurs techniques"""
    # EMA
    df.ta.ema(length=20, append=True)
    df.ta.ema(length=50, append=True)
    df.ta.ema(length=200, append=True)
    
    # RSI
    df.ta.rsi(length=14, append=True)
    
    # MACD
    df.ta.macd(append=True)
    
    # Bollinger Bands
    df.ta.bbands(length=20, std=2, append=True)
    
    return df

# ====================
# VISUALISATION
# ====================
def plot_chart(df, symbol):
    """Crée un graphique interactif Plotly"""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                       vertical_spacing=0.03, subplot_titles=(f'Graphique {symbol}', 'RSI'),
                       row_width=[0.2, 0.7])

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        name='Prix'
    ), row=1, col=1)

    # EMA
    if 'EMA_20' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['EMA_20'], line=dict(color='blue', width=1), name='EMA 20'), row=1, col=1)
    if 'EMA_50' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['EMA_50'], line=dict(color='orange', width=1), name='EMA 50'), row=1, col=1)
    if 'EMA_200' in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df['EMA_200'], line=dict(color='red', width=1), name='EMA 200'), row=1, col=1)

    # Bollinger Bands
    bbu_col = [col for col in df.columns if col.startswith('BBU_')]
    bbl_col = [col for col in df.columns if col.startswith('BBL_')]

    if bbu_col and bbl_col:
        fig.add_trace(go.Scatter(x=df.index, y=df[bbu_col[0]], line=dict(color='rgba(173, 216, 230, 0.2)'), name='BB Upper', showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df[bbl_col[0]], line=dict(color='rgba(173, 216, 230, 0.2)'), fill='tonexty', name='BB Lower', showlegend=False), row=1, col=1)

    # RSI
    fig.add_trace(go.Scatter(x=df.index, y=df['RSI_14'], line=dict(color='purple', width=1), name='RSI'), row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)

    fig.update_layout(height=800, xaxis_rangeslider_visible=False, template="plotly_dark")
    return fig

# ====================
# ANALYSE IA
# ====================
def generate_ai_analysis(data_summary, timeframe_label):
    """Génère l'analyse via Mistral/Ollama.

    Lève LLMUnavailableError si Ollama ne répond pas : l'appelant doit alors
    afficher un avertissement, jamais présenter l'erreur comme une analyse.
    """
    prompt = f"""Tu es un analyste technique expert. Analyse les données suivantes pour le timeframe {timeframe_label}.

Données techniques récentes :
{data_summary}

Instructions :
1. Analyse la tendance (EMA 20/50/200).
2. Analyse le momentum (RSI, MACD).
3. Identifie les niveaux de support/résistance via Bollinger Bands.
4. Donne un signal clair : ACHAT, VENTE ou ATTENTE.
5. Justifie brièvement.

Sois précis, professionnel et concis. Ne mentionne pas que tu es une IA."""

    try:
        response = ollama.generate(model=OLLAMA_MODEL, prompt=prompt)
    except (ollama.ResponseError, ollama.RequestError, ConnectionError, httpx.HTTPError) as e:
        # ResponseError : modèle absent, mémoire insuffisante… ; ConnectionError : serveur injoignable.
        logger.warning("LLM indisponible (%s, %s) : %s", OLLAMA_MODEL, timeframe_label, e)
        raise LLMUnavailableError(str(e)) from e
    text = response['response'].strip()
    if not text:
        raise LLMUnavailableError(f"réponse vide du modèle '{OLLAMA_MODEL}'")
    return text

def get_data_summary(df):
    """Prépare un résumé textuel des dernières données pour l'IA"""
    last_row = df.iloc[-1]
    prev_row = df.iloc[-2]
    
    summary = f"- Prix actuel: {last_row['Close']:.5f}\n"
    summary += f"- Changement: {((last_row['Close'] - prev_row['Close']) / prev_row['Close'] * 100):.2f}%\n"
    
    if 'EMA_20' in last_row: summary += f"- EMA 20: {last_row['EMA_20']:.5f}\n"
    if 'EMA_50' in last_row: summary += f"- EMA 50: {last_row['EMA_50']:.5f}\n"
    if 'EMA_200' in last_row: summary += f"- EMA 200: {last_row['EMA_200']:.5f}\n"
    if 'RSI_14' in last_row: summary += f"- RSI: {last_row['RSI_14']:.2f}\n"
    if 'MACD_12_26_9' in last_row: summary += f"- MACD: {last_row['MACD_12_26_9']:.5f}\n"
    if 'MACDs_12_26_9' in last_row: summary += f"- MACD Signal: {last_row['MACDs_12_26_9']:.5f}\n"
    bbu_col = [col for col in df.columns if col.startswith('BBU_')]
    bbl_col = [col for col in df.columns if col.startswith('BBL_')]
    if bbu_col: summary += f"- Bollinger Upper: {last_row[bbu_col[0]]:.5f}\n"
    if bbl_col: summary += f"- Bollinger Lower: {last_row[bbl_col[0]]:.5f}\n"
    return summary

# ====================
# INTERFACE
# ====================
st.title("📊 Trading AI Analyzer PRO")

st.warning(
    "**Outil éducatif — pas un conseil en investissement.** "
    "Le signal ACHAT / VENTE / ATTENTE est rédigé par un modèle de langage à partir des indicateurs : "
    "il n'est ni déterministe, ni vérifié, ni backtesté, et la dernière bougie peut être en cours de formation. "
    "Ne prenez aucune décision de trading sur cette seule base.",
    icon="⚠️",
)

with st.sidebar:
    st.header("⚙️ Configuration")
    category = st.selectbox("📁 Catégorie", list(ASSETS.keys()))
    asset_name = st.selectbox("📈 Actif", list(ASSETS[category].keys()))
    symbol = ASSETS[category][asset_name]
    
    st.divider()
    
    mode = st.radio("🔍 Mode d'analyse", ["Multi-Timeframe (1D, 4H, 15m)", "Timeframe Unique"])
    
    selected_tf = None
    if mode == "Timeframe Unique":
        selected_tf = st.selectbox("⏱️ Timeframe", ["5m", "15m", "1h", "4h", "1d"])

    st.divider()
    st.markdown("""
    ### ℹ️ À propos
    Cet outil utilise **yfinance** pour les données réelles et **Ollama (Mistral)** pour l'analyse technique automatisée.
    """)

if st.button("🚀 Lancer l'analyse", type="primary", use_container_width=True):
    if mode == "Multi-Timeframe (1D, 4H, 15m)":
        tfs = ["1d", "4h", "15m"]
    else:
        tfs = [selected_tf]
    
    results = {}
    
    for tf in tfs:
        with st.status(f"Analyse {tf} en cours...", expanded=True) as status:
            df = fetch_data(symbol, tf)
            if df is not None:
                df = add_indicators(df)
                summary = get_data_summary(df)
                try:
                    analysis, llm_error = generate_ai_analysis(summary, tf), None
                    status.update(label=f"Analyse {tf} terminée !", state="complete")
                except LLMUnavailableError as e:
                    # Mode dégradé : les indicateurs restent affichés, sans analyse IA.
                    analysis, llm_error = None, str(e)
                    status.update(label=f"{tf} : indicateurs calculés, analyse IA indisponible", state="error")
                results[tf] = {"df": df, "analysis": analysis, "llm_error": llm_error}
            else:
                status.update(label=f"Erreur pour {tf}", state="error")
    
    if results:
        tabs = st.tabs([f"Analyse {tf}" for tf in results.keys()])
        for i, (tf, res) in enumerate(results.items()):
            with tabs[i]:
                st.subheader(f"Graphique {tf}")
                st.plotly_chart(plot_chart(res['df'], asset_name), use_container_width=True)

                col1, col2 = st.columns([1, 1])
                with col1:
                    st.subheader("🤖 Analyse IA")
                    if res['analysis'] is not None:
                        st.markdown(res['analysis'])
                    else:
                        st.warning(
                            f"Analyse IA indisponible : le modèle '{OLLAMA_MODEL}' n'a pas répondu.\n\n"
                            f"Détail : `{res['llm_error']}`\n\n"
                            "Seuls le graphique et les indicateurs sont affichés.",
                            icon="⚠️",
                        )
                with col2:
                    st.subheader("📄 Données techniques")
                    st.dataframe(res['df'].tail(10))
    else:
        st.error("Aucune donnée récupérée. Vérifiez votre connexion ou le symbole.")

st.markdown("---")
st.caption(
    "Données Yahoo Finance via yfinance (non officielles, éventuellement différées). "
    "Analyse générée localement par Mistral (Ollama). Pas un conseil en investissement."
)
