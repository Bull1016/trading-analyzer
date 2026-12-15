"""Interface Streamlit de Trading Analyzer.

Ce fichier ne contient que l'interface : données, indicateurs et LLM sont dans le
paquet `trading_analyzer`. Importer ce module lance l'interface.
"""

import logging
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from trading_analyzer.config import ASSETS, DATA_CACHE_TTL, MULTI_TIMEFRAMES, OLLAMA_MODEL, TIMEFRAMES
from trading_analyzer.data import DataError, MarketData, display_window, fetch_ohlcv
from trading_analyzer.indicators import add_indicators, find_column, missing_indicators
from trading_analyzer.llm import LLMUnavailableError, build_data_summary, generate_ai_analysis

st.set_page_config(page_title="Trading AI Analyzer", layout="wide", initial_sidebar_state="expanded")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s : %(message)s")
logger = logging.getLogger(__name__)

MODE_MULTI = "Multi-Timeframe (1D, 4H, 15m)"
MODE_SINGLE = "Timeframe Unique"


@st.cache_data(ttl=DATA_CACHE_TTL, show_spinner=False)
def fetch_market_data(symbol: str, interval: str) -> MarketData:
    """Téléchargement mis en cache : évite de solliciter Yahoo à chaque clic (audit B-11).

    Les exceptions ne sont pas mises en cache : une erreur est retentée au clic suivant.
    """
    return fetch_ohlcv(symbol, interval)


# ====================
# VISUALISATION
# ====================
def plot_chart(df: pd.DataFrame, title: str) -> go.Figure:
    """Crée un graphique interactif Plotly (prix, EMA, Bollinger, RSI)."""
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.03,
        subplot_titles=(f"Graphique {title}", "RSI"), row_width=[0.2, 0.7],
    )
    fig.add_trace(
        go.Candlestick(x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name="Prix"),
        row=1, col=1,
    )
    emas = (("EMA_20", "blue", "EMA 20"), ("EMA_50", "orange", "EMA 50"), ("EMA_200", "red", "EMA 200"))
    for col, color, label in emas:
        if col in df.columns:
            line = {"color": color, "width": 1}
            fig.add_trace(go.Scatter(x=df.index, y=df[col], line=line, name=label), row=1, col=1)

    bbu, bbl = find_column(df, "BBU_"), find_column(df, "BBL_")
    if bbu and bbl:
        band = {"color": "rgba(173, 216, 230, 0.2)"}
        fig.add_trace(go.Scatter(x=df.index, y=df[bbu], line=band, name="BB Upper", showlegend=False), row=1, col=1)
        fig.add_trace(
            go.Scatter(x=df.index, y=df[bbl], line=band, fill="tonexty", name="BB Lower", showlegend=False),
            row=1, col=1,
        )

    if "RSI_14" in df.columns:
        rsi_line = {"color": "purple", "width": 1}
        fig.add_trace(go.Scatter(x=df.index, y=df["RSI_14"], line=rsi_line, name="RSI"), row=2, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)

    fig.update_layout(height=800, xaxis_rangeslider_visible=False, template="plotly_dark")
    return fig


# ====================
# ANALYSE
# ====================
def analyze_timeframe(symbol: str, tf: str) -> dict[str, Any]:
    """Télécharge, calcule les indicateurs et demande le commentaire du LLM pour une unité de temps."""
    with st.status(f"Analyse {tf} en cours...", expanded=True) as status:
        try:
            market = fetch_market_data(symbol, tf)
        except DataError as e:
            status.update(label=f"{tf} : données indisponibles", state="error")
            return {"data_error": str(e)}

        df = add_indicators(market.bars)
        try:
            analysis, llm_error = generate_ai_analysis(build_data_summary(df), tf), None
            status.update(label=f"Analyse {tf} terminée !", state="complete")
        except LLMUnavailableError as e:
            # Mode dégradé : les indicateurs restent affichés, sans analyse IA.
            analysis, llm_error = None, str(e)
            status.update(label=f"{tf} : indicateurs calculés, analyse IA indisponible", state="error")
        return {"market": market, "df": df, "analysis": analysis, "llm_error": llm_error}


def format_bar_time(ts: pd.Timestamp, tf: str) -> str:
    """Date seule en 1d (index naïf de yfinance), sinon date, heure et fuseau."""
    ts = pd.Timestamp(ts)
    return f"{ts:%Y-%m-%d}" if tf == "1d" else f"{ts:%Y-%m-%d %H:%M %Z}".strip()


def render_timeframe(tf: str, res: dict[str, Any], asset_name: str) -> None:
    if "data_error" in res:
        st.error(f"Données indisponibles pour {tf} : {res['data_error']}", icon="🚫")
        return

    market: MarketData = res["market"]
    df: pd.DataFrame = res["df"]
    open_bar = " — bougie en cours, non utilisée pour les indicateurs" if market.open_bar_dropped else ""
    st.caption(
        f"Dernière bougie clôturée : **{format_bar_time(df.index[-1], tf)}** · "
        f"Dernier prix connu : **{market.last_price:.5f}** ({format_bar_time(market.last_price_time, tf)}{open_bar})"
    )
    if missing := missing_indicators(df):
        st.warning(f"Indicateurs indisponibles : {', '.join(missing)}.", icon="⚠️")

    st.subheader(f"Graphique {tf}")
    st.plotly_chart(plot_chart(display_window(df, tf), asset_name), width="stretch")

    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("🤖 Analyse IA")
        if res["analysis"] is not None:
            st.markdown(res["analysis"])
        else:
            st.warning(
                f"Analyse IA indisponible : le modèle '{OLLAMA_MODEL}' n'a pas répondu.\n\n"
                f"Détail : `{res['llm_error']}`\n\n"
                "Seuls le graphique et les indicateurs sont affichés.",
                icon="⚠️",
            )
    with col2:
        st.subheader("📄 Données techniques")
        st.dataframe(df.tail(10), width="stretch")


# ====================
# INTERFACE
# ====================
st.title("📊 Trading AI Analyzer PRO")

st.warning(
    "**Outil éducatif — pas un conseil en investissement.** "
    "Le signal ACHAT / VENTE / ATTENTE est rédigé par un modèle de langage à partir des indicateurs "
    "de la dernière bougie clôturée : il n'est ni déterministe, ni vérifié, ni backtesté. "
    "Ne prenez aucune décision de trading sur cette seule base.",
    icon="⚠️",
)

with st.sidebar:
    st.header("⚙️ Configuration")
    category = st.selectbox("📁 Catégorie", list(ASSETS.keys()))
    asset_name = st.selectbox("📈 Actif", list(ASSETS[category].keys()))
    symbol = ASSETS[category][asset_name]

    st.divider()

    mode = st.radio("🔍 Mode d'analyse", [MODE_MULTI, MODE_SINGLE])
    selected_tf: str = TIMEFRAMES[0]
    if mode == MODE_SINGLE:
        selected_tf = st.selectbox("⏱️ Timeframe", TIMEFRAMES) or TIMEFRAMES[0]

    st.divider()
    st.markdown("""
    ### ℹ️ À propos
    Cet outil utilise **yfinance** pour les données et **Ollama (Mistral)** pour commenter les indicateurs.
    """)

if st.button("🚀 Lancer l'analyse", type="primary", width="stretch"):
    tfs = list(MULTI_TIMEFRAMES) if mode == MODE_MULTI else [selected_tf]
    # Les résultats sont conservés dans session_state : ils survivent aux interactions suivantes.
    st.session_state["analysis"] = {
        "asset_name": asset_name,
        "symbol": symbol,
        "run_at": pd.Timestamp.now(tz="UTC"),
        "results": {tf: analyze_timeframe(symbol, tf) for tf in tfs},
    }

if stored := st.session_state.get("analysis"):
    if stored["symbol"] != symbol:
        st.info(
            f"Résultats affichés pour **{stored['asset_name']}**. "
            f"Relancez l'analyse pour **{asset_name}**.",
            icon="ℹ️",
        )
    st.caption(f"Analyse de {stored['asset_name']} lancée le {stored['run_at']:%Y-%m-%d %H:%M} UTC.")
    results: dict[str, dict[str, Any]] = stored["results"]
    tabs = st.tabs([f"Analyse {tf}" for tf in results])
    for tab, (tf, res) in zip(tabs, results.items(), strict=True):
        with tab:
            render_timeframe(tf, res, stored["asset_name"])

st.markdown("---")
st.caption(
    "Données Yahoo Finance via yfinance (non officielles, éventuellement différées). "
    "Analyse générée localement par Mistral (Ollama). Pas un conseil en investissement."
)
