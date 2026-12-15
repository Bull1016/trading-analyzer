"""Interface Streamlit de Trading Analyzer.

Ce fichier ne contient que l'interface : données, indicateurs et LLM sont dans le
paquet `trading_analyzer`. Importer ce module lance l'interface.
"""

import logging
import sqlite3
import uuid
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from trading_analyzer import journal
from trading_analyzer.backtest import (
    MIN_TRADES_FOR_STATS,
    BacktestResult,
    WalkForwardResult,
    folds_frame,
    has_out_of_sample_edge,
    run_backtest,
    trades_frame,
    walk_forward,
)
from trading_analyzer.config import (
    ASSETS,
    ATR_STOP_MULTIPLE,
    ATR_TARGET_MULTIPLE,
    COST_PER_SIDE,
    DATA_CACHE_TTL,
    MULTI_TIMEFRAMES,
    OLLAMA_MODEL,
    TIMEFRAMES,
)
from trading_analyzer.data import DataError, MarketData, display_window, fetch_ohlcv, market_gaps
from trading_analyzer.indicators import add_indicators, find_column, missing_indicators
from trading_analyzer.llm import Explanation, LLMUnavailableError, build_facts, explain_signal
from trading_analyzer.signals import Signal, evaluate_signal, synthesize

st.set_page_config(page_title="Trading AI Analyzer", layout="wide", initial_sidebar_state="expanded")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s : %(message)s")
logger = logging.getLogger(__name__)

MODE_MULTI = "Multi-Timeframe (1D, 4H, 15m)"
MODE_SINGLE = "Timeframe Unique"

SIGNAL_ICONS = {"ACHAT": "🟢", "VENTE": "🔴", "ATTENTE": "⚪"}


@st.cache_data(ttl=DATA_CACHE_TTL, show_spinner=False)
def fetch_market_data(symbol: str, interval: str) -> MarketData:
    """Téléchargement mis en cache : évite de solliciter Yahoo à chaque clic (audit B-11).

    Les exceptions ne sont pas mises en cache : une erreur est retentée au clic suivant.
    """
    return fetch_ohlcv(symbol, interval)


# ====================
# VISUALISATION
# ====================
def plot_chart(df: pd.DataFrame, title: str, interval: str) -> go.Figure:
    """Crée un graphique interactif Plotly : prix, EMA, Bollinger, volume, RSI et MACD.

    Les heures sont affichées dans le fuseau de la place de cotation, et les périodes
    sans cotation (nuits, week-ends, jours fériés) sont masquées (audit A16, B-17).
    """
    x = df.index.tz_localize(None) if isinstance(df.index, pd.DatetimeIndex) and df.index.tz else df.index
    # Forex et certains indices : Yahoo renvoie un volume nul, le panneau serait vide.
    has_volume = "Volume" in df.columns and bool((df["Volume"].fillna(0) > 0).any())
    panels = ["price", *(["volume"] if has_volume else []), "rsi", "macd"]
    heights = {"price": 0.55, "volume": 0.12, "rsi": 0.15, "macd": 0.18}
    titles = {"price": f"Graphique {title}", "volume": "Volume", "rsi": "RSI 14", "macd": "MACD 12/26/9"}
    row = {name: i + 1 for i, name in enumerate(panels)}

    fig = make_subplots(
        rows=len(panels), cols=1, shared_xaxes=True, vertical_spacing=0.03,
        subplot_titles=[titles[p] for p in panels], row_heights=[heights[p] for p in panels],
    )
    fig.add_trace(
        go.Candlestick(x=x, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name="Prix"),
        row=1, col=1,
    )
    emas = (("EMA_20", "blue", "EMA 20"), ("EMA_50", "orange", "EMA 50"), ("EMA_200", "red", "EMA 200"))
    for col, color, label in emas:
        if col in df.columns:
            line = {"color": color, "width": 1}
            fig.add_trace(go.Scatter(x=x, y=df[col], line=line, name=label), row=1, col=1)

    bbu, bbl = find_column(df, "BBU_"), find_column(df, "BBL_")
    if bbu and bbl:
        band = {"color": "rgba(173, 216, 230, 0.2)"}
        fig.add_trace(go.Scatter(x=x, y=df[bbu], line=band, name="BB Upper", showlegend=False), row=1, col=1)
        fig.add_trace(
            go.Scatter(x=x, y=df[bbl], line=band, fill="tonexty", name="BB Lower", showlegend=False),
            row=1, col=1,
        )

    if has_volume:
        up = df["Close"] >= df["Open"]
        colors = up.map({True: "rgba(38, 166, 154, 0.6)", False: "rgba(239, 83, 80, 0.6)"}).tolist()
        fig.add_trace(go.Bar(x=x, y=df["Volume"], marker_color=colors, name="Volume", showlegend=False),
                      row=row["volume"], col=1)

    if "RSI_14" in df.columns:
        rsi_line = {"color": "purple", "width": 1}
        fig.add_trace(go.Scatter(x=x, y=df["RSI_14"], line=rsi_line, name="RSI"), row=row["rsi"], col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=row["rsi"], col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=row["rsi"], col=1)

    macd, macd_signal, macd_hist = find_column(df, "MACD_"), find_column(df, "MACDs_"), find_column(df, "MACDh_")
    if macd_hist:
        hist_colors = (df[macd_hist] >= 0).map({True: "rgba(38, 166, 154, 0.6)", False: "rgba(239, 83, 80, 0.6)"})
        fig.add_trace(go.Bar(x=x, y=df[macd_hist], marker_color=hist_colors.tolist(), name="Histogramme MACD",
                             showlegend=False), row=row["macd"], col=1)
    if macd:
        fig.add_trace(go.Scatter(x=x, y=df[macd], line={"color": "deepskyblue", "width": 1}, name="MACD"),
                      row=row["macd"], col=1)
    if macd_signal:
        fig.add_trace(go.Scatter(x=x, y=df[macd_signal], line={"color": "orange", "width": 1}, name="Signal MACD"),
                      row=row["macd"], col=1)

    if isinstance(x, pd.DatetimeIndex):
        breaks = [{"bounds": [start, end]} for start, end in market_gaps(x, interval)]
        fig.update_xaxes(rangebreaks=breaks)
    fig.update_layout(height=950 if has_volume else 850, xaxis_rangeslider_visible=False, template="plotly_dark")
    return fig


# ====================
# ANALYSE
# ====================
def record_in_journal(
    run_id: str, asset_name: str, symbol: str, tf: str, signal: Signal, facts: dict[str, Any],
    explanation: Explanation | None, llm_error: str | None,
) -> str | None:
    """Ajoute l'analyse au journal SQLite ; renvoie le message d'erreur si l'écriture échoue."""
    entry = journal.JournalEntry(
        run_id=run_id, asset_name=asset_name, symbol=symbol, interval=tf, signal=signal, facts=facts,
        llm_model=OLLAMA_MODEL,
        llm_source=explanation.source if explanation else "indisponible",
        explanation=explanation.text if explanation else None,
        llm_raw_response=explanation.raw if explanation else None,
        llm_rejection=explanation.rejection if explanation else None,
        llm_error=llm_error,
    )
    try:
        journal.record(entry)
    except (sqlite3.Error, OSError) as e:
        # Le journal ne doit jamais empêcher l'affichage de l'analyse.
        logger.warning("Écriture du journal impossible : %s", e)
        return str(e)
    return None


def analyze_timeframe(
    symbol: str, asset_name: str, tf: str, *, run_id: str, cost: float, with_walk_forward: bool = False
) -> dict[str, Any]:
    """Télécharge, calcule indicateurs, signal et backtest, demande au LLM d'expliquer, puis journalise."""
    with st.status(f"Analyse {tf} en cours...", expanded=True) as status:
        try:
            market = fetch_market_data(symbol, tf)
        except DataError as e:
            status.update(label=f"{tf} : données indisponibles", state="error")
            return {"data_error": str(e)}

        df = add_indicators(market.bars)
        # Le signal est calculé en Python, de façon déterministe ; le LLM ne fait que l'expliquer.
        signal = evaluate_signal(df)
        facts = build_facts(df, signal, asset_name=asset_name, symbol=symbol, interval=tf)
        explanation: Explanation | None
        try:
            explanation, llm_error = explain_signal(facts, signal), None
            status.update(label=f"Analyse {tf} terminée !", state="complete")
        except LLMUnavailableError as e:
            # Mode dégradé : signal et indicateurs restent affichés, sans explication IA.
            explanation, llm_error = None, str(e)
            status.update(label=f"{tf} : signal calculé, explication IA indisponible", state="error")
        backtest: BacktestResult | None
        try:
            backtest, backtest_error = run_backtest(df, cost_per_side=cost), None
        except ValueError as e:
            backtest, backtest_error = None, str(e)
        walk: WalkForwardResult | None = None
        walk_error: str | None = None
        if with_walk_forward:
            try:
                walk = walk_forward(df, cost_per_side=cost)
            except ValueError as e:
                walk_error = str(e)
        journal_error = record_in_journal(run_id, asset_name, symbol, tf, signal, facts, explanation, llm_error)
        return {
            "market": market, "df": df, "signal": signal, "explanation": explanation, "llm_error": llm_error,
            "backtest": backtest, "backtest_error": backtest_error, "journal_error": journal_error,
            "walk_forward": walk, "walk_forward_error": walk_error,
        }


def format_bar_time(ts: pd.Timestamp, tf: str) -> str:
    """Date seule en 1d (index naïf de yfinance), sinon date, heure et fuseau."""
    ts = pd.Timestamp(ts)
    return f"{ts:%Y-%m-%d}" if tf == "1d" else f"{ts:%Y-%m-%d %H:%M %Z}".strip()


def render_signal(signal: Signal) -> None:
    """Signal calculé, niveaux de risque et règles évaluées."""
    st.subheader(f"{SIGNAL_ICONS[signal.direction]} Signal calculé : {signal.direction}")
    st.caption(f"Stratégie : {signal.strategy} · règles fixes, sur la dernière bougie clôturée.")
    if signal.risk is not None:
        risk = signal.risk
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Référence (clôture)", f"{risk.entry:.5f}")
        c2.metric("Stop", f"{risk.stop:.5f}")
        c3.metric("Objectif", f"{risk.target:.5f}")
        c4.metric("Gain / risque", f"{risk.risk_reward:.2f}")
        multiples = f"{ATR_STOP_MULTIPLE:g} et {ATR_TARGET_MULTIPLE:g}".replace(".", ",")
        st.caption(f"Stop et objectif à {multiples} ATR 14 (ATR = {risk.atr:.5f}), hors spread et commissions.")
    if signal.missing:
        st.warning(f"Signal non évaluable, indicateurs indisponibles : {', '.join(signal.missing)}.", icon="⚠️")
    if signal.conditions:
        with st.expander("Règles évaluées"):
            for c in signal.conditions:
                st.markdown(f"{'✅' if c.met else '❌'} {c.label}")


def render_explanation(res: dict[str, Any]) -> None:
    st.subheader("🤖 Explication IA")
    explanation: Explanation | None = res["explanation"]
    if explanation is None:
        st.warning(
            f"Explication IA indisponible : le modèle '{OLLAMA_MODEL}' n'a pas répondu.\n\n"
            f"Détail : `{res['llm_error']}`\n\n"
            "Le signal ci-dessus est calculé sans le LLM et reste valable.",
            icon="⚠️",
        )
        return
    if explanation.source == "gabarit":
        st.warning(
            f"Réponse du modèle rejetée ({explanation.rejection}). Explication générée par gabarit.", icon="⚠️"
        )
    st.markdown(explanation.text)


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:+.1f} %"


def render_backtest(res: dict[str, Any], tf: str) -> None:
    """Rapport de backtest de la stratégie sur l'historique téléchargé (audit A14)."""
    st.subheader("🧪 Backtest de la stratégie")
    result: BacktestResult | None = res["backtest"]
    if result is None:
        st.warning(f"Backtest impossible : {res['backtest_error']}", icon="⚠️")
        return
    m = result.metrics
    st.caption(
        f"{result.strategy} · {format_bar_time(result.start, tf)} → {format_bar_time(result.end, tf)} · "
        f"coût de {result.cost_per_side * 100:.3g} % par ordre (entrée et sortie). Signal sur la clôture, "
        "entrée à l'ouverture suivante, sortie au stop ou à l'objectif ATR (stop retenu si les deux sont "
        "touchés dans la même bougie) ou au signal opposé. Performances passées : aucune garantie."
    )
    if m.trades < MIN_TRADES_FOR_STATS:
        st.warning(
            f"Seulement {m.trades} trade(s) : échantillon trop petit pour conclure "
            f"(au moins {MIN_TRADES_FOR_STATS} conseillés).",
            icon="⚠️",
        )
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Trades", m.trades)
    c2.metric("Réussite", "—" if m.win_rate is None else f"{m.win_rate * 100:.0f} %")
    c3.metric("Profit factor", "—" if m.profit_factor is None else f"{m.profit_factor:.2f}")
    c4.metric("Espérance / trade", _pct(m.expectancy))
    c5.metric("Sharpe (annualisé)", "—" if m.sharpe is None else f"{m.sharpe:.2f}")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rendement", _pct(m.total_return))
    c2.metric("Drawdown max", _pct(m.max_drawdown))
    c3.metric("Exposition", f"{m.exposure * 100:.0f} %")
    c4.metric("Achat-conservation", _pct(m.buy_hold_return))
    c5.metric("Drawdown achat-cons.", _pct(m.buy_hold_max_drawdown))
    st.line_chart(pd.concat([result.equity, result.buy_hold], axis=1), height=250)
    if result.trades:
        with st.expander(f"Détail des {m.trades} trades"):
            st.dataframe(trades_frame(result), width="stretch", hide_index=True)


def render_walk_forward(res: dict[str, Any]) -> None:
    """Validation walk-forward : seules les fenêtres de test, jamais vues, sont jugées."""
    if res.get("walk_forward_error"):
        st.warning(f"Validation walk-forward impossible : {res['walk_forward_error']}", icon="⚠️")
        return
    wf: WalkForwardResult | None = res.get("walk_forward")
    if wf is None:
        return
    st.subheader("🔁 Validation walk-forward (hors échantillon)")
    m = wf.metrics
    st.caption(
        f"{len(wf.folds)} fenêtres glissantes. Sur chaque fenêtre d'apprentissage, le couple stop/objectif ATR "
        "au meilleur Sharpe est retenu, puis appliqué tel quel à la fenêtre de test suivante. Seules les "
        f"fenêtres de test sont comptées ci-dessous, coût de {wf.cost_per_side * 100:.3g} % par ordre."
    )
    if has_out_of_sample_edge(wf):
        st.success(
            f"Avantage hors échantillon : espérance positive, profit factor > 1, "
            f"{wf.positive_folds}/{len(wf.folds)} fenêtres gagnantes. Ce n'est pas une garantie.",
            icon="✅",
        )
    else:
        st.warning(
            f"Pas d'avantage hors échantillon démontré ({m.trades} trades, "
            f"{wf.positive_folds}/{len(wf.folds)} fenêtres gagnantes).",
            icon="⚠️",
        )
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Trades (test)", m.trades)
    c2.metric("Profit factor", "—" if m.profit_factor is None else f"{m.profit_factor:.2f}")
    c3.metric("Espérance / trade", _pct(m.expectancy))
    c4.metric("Rendement", _pct(m.total_return))
    c5.metric("Achat-conservation", _pct(m.buy_hold_return))
    st.line_chart(pd.concat([wf.equity, wf.buy_hold], axis=1), height=250)
    with st.expander("Détail des fenêtres"):
        st.dataframe(folds_frame(wf), width="stretch", hide_index=True)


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

    render_signal(res["signal"])

    st.subheader(f"Graphique {tf}")
    st.plotly_chart(plot_chart(display_window(df, tf), asset_name, tf), width="stretch")

    col1, col2 = st.columns([1, 1])
    with col1:
        render_explanation(res)
    with col2:
        st.subheader("📄 Données techniques")
        st.dataframe(df.tail(10), width="stretch")

    render_backtest(res, tf)
    render_walk_forward(res)
    if res["journal_error"]:
        st.warning(f"Analyse non enregistrée dans le journal : {res['journal_error']}", icon="⚠️")


def render_synthesis(results: dict[str, dict[str, Any]]) -> None:
    """Synthèse multi-timeframe déterministe : biais de fond, confirmation, conflit."""
    signals = {tf: res["signal"] for tf, res in results.items() if "signal" in res}
    synthesis = synthesize(signals, list(results))
    st.subheader(f"{SIGNAL_ICONS[synthesis.direction]} Synthèse multi-timeframe : {synthesis.direction}")
    summary = " · ".join(f"{tf} : {s.direction}" for tf, s in signals.items())
    message = f"**{synthesis.status.capitalize()}** — {synthesis.explanation}" + (f"\n\n{summary}" if summary else "")
    if synthesis.status == "conflit":
        st.warning(message, icon="⚠️")
    else:
        st.info(message, icon="🧭")


# ====================
# INTERFACE
# ====================
st.title("📊 Trading AI Analyzer PRO")

st.warning(
    "**Outil éducatif — pas un conseil en investissement.** "
    "Le signal ACHAT / VENTE / ATTENTE est calculé par des règles fixes sur la dernière bougie clôturée ; "
    "le modèle de langage ne fait que l'expliquer. Le backtest affiché porte sur un historique court "
    "(limites Yahoo) et des coûts supposés : un résultat passé, même favorable, ne garantit rien. "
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

    cost_pct = st.number_input(
        "💸 Coût par ordre du backtest (%)",
        min_value=0.0, max_value=5.0, step=0.01, format="%.3f",
        value=COST_PER_SIDE[category] * 100,
        key=f"cost_{category}",  # valeur par défaut propre à chaque catégorie
        help="Spread, commission et glissement supposés, prélevés à l'entrée et à la sortie de chaque trade.",
    )
    with_walk_forward = st.toggle(
        "🔁 Validation walk-forward",
        help="Juge la stratégie sur des périodes non vues : quelques secondes de calcul en plus par unité de temps.",
    )

    st.divider()
    st.markdown("""
    ### ℹ️ À propos
    Cet outil utilise **yfinance** pour les données, des **règles fixes** pour le signal
    et **Ollama (Mistral)** pour l'expliquer.
    """)

if st.button("🚀 Lancer l'analyse", type="primary", width="stretch"):
    tfs = list(MULTI_TIMEFRAMES) if mode == MODE_MULTI else [selected_tf]
    # Les résultats sont conservés dans session_state : ils survivent aux interactions suivantes.
    run_id = uuid.uuid4().hex
    st.session_state["analysis"] = {
        "asset_name": asset_name,
        "symbol": symbol,
        "run_at": pd.Timestamp.now(tz="UTC"),
        "results": {
            tf: analyze_timeframe(
                symbol, asset_name, tf, run_id=run_id, cost=cost_pct / 100, with_walk_forward=with_walk_forward
            )
            for tf in tfs
        },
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
    if len(results) > 1:
        render_synthesis(results)
    tabs = st.tabs([f"Analyse {tf}" for tf in results])
    for tab, (tf, res) in zip(tabs, results.items(), strict=True):
        with tab:
            render_timeframe(tf, res, stored["asset_name"])

with st.expander("🗂️ Journal des analyses"):
    st.caption(f"Ajout seul, dans `{journal.journal_path()}`. Les 50 dernières analyses :")
    try:
        st.dataframe(journal.read_recent(50), width="stretch", hide_index=True)
    except (sqlite3.Error, OSError) as e:
        st.warning(f"Journal illisible : {e}", icon="⚠️")

st.markdown("---")
st.caption(
    "Données Yahoo Finance via yfinance (non officielles, éventuellement différées). "
    "Signal calculé par règles fixes, expliqué localement par Mistral (Ollama). Pas un conseil en investissement."
)
