import base64
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    from sklearn.ensemble import GradientBoostingRegressor

    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Afficionado Coffee Roasters | Executive Analytics",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# DARK-ROAST PINTEREST COFFEE PALETTE
# -----------------------------------------------------------------------------
PALETTE = {
    "bg_dark": "#160E09",
    "sidebar_bg": "#1D130D",
    "card_bg": "rgba(35, 23, 16, 0.88)",
    "card_solid": "#231710",
    "espresso": "#2C1B12",
    "mocha": "#8B5E3C",
    "caramel": "#C99A6B",
    "gold_latte": "#E2B887",
    "cream": "#FAF3E8",
    "soft_cream": "#DFCBB5",
    "muted_cream": "#B89F86",
    "border": "rgba(212, 163, 115, 0.26)",
}

STORE_COLORS = {
    "Hell's Kitchen": "#E2B887",
    "Astoria": "#C99A6B",
    "Lower Manhattan": "#8B5E3C",
}

MODEL_COLORS = {
    "Naive": "#B89F86",
    "Moving Average (3h)": "#C99A6B",
    "Exponential Smoothing": "#E2B887",
    "Gradient Boosting": "#F5E6D3",
}

DEFAULT_CSV_NAME = "Afficionado Coffee Roasters.xlsx - Transactions.csv"
APP_DIR = Path(__file__).parent


# -----------------------------------------------------------------------------
# ASSET & DATA DISCOVERY HELPERS
# -----------------------------------------------------------------------------
def encode_image_base64(path: Path) -> str | None:
    if path.exists() and path.is_file():
        return base64.b64encode(path.read_bytes()).decode("utf-8")
    return None


def find_local_image(filenames: list[str]) -> Path | None:
    search_dirs = [
        APP_DIR,
        Path.cwd(),
        Path.home() / "Downloads",
        Path.home() / "Downloads" / "app.py",
        Path.home() / "Documents",
        Path.home() / "Desktop",
    ]
    for folder in search_dirs:
        if not folder.exists():
            continue
        for name in filenames:
            candidate = folder / name
            if candidate.exists() and candidate.is_file():
                return candidate
    return None


def find_dataset_automatically() -> Path | None:
    """Auto-locate the Afficionado CSV across common local project & user folders."""
    search_dirs = [
        APP_DIR,
        Path.cwd(),
        Path.home() / "Downloads",
        Path.home() / "Downloads" / "app.py",
        Path.home() / "Documents",
        Path.home() / "Desktop",
    ]

    for folder in search_dirs:
        if not folder.exists():
            continue
        exact = folder / DEFAULT_CSV_NAME
        if exact.exists() and exact.is_file():
            return exact

    for folder in search_dirs:
        if not folder.exists():
            continue
        for pattern in ["*Afficionado*Transactions*.csv", "*Afficionado*.csv"]:
            matches = list(folder.glob(pattern))
            if matches:
                return matches[0]
        for sub_match in folder.glob("*/*Afficionado*.csv"):
            return sub_match

    return None


def get_page_background_css(bg_path: Path | None) -> str:
    if bg_path is not None:
        encoded = encode_image_base64(bg_path)
        if encoded:
            ext = bg_path.suffix.lstrip(".").lower() or "png"
            return (
                f"background-image: linear-gradient(rgba(18, 11, 7, 0.84), rgba(18, 11, 7, 0.90)), "
                f"url('data:image/{ext};base64,{encoded}');"
                "background-size: cover; background-position: center; background-attachment: fixed;"
            )
    return (
        "background: radial-gradient(circle at top right, #3A2316 0%, #1C110B 48%, #120B07 100%);"
    )


def get_banner_background_css(
    image_url: str | None, banner_path: Path | None
) -> str:
    if image_url and image_url.strip():
        return f"background-image: url('{image_url.strip()}');"
    if banner_path is not None:
        encoded = encode_image_base64(banner_path)
        if encoded:
            ext = banner_path.suffix.lstrip(".").lower() or "png"
            return f"background-image: url('data:image/{ext};base64,{encoded}');"
    return (
        "background: linear-gradient(125deg, #24150D 0%, #4B2E20 50%, #8B5E3C 100%);"
    )


@st.cache_data(show_spinner=False)
def load_and_prepare_data(file_source) -> pd.DataFrame:
    df = pd.read_csv(file_source)

    required_cols = {
        "transaction_id",
        "transaction_time",
        "transaction_qty",
        "store_location",
        "unit_price",
        "product_category",
        "product_type",
        "product_detail",
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"Dataset is missing expected columns: {', '.join(sorted(missing))}"
        )

    df = df.copy()
    df["revenue"] = df["transaction_qty"] * df["unit_price"]

    parsed_time = pd.to_datetime(
        df["transaction_time"].astype(str).str.strip(),
        format="%H:%M:%S",
        errors="coerce",
    )
    if parsed_time.isna().all():
        parsed_time = pd.to_datetime(df["transaction_time"], errors="coerce")

    df["hour"] = parsed_time.dt.hour
    df = df.dropna(subset=["hour"])
    df["hour"] = df["hour"].astype(int)
    return df


def format_hour(h: int) -> str:
    if h == 0:
        return "12 AM"
    if h < 12:
        return f"{h} AM"
    if h == 12:
        return "12 PM"
    return f"{h - 12} PM"


def style_plotly_fig(fig: go.Figure, height: int = 385) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(35, 23, 16, 0.72)",
        plot_bgcolor="rgba(0, 0, 0, 0)",
        font=dict(family="Inter, sans-serif", color=PALETTE["cream"], size=12),
        margin=dict(l=20, r=20, t=36, b=20),
        legend=dict(
            bgcolor="rgba(29, 19, 13, 0.85)",
            bordercolor=PALETTE["border"],
            borderwidth=1,
            font=dict(color=PALETTE["cream"]),
        ),
        xaxis=dict(
            showgrid=False,
            linecolor="rgba(212, 163, 115, 0.3)",
            tickfont=dict(color=PALETTE["soft_cream"]),
            title_font=dict(color=PALETTE["gold_latte"]),
        ),
        yaxis=dict(
            gridcolor="rgba(212, 163, 115, 0.14)",
            zerolinecolor="rgba(212, 163, 115, 0.25)",
            tickfont=dict(color=PALETTE["soft_cream"]),
            title_font=dict(color=PALETTE["gold_latte"]),
        ),
    )
    return fig


# -----------------------------------------------------------------------------
# INTRADAY HOURLY FORECASTING ENGINE
# -----------------------------------------------------------------------------
def holt_linear_forecast(
    train: np.ndarray, horizon: int, alpha: float = 0.45, beta: float = 0.2
) -> tuple[np.ndarray, float]:
    """Holt's linear exponential smoothing returning multi-step forecast and residual std."""
    level = float(train[0])
    trend = float(train[1] - train[0]) if len(train) > 1 else 0.0
    fitted = [level]

    for val in train[1:]:
        prev_level = level
        level = alpha * val + (1 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1 - beta) * trend
        fitted.append(level)

    residuals = train - np.array(fitted)
    resid_std = float(np.std(residuals)) if len(residuals) > 1 else float(np.std(train)) * 0.1
    preds = np.array([max(0.0, level + (i + 1) * trend) for i in range(horizon)])
    return preds, max(resid_std, 1e-3)


def gbr_hourly_forecast(
    train_hours: np.ndarray, train_vals: np.ndarray, test_hours: np.ndarray
) -> tuple[np.ndarray, float]:
    """Recursive Gradient Boosting forecast using lag-1, lag-2, hour, and morning rush features."""
    rows_x, rows_y = [], []
    for i in range(2, len(train_vals)):
        h = int(train_hours[i])
        rows_x.append([train_vals[i - 1], train_vals[i - 2], h, 1 if 8 <= h <= 10 else 0])
        rows_y.append(train_vals[i])

    model = GradientBoostingRegressor(
        n_estimators=80, max_depth=3, learning_rate=0.08, random_state=42
    )
    model.fit(np.array(rows_x), np.array(rows_y))
    in_sample_pred = model.predict(np.array(rows_x))
    resid_std = float(np.std(np.array(rows_y) - in_sample_pred))

    history = list(train_vals)
    preds = []
    for h in test_hours:
        feat = np.array([[history[-1], history[-2], int(h), 1 if 8 <= int(h) <= 10 else 0]])
        y_hat = max(0.0, float(model.predict(feat)[0]))
        preds.append(y_hat)
        history.append(y_hat)

    return np.array(preds), max(resid_std, 1e-3)


def evaluate_hourly_models(
    hourly_series: pd.DataFrame, target_col: str, horizon: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run time-based train/test split on ordered operating hours (6 AM - 8 PM).
    Returns (predictions_df, metrics_df).
    """
    hours = hourly_series["hour"].to_numpy()
    vals = hourly_series[target_col].to_numpy(dtype=float)

    train_vals = vals[:-horizon]
    train_hours = hours[:-horizon]
    test_vals = vals[-horizon:]
    test_hours = hours[-horizon:]

    model_outputs: dict[str, tuple[np.ndarray, float]] = {}

    # 1. Naive
    naive_pred = np.full(horizon, train_vals[-1], dtype=float)
    naive_std = float(np.std(np.diff(train_vals))) if len(train_vals) > 2 else float(np.std(train_vals)) * 0.1
    model_outputs["Naive"] = (naive_pred, max(naive_std, 1e-3))

    # 2. Moving Average (3h)
    window = min(3, len(train_vals))
    ma_pred = np.full(horizon, float(np.mean(train_vals[-window:])), dtype=float)
    ma_series = pd.Series(train_vals).rolling(window).mean().dropna().to_numpy()
    ma_std = float(np.std(train_vals[window - 1 :] - ma_series)) if len(ma_series) > 1 else naive_std
    model_outputs["Moving Average (3h)"] = (ma_pred, max(ma_std, 1e-3))

    # 3. Exponential Smoothing (Holt)
    model_outputs["Exponential Smoothing"] = holt_linear_forecast(train_vals, horizon)

    # 4. Gradient Boosting (if scikit-learn is available & enough train hours)
    if HAS_SKLEARN and len(train_vals) >= 6:
        model_outputs["Gradient Boosting"] = gbr_hourly_forecast(
            train_hours, train_vals, test_hours
        )

    pred_rows = []
    metric_rows = []
    peak_idx = int(np.argmax(test_vals))

    for model_name, (preds, resid_std) in model_outputs.items():
        steps = np.arange(1, horizon + 1)
        margin = 1.96 * resid_std * np.sqrt(steps)
        lower = np.maximum(0.0, preds - margin)
        upper = preds + margin

        for idx, h in enumerate(test_hours):
            pred_rows.append(
                {
                    "hour": int(h),
                    "hour_label": format_hour(int(h)),
                    "model": model_name,
                    "actual": float(test_vals[idx]),
                    "predicted": float(preds[idx]),
                    "ci_lower": float(lower[idx]),
                    "ci_upper": float(upper[idx]),
                }
            )

        mae = float(np.mean(np.abs(test_vals - preds)))
        rmse = float(np.sqrt(np.mean((test_vals - preds) ** 2)))
        mape = float(np.mean(np.abs((test_vals - preds) / np.maximum(test_vals, 1e-6))) * 100)
        peak_err = float(
            abs(test_vals[peak_idx] - preds[peak_idx]) / max(test_vals[peak_idx], 1e-6) * 100
        )
        accuracy = max(0.0, 100.0 - mape)

        metric_rows.append(
            {
                "Model": model_name,
                "MAE": mae,
                "RMSE": rmse,
                "MAPE (%)": mape,
                "Peak Error Rate (%)": peak_err,
                "Forecast Accuracy (%)": accuracy,
            }
        )

    metrics_df = pd.DataFrame(metric_rows).sort_values("RMSE", ascending=True)
    return pd.DataFrame(pred_rows), metrics_df


# -----------------------------------------------------------------------------
# LOCATE BACKGROUND & BANNER IMAGES AUTOMATICALLY
# -----------------------------------------------------------------------------
bg_image_path = find_local_image(
    ["coffee_bg.png", "coffee_bg.jpg", "coffee_banner.png", "coffee_banner.jpg"]
)
banner_image_path = find_local_image(
    ["coffee_banner.png", "coffee_banner.jpg", "coffee_bg.png", "coffee_bg.jpg"]
)
page_bg_css = get_page_background_css(bg_image_path)

# -----------------------------------------------------------------------------
# HIGH-CONTRAST DARK-ROAST CSS
# -----------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Playfair+Display:ital,wght@0,600;0,700;1,500&display=swap');

        .stApp {{
            {page_bg_css}
            color: {PALETTE["cream"]} !important;
            font-family: 'Inter', sans-serif;
        }}

        header[data-testid="stHeader"] {{
            background-color: rgba(22, 14, 9, 0.75) !important;
            backdrop-filter: blur(8px);
        }}

        h1, h2, h3, h4, h5, p, span, label, div {{
            color: {PALETTE["cream"]};
        }}

        h1, h2, h3, h4, .editorial-title {{
            font-family: 'Playfair Display', serif !important;
            color: {PALETTE["cream"]} !important;
        }}

        section[data-testid="stSidebar"] {{
            background-color: {PALETTE["sidebar_bg"]} !important;
            border-right: 1px solid {PALETTE["border"]};
        }}
        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] span {{
            color: {PALETTE["soft_cream"]} !important;
        }}
        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {{
            color: {PALETTE["gold_latte"]} !important;
        }}

        span[data-baseweb="tag"] {{
            background-color: {PALETTE["mocha"]} !important;
            color: {PALETTE["cream"]} !important;
            border: 1px solid {PALETTE["caramel"]} !important;
        }}
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div {{
            background-color: #2A1B12 !important;
            border-color: rgba(212, 163, 115, 0.35) !important;
            color: {PALETTE["cream"]} !important;
        }}
        input {{
            color: {PALETTE["cream"]} !important;
        }}

        .hero-banner {{
            position: relative;
            width: 100%;
            min-height: 235px;
            border-radius: 18px;
            overflow: hidden;
            margin-bottom: 1.5rem;
            box-shadow: 0 16px 36px rgba(0, 0, 0, 0.45);
            border: 1px solid {PALETTE["border"]};
            display: flex;
            align-items: center;
            background-size: cover;
            background-position: center;
        }}
        .hero-overlay {{
            position: absolute;
            inset: 0;
            background: linear-gradient(
                95deg,
                rgba(20, 12, 8, 0.92) 0%,
                rgba(36, 22, 14, 0.74) 52%,
                rgba(36, 22, 14, 0.25) 100%
            );
        }}
        .hero-content {{
            position: relative;
            z-index: 2;
            padding: 2.2rem 2.8rem;
            max-width: 700px;
        }}
        .hero-badge {{
            display: inline-block;
            background-color: rgba(226, 184, 135, 0.18);
            border: 1px solid rgba(226, 184, 135, 0.55);
            color: {PALETTE["gold_latte"]} !important;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            padding: 0.32rem 0.9rem;
            border-radius: 999px;
            margin-bottom: 0.8rem;
            backdrop-filter: blur(4px);
        }}
        .hero-title {{
            font-family: 'Playfair Display', serif;
            font-size: 2.5rem;
            font-weight: 700;
            color: {PALETTE["cream"]} !important;
            margin: 0 0 0.5rem 0;
            line-height: 1.15;
        }}
        .hero-subtitle {{
            font-family: 'Inter', sans-serif;
            font-size: 0.98rem;
            color: {PALETTE["soft_cream"]} !important;
            margin: 0;
            line-height: 1.55;
        }}

        .kpi-card {{
            background: {PALETTE["card_bg"]};
            backdrop-filter: blur(10px);
            border: 1px solid {PALETTE["border"]};
            border-top: 3px solid {PALETTE["gold_latte"]};
            border-radius: 14px;
            padding: 1.2rem 1.35rem;
            box-shadow: 0 10px 24px rgba(0, 0, 0, 0.28);
            transition: transform 0.15s ease, border-color 0.15s ease;
        }}
        .kpi-card:hover {{
            transform: translateY(-2px);
            border-color: {PALETTE["gold_latte"]};
        }}
        .kpi-label {{
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: {PALETTE["gold_latte"]} !important;
            margin-bottom: 0.35rem;
        }}
        .kpi-value {{
            font-family: 'Playfair Display', serif;
            font-size: 1.9rem;
            font-weight: 700;
            color: {PALETTE["cream"]} !important;
            line-height: 1.2;
        }}
        .kpi-delta {{
            font-size: 0.82rem;
            color: {PALETTE["soft_cream"]} !important;
            margin-top: 0.38rem;
        }}

        .insight-pill {{
            background: {PALETTE["card_bg"]};
            backdrop-filter: blur(8px);
            border: 1px solid {PALETTE["border"]};
            border-left: 4px solid {PALETTE["gold_latte"]};
            border-radius: 10px;
            padding: 0.95rem 1.15rem;
            margin-bottom: 0.85rem;
            font-size: 0.94rem;
            line-height: 1.55;
            color: {PALETTE["soft_cream"]} !important;
        }}
        .insight-pill strong {{
            color: {PALETTE["gold_latte"]} !important;
        }}

        .stTabs [data-baseweb="tab-list"] {{
            gap: 10px;
            border-bottom: 1px solid {PALETTE["border"]};
            padding-bottom: 4px;
        }}
        .stTabs [data-baseweb="tab"] {{
            background-color: rgba(42, 27, 18, 0.88) !important;
            border-radius: 10px 10px 0 0;
            padding: 0.6rem 1.25rem;
            border: 1px solid {PALETTE["border"]} !important;
        }}
        .stTabs [data-baseweb="tab"] p,
        .stTabs [data-baseweb="tab"] span {{
            color: {PALETTE["soft_cream"]} !important;
            font-weight: 600 !important;
        }}
        .stTabs [aria-selected="true"] {{
            background-color: {PALETTE["gold_latte"]} !important;
            border-color: {PALETTE["gold_latte"]} !important;
        }}
        .stTabs [aria-selected="true"] p,
        .stTabs [aria-selected="true"] span {{
            color: #1A110B !important;
            font-weight: 700 !important;
        }}

        div[data-testid="stMetricValue"] {{
            color: {PALETTE["cream"]} !important;
        }}
        div[data-testid="stMetricLabel"] p {{
            color: {PALETTE["gold_latte"]} !important;
        }}
        .stDownloadButton > button {{
            background-color: {PALETTE["mocha"]} !important;
            color: {PALETTE["cream"]} !important;
            border: 1px solid {PALETTE["gold_latte"]} !important;
            border-radius: 8px;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# AUTO-LOAD DATASET
# -----------------------------------------------------------------------------
auto_csv_path = find_dataset_automatically()
df_raw = None
uploaded_csv = None

with st.sidebar:
    st.markdown("## ☕ Roastery Controls")
    if auto_csv_path is not None:
        st.success(f"Auto-loaded: {auto_csv_path.name}")
    else:
        uploaded_csv = st.file_uploader(
            "Upload Transactions CSV",
            type=["csv"],
            help=f"Save '{DEFAULT_CSV_NAME}' in this folder or Downloads for automatic loading.",
        )

    with st.expander("Banner & Data Settings", expanded=False):
        if auto_csv_path is not None:
            uploaded_csv = st.file_uploader("Override CSV (Optional)", type=["csv"])
        custom_banner_url = st.text_input(
            "Custom Banner Image URL",
            placeholder="Paste Pinterest / Unsplash image URL...",
        )

if uploaded_csv is not None:
    try:
        df_raw = load_and_prepare_data(uploaded_csv)
    except Exception as exc:
        st.error(f"Could not load uploaded file: {exc}")
        st.stop()
elif auto_csv_path is not None:
    try:
        df_raw = load_and_prepare_data(auto_csv_path)
    except Exception as exc:
        st.error(f"Could not load '{auto_csv_path}': {exc}")
        st.stop()

# -----------------------------------------------------------------------------
# HERO BANNER
# -----------------------------------------------------------------------------
banner_bg_css = get_banner_background_css(custom_banner_url, banner_image_path)
st.markdown(
    f"""
    <div class="hero-banner" style="{banner_bg_css}">
        <div class="hero-overlay"></div>
        <div class="hero-content">
            <div class="hero-badge">Afficionado Coffee Roasters • 2026 Operations</div>
            <h1 class="hero-title">Roastery Revenue & Demand Pulse</h1>
            <p class="hero-subtitle">
                Interactive store performance, hourly rush dynamics, and intraday demand
                forecasting crafted from 149K+ point-of-sale transactions.
            </p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if df_raw is None:
    st.warning(
        f"Could not auto-locate `{DEFAULT_CSV_NAME}` in your project folder, Downloads, or Documents. "
        "Please place it in the same folder as `app.py` or upload it once in the sidebar."
    )
    st.stop()

# -----------------------------------------------------------------------------
# SIDEBAR FILTERS
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Filter Transactions")
    all_stores = sorted(df_raw["store_location"].unique().tolist())
    selected_stores = st.multiselect(
        "Store Locations",
        options=all_stores,
        default=all_stores,
    )

    all_categories = sorted(df_raw["product_category"].unique().tolist())
    selected_categories = st.multiselect(
        "Product Categories",
        options=all_categories,
        default=all_categories,
    )

    min_hour, max_hour = int(df_raw["hour"].min()), int(df_raw["hour"].max())
    hour_range = st.slider(
        "Operating Hours",
        min_value=min_hour,
        max_value=max_hour,
        value=(min_hour, max_hour),
        format="%d:00",
    )

    st.divider()
    st.caption(
        "Dataset records `year` (2025) and `transaction_time` without calendar dates, "
        "so forecasting models operate on the ordered intraday hourly series (6 AM–8 PM)."
    )

df = df_raw[
    (df_raw["store_location"].isin(selected_stores))
    & (df_raw["product_category"].isin(selected_categories))
    & (df_raw["hour"].between(hour_range[0], hour_range[1]))
]

if df.empty:
    st.warning("No transactions match your current filters. Try widening the selection.")
    st.stop()

# -----------------------------------------------------------------------------
# EXECUTIVE KPI ROW
# -----------------------------------------------------------------------------
total_revenue = df["revenue"].sum()
total_tx = df["transaction_id"].nunique()
total_units = int(df["transaction_qty"].sum())
avg_tx_value = total_revenue / total_tx if total_tx else 0.0

hourly_totals = df.groupby("hour")["transaction_qty"].sum()
peak_hour = int(hourly_totals.idxmax())
peak_hour_units = int(hourly_totals.max())

store_revs = df.groupby("store_location")["revenue"].sum()
top_store = store_revs.idxmax()
top_store_rev = store_revs.max()

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Total Revenue</div>
            <div class="kpi-value">${total_revenue:,.2f}</div>
            <div class="kpi-delta">Top store: {top_store} (${top_store_rev:,.0f})</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Transactions</div>
            <div class="kpi-value">{total_tx:,}</div>
            <div class="kpi-delta">Across {df['store_location'].nunique()} store(s)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Units Sold</div>
            <div class="kpi-value">{total_units:,}</div>
            <div class="kpi-delta">Peak rush: {format_hour(peak_hour)} ({peak_hour_units:,} units)</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with col4:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Avg Transaction Value</div>
            <div class="kpi-value">${avg_tx_value:,.2f}</div>
            <div class="kpi-delta">{total_units / total_tx:.2f} units / order</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# MAIN DASHBOARD TABS
# -----------------------------------------------------------------------------
tab_overview, tab_forecast, tab_heatmap, tab_products, tab_insights = st.tabs(
    [
        "☕ Overview & Hourly Rush",
        "🔮 Forecasting & Models",
        "🔥 Store × Hour Heatmap",
        "🥐 Categories & Best Sellers",
        "📋 Insights & Data Explorer",
    ]
)

# --- TAB 1: OVERVIEW & HOURLY RUSH ---
with tab_overview:
    c1, c2 = st.columns([1.45, 1])

    with c1:
        st.markdown("#### Hourly Revenue & Unit Demand")
        metric_choice = st.radio(
            "View metric",
            ["Revenue ($)", "Units Sold"],
            horizontal=True,
            label_visibility="collapsed",
        )
        hourly_df = (
            df.groupby("hour", as_index=False)
            .agg(revenue=("revenue", "sum"), units=("transaction_qty", "sum"))
            .sort_values("hour")
        )
        hourly_df["hour_label"] = hourly_df["hour"].apply(format_hour)

        y_col = "revenue" if metric_choice == "Revenue ($)" else "units"
        y_title = "Revenue ($)" if metric_choice == "Revenue ($)" else "Units Sold"

        fig_hourly = px.area(
            hourly_df,
            x="hour_label",
            y=y_col,
            markers=True,
            color_discrete_sequence=[PALETTE["gold_latte"]],
        )
        fig_hourly.update_traces(
            fillcolor="rgba(226, 184, 135, 0.22)",
            line=dict(width=3, color=PALETTE["gold_latte"]),
            marker=dict(size=7, color=PALETTE["cream"]),
        )
        if hour_range[0] <= 8 and hour_range[1] >= 10:
            fig_hourly.add_vrect(
                x0="8 AM",
                x1="10 AM",
                fillcolor="rgba(201, 154, 107, 0.16)",
                line_width=0,
                annotation_text="Morning Rush",
                annotation_position="top left",
                annotation_font_color=PALETTE["gold_latte"],
            )
        fig_hourly.update_layout(xaxis_title="Hour of Day", yaxis_title=y_title)
        st.plotly_chart(style_plotly_fig(fig_hourly, 390), width="stretch")

    with c2:
        st.markdown("#### Revenue & Avg Ticket by Store")
        store_df = (
            df.groupby("store_location", as_index=False)
            .agg(
                revenue=("revenue", "sum"),
                units=("transaction_qty", "sum"),
                transactions=("transaction_id", "nunique"),
            )
            .sort_values("revenue", ascending=False)
        )
        store_df["atv"] = store_df["revenue"] / store_df["transactions"]

        fig_store = px.bar(
            store_df,
            x="store_location",
            y="revenue",
            color="store_location",
            color_discrete_map=STORE_COLORS,
            text=store_df["revenue"].apply(lambda x: f"${x:,.0f}"),
        )
        fig_store.update_traces(
            textposition="outside",
            textfont=dict(color=PALETTE["cream"]),
            showlegend=False,
        )
        fig_store.update_layout(
            xaxis_title="",
            yaxis_title="Revenue ($)",
            yaxis_range=[0, store_df["revenue"].max() * 1.18],
        )
        st.plotly_chart(style_plotly_fig(fig_store, 340), width="stretch")

        atv_cols = st.columns(len(store_df))
        for idx, row in store_df.reset_index(drop=True).iterrows():
            with atv_cols[idx]:
                st.metric(
                    label=f"{row['store_location']} ATV",
                    value=f"${row['atv']:.2f}",
                    delta=f"{int(row['units']):,} units",
                )

# --- TAB 2: FORECASTING & MODELS ---
with tab_forecast:
    st.markdown("#### Intraday Hourly Forecasting & Model Comparison")
    st.caption(
        "Time-based train/test split on continuous operating hours (6 AM–8 PM). "
        "Because the source CSV omits calendar dates, predictions are evaluated across intraday hours "
        "and paired with scenario simulations below."
    )

    fc1, fc2, fc3, fc4 = st.columns([1.2, 1, 1.3, 1])
    with fc1:
        fc_store = st.selectbox(
            "Target Store",
            options=["All Stores (Combined)"] + all_stores,
        )
    with fc2:
        fc_metric = st.radio(
            "Target Variable",
            options=["Revenue ($)", "Units Sold"],
            horizontal=True,
        )
    with fc3:
        avail_models = ["Naive", "Moving Average (3h)", "Exponential Smoothing"]
        if HAS_SKLEARN:
            avail_models.append("Gradient Boosting")
        selected_model = st.selectbox(
            "Highlight Model (with 95% CI)",
            options=avail_models,
            index=len(avail_models) - 1,
        )
    with fc4:
        horizon = st.slider(
            "Test Horizon (Hours)",
            min_value=2,
            max_value=6,
            value=4,
            help="Holds out the final N operating hours for out-of-sample evaluation.",
        )

    fc_source = df_raw if fc_store == "All Stores (Combined)" else df_raw[df_raw["store_location"] == fc_store]
    fc_hourly = (
        fc_source.groupby("hour", as_index=False)
        .agg(revenue=("revenue", "sum"), units=("transaction_qty", "sum"))
        .set_index("hour")
        .reindex(range(min_hour, max_hour + 1), fill_value=0)
        .reset_index()
    )
    fc_hourly["hour_label"] = fc_hourly["hour"].apply(format_hour)

    target_col = "revenue" if fc_metric == "Revenue ($)" else "units"
    preds_df, metrics_df = evaluate_hourly_models(fc_hourly, target_col, horizon)

    best_model = metrics_df.iloc[0]
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Best Model (Lowest RMSE)", best_model["Model"])
    with m2:
        st.metric("Forecast Accuracy", f"{best_model['Forecast Accuracy (%)']:.1f}%")
    with m3:
        st.metric("Peak Error Rate", f"{best_model['Peak Error Rate (%)']:.1f}%")

    # Actual + Highlighted Model Forecast + 95% Confidence Interval
    train_part = fc_hourly.iloc[:-horizon]
    model_sub = preds_df[preds_df["model"] == selected_model].sort_values("hour")

    fig_fc = go.Figure()
    # Full actual series
    fig_fc.add_trace(
        go.Scatter(
            x=fc_hourly["hour_label"],
            y=fc_hourly[target_col],
            mode="lines+markers",
            name="Actual",
            line=dict(color=PALETTE["cream"], width=3),
            marker=dict(size=7, color=PALETTE["cream"]),
        )
    )
    # Confidence interval band
    fig_fc.add_trace(
        go.Scatter(
            x=pd.concat([model_sub["hour_label"], model_sub["hour_label"].iloc[::-1]]),
            y=pd.concat([model_sub["ci_upper"], model_sub["ci_lower"].iloc[::-1]]),
            fill="toself",
            fillcolor="rgba(226, 184, 135, 0.20)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="95% Confidence Interval",
        )
    )
    # Predicted line
    fig_fc.add_trace(
        go.Scatter(
            x=model_sub["hour_label"],
            y=model_sub["predicted"],
            mode="lines+markers",
            name=f"{selected_model} Forecast",
            line=dict(color=PALETTE["gold_latte"], width=3, dash="dash"),
            marker=dict(size=8, symbol="diamond", color=PALETTE["gold_latte"]),
        )
    )
    fig_fc.add_vrect(
        x0=model_sub["hour_label"].iloc[0],
        x1=model_sub["hour_label"].iloc[-1],
        fillcolor="rgba(201, 154, 107, 0.10)",
        line_width=0,
        annotation_text="Test Window",
        annotation_position="top left",
        annotation_font_color=PALETTE["gold_latte"],
    )
    fig_fc.update_layout(
        xaxis_title="Operating Hour",
        yaxis_title=fc_metric,
    )
    st.plotly_chart(style_plotly_fig(fig_fc, 390), width="stretch")

    sc_left, sc_right = st.columns([1.25, 1])
    with sc_left:
        st.markdown("#### Model Evaluation Scorecard")
        display_metrics = metrics_df.copy()
        fmt_prefix = "$" if target_col == "revenue" else ""
        display_metrics["MAE"] = display_metrics["MAE"].apply(lambda x: f"{fmt_prefix}{x:,.2f}")
        display_metrics["RMSE"] = display_metrics["RMSE"].apply(lambda x: f"{fmt_prefix}{x:,.2f}")
        display_metrics["MAPE (%)"] = display_metrics["MAPE (%)"].apply(lambda x: f"{x:.2f}%")
        display_metrics["Peak Error Rate (%)"] = display_metrics["Peak Error Rate (%)"].apply(
            lambda x: f"{x:.2f}%"
        )
        display_metrics["Forecast Accuracy (%)"] = display_metrics["Forecast Accuracy (%)"].apply(
            lambda x: f"{x:.2f}%"
        )
        st.dataframe(display_metrics, width="stretch", hide_index=True)

    with sc_right:
        st.markdown("#### Demand Rush Scenario Simulation")
        rush_pct = st.slider(
            "Demand Volatility / Rush Sensitivity (%)",
            min_value=5,
            max_value=30,
            value=15,
            step=5,
        )
        baseline_total = float(fc_hourly[target_col].sum())
        worst_case = baseline_total * (1 - rush_pct / 100)
        best_case = baseline_total * (1 + rush_pct / 100)

        unit_label = "$" if target_col == "revenue" else ""
        suffix = "" if target_col == "revenue" else " units"
        st.markdown(
            f"""
            <div class="insight-pill">
                <strong>Worst-Case (-{rush_pct}%):</strong> {unit_label}{worst_case:,.0f}{suffix}<br>
                <strong>Baseline Observed:</strong> {unit_label}{baseline_total:,.0f}{suffix}<br>
                <strong>Peak-Rush (+{rush_pct}%):</strong> {unit_label}{best_case:,.0f}{suffix}
            </div>
            """,
            unsafe_allow_html=True,
        )
        # Live dynamic suggestions that adapt to store, slider %, and model performance
        store_peak_hr = int(fc_hourly.loc[fc_hourly[target_col].idxmax(), "hour"])
        store_peak_val = float(fc_hourly[target_col].max())
        closing_val = float(fc_hourly.loc[fc_hourly["hour"] == max_hour, target_col].iloc[0]) if (fc_hourly["hour"] == max_hour).any() else 0.0

        if rush_pct <= 10:
            surge_level = "Steady Operations"
            staff_tip = f"Keep standard shift coverage; maintain a light {rush_pct}% buffer on milk and espresso beans."
            waste_tip = f"Hold normal bakery par levels; review {format_hour(max_hour)} leftovers before next-day prep."
        elif rush_pct <= 20:
            surge_level = "Moderate Rush Buffer"
            staff_tip = f"Add 1 float barista from 8 AM to 11 AM around the {format_hour(store_peak_hr)} peak and pre-prep +{rush_pct}% espresso/chai."
            waste_tip = f"If demand dips -{rush_pct}%, trim afternoon pastry restocks after 2 PM to prevent end-of-day waste."
        else:
            surge_level = "High Surge Alert"
            staff_tip = f"Overlap morning shifts (7:30 AM–11:30 AM) for {fc_store} and pre-batch +{rush_pct}% cold brew & chai concentrates."
            waste_tip = f"High {rush_pct}% swing risk: split pastry deliveries into morning/midday batches and discount slow items before {format_hour(max_hour)}."

        if fc_store == "Astoria":
            store_tip = "Astoria has the lowest avg ticket ($4.59) — prompt baristas to suggest pastry or syrup add-ons during morning rush."
        elif fc_store == "Lower Manhattan":
            store_tip = "Lower Manhattan leads in avg ticket ($4.81) — prioritize fast espresso/specialty drink throughput at peak hour."
        elif fc_store == "Hell's Kitchen":
            store_tip = "Hell's Kitchen is the top revenue store ($236.5K) — protect speed-of-service during the 8 AM–10 AM rush."
        else:
            store_tip = "Allocate extra morning staff to Hell's Kitchen & Lower Manhattan, and run add-on promos at Astoria."

        peak_fmt = f"${store_peak_val:,.0f}" if target_col == "revenue" else f"{int(store_peak_val):,} units"
        st.markdown(
            f"""
            <div class="insight-pill">
                <strong>Live Action Plan ({surge_level} • ±{rush_pct}%):</strong><br>
                • <strong>Staffing & Prep:</strong> {staff_tip}<br>
                • <strong>Waste Control:</strong> {waste_tip}<br>
                • <strong>Store Focus ({fc_store}):</strong> {store_tip} (Peak at <strong>{format_hour(store_peak_hr)}</strong>: {peak_fmt}).<br>
                • <strong>Model Note:</strong> <em>{best_model['Model']}</em> leads with <strong>{best_model['Peak Error Rate (%)']:.1f}%</strong> peak error; expect a sharp closing drop at {format_hour(max_hour)}.
            </div>
            """,
            unsafe_allow_html=True,
        )

        if not HAS_SKLEARN:
            st.info(
                "Install `scikit-learn` (`pip install -r requirements.txt`) to enable Gradient Boosting alongside the statistical baselines."
            )

    # Dynamic Situation-Aware Suggestions
    st.markdown("#### 💡 Live Manager Suggestions (Updates with Your Sliders)")
    store_peak_hr = int(fc_hourly.loc[fc_hourly[target_col].idxmax(), "hour"])
    store_peak_val = float(fc_hourly[target_col].max())
    rush_peak_val = store_peak_val * (1 + rush_pct / 100)
    extra_buffer = best_case - baseline_total
    downside_gap = baseline_total - worst_case

    if rush_pct >= 20:
        rush_level = "High-Surge Alert"
        staff_tip = (
            f"Add <strong>1–2 extra barista/POS shifts</strong> for the {format_hour(store_peak_hr)} rush "
            "and pre-batch espresso, chai, and cold brew before 8 AM."
        )
    elif rush_pct >= 12:
        rush_level = "Moderate Rush Plan"
        staff_tip = (
            f"Keep a <strong>+{rush_pct}% safety buffer</strong> on milk, syrups, and cups, "
            f"and stagger breaks outside 8 AM–11 AM."
        )
    else:
        rush_level = "Steady Demand Plan"
        staff_tip = (
            f"Standard staffing works well; maintain a light <strong>+{rush_pct}%</strong> "
            "back-up stock for peak morning orders."
        )

    if fc_store == "Lower Manhattan":
        store_tip = "Lower Manhattan has the highest ticket size ($4.81 ATV)—promote premium coffee beans & specialty lattes."
    elif fc_store == "Hell's Kitchen":
        store_tip = "Hell's Kitchen drives the highest total volume—prioritize fast espresso bar throughput between 8 AM and 10 AM."
    elif fc_store == "Astoria":
        store_tip = "Astoria has room to grow ticket size—bundle pastries/bakery items with morning tea & coffee."
    else:
        store_tip = "Across all 3 stores, focus extra morning prep on Hell's Kitchen and Lower Manhattan (10 AM peak)."

    peak_fmt = f"${store_peak_val:,.0f}" if target_col == "revenue" else f"{store_peak_val:,.0f} units"
    rush_peak_fmt = f"${rush_peak_val:,.0f}" if target_col == "revenue" else f"{rush_peak_val:,.0f} units"
    extra_fmt = f"${extra_buffer:,.0f}" if target_col == "revenue" else f"{extra_buffer:,.0f} units"
    down_fmt = f"${downside_gap:,.0f}" if target_col == "revenue" else f"{downside_gap:,.0f} units"

    sg1, sg2, sg3 = st.columns(3)
    with sg1:
        st.markdown(
            f"""
            <div class="insight-pill">
                <strong>🚀 {rush_level} (+{rush_pct}%):</strong><br>
                Expect up to <strong>+{extra_fmt}</strong> extra demand (peak hour jumping from
                <strong>{peak_fmt}</strong> to <strong>{rush_peak_fmt}</strong>). {staff_tip}
            </div>
            """,
            unsafe_allow_html=True,
        )
    with sg2:
        st.markdown(
            f"""
            <div class="insight-pill">
                <strong>🛡️ Waste-Control Plan (-{rush_pct}%):</strong><br>
                If traffic drops by <strong>{down_fmt}</strong>, trim perishable bakery & milk prep
                by <strong>{rush_pct}%</strong> and run afternoon tea/pastry combo deals after 2 PM.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with sg3:
        st.markdown(
            f"""
            <div class="insight-pill">
                <strong>🎯 Store & Model Insight ({fc_store}):</strong><br>
                <strong>{best_model['Model']}</strong> leads with only
                <strong>{best_model['Peak Error Rate (%)']:.1f}%</strong> peak-hour error. {store_tip}
            </div>
            """,
            unsafe_allow_html=True,
        )

# --- TAB 3: STORE x HOUR HEATMAP ---
with tab_heatmap:
    st.markdown("#### Store Demand Intensity Across Operating Hours")
    st.caption("Spot peak staffing windows and store-specific rush hours at a glance.")

    heat_metric = st.radio(
        "Heatmap value",
        ["Units Sold", "Revenue ($)"],
        horizontal=True,
    )
    agg_col = "transaction_qty" if heat_metric == "Units Sold" else "revenue"

    pivot_df = (
        df.pivot_table(
            index="store_location",
            columns="hour",
            values=agg_col,
            aggfunc="sum",
            fill_value=0,
        )
        .sort_index()
    )
    pivot_df.columns = [format_hour(int(h)) for h in pivot_df.columns]

    fig_heat = px.imshow(
        pivot_df,
        aspect="auto",
        color_continuous_scale=[
            "#24160F",
            "#5C3824",
            "#8B5E3C",
            "#C99A6B",
            "#F5E6D3",
        ],
        text_auto=".0f",
    )
    fig_heat.update_layout(
        xaxis_title="Hour of Day",
        yaxis_title="",
        coloraxis_colorbar=dict(
            title=heat_metric,
            tickfont=dict(color=PALETTE["cream"]),
            title_font=dict(color=PALETTE["gold_latte"]),
        ),
    )
    st.plotly_chart(style_plotly_fig(fig_heat, 360), width="stretch")

    st.markdown("#### Store Peak-Hour Summary")
    peak_rows = []
    for store in sorted(df["store_location"].unique()):
        sub = df[df["store_location"] == store]
        hr_units = sub.groupby("hour")["transaction_qty"].sum()
        hr_rev = sub.groupby("hour")["revenue"].sum()
        p_hr = int(hr_units.idxmax())
        peak_rows.append(
            {
                "Store Location": store,
                "Peak Hour": format_hour(p_hr),
                "Peak Hour Units": int(hr_units.loc[p_hr]),
                "Peak Hour Revenue": f"${hr_rev.loc[p_hr]:,.2f}",
                "Total Store Revenue": f"${sub['revenue'].sum():,.2f}",
            }
        )
    st.dataframe(pd.DataFrame(peak_rows), width="stretch", hide_index=True)

# --- TAB 4: CATEGORIES & BEST SELLERS ---
with tab_products:
    p1, p2 = st.columns(2)

    with p1:
        st.markdown("#### Revenue by Product Category")
        cat_df = (
            df.groupby("product_category", as_index=False)
            .agg(revenue=("revenue", "sum"), units=("transaction_qty", "sum"))
            .sort_values("revenue", ascending=True)
        )
        fig_cat = px.bar(
            cat_df,
            x="revenue",
            y="product_category",
            orientation="h",
            color="revenue",
            color_continuous_scale=["#70452D", "#C99A6B", "#F5E6D3"],
            text=cat_df["revenue"].apply(lambda x: f"${x:,.0f}"),
        )
        fig_cat.update_traces(
            textposition="outside",
            textfont=dict(color=PALETTE["cream"]),
            showlegend=False,
        )
        fig_cat.update_layout(
            xaxis_title="Revenue ($)",
            yaxis_title="",
            coloraxis_showscale=False,
            xaxis_range=[0, cat_df["revenue"].max() * 1.2],
        )
        st.plotly_chart(style_plotly_fig(fig_cat, 420), width="stretch")

    with p2:
        st.markdown("#### Top 10 Best-Selling Products (Units)")
        top_prod_df = (
            df.groupby("product_detail", as_index=False)
            .agg(units=("transaction_qty", "sum"), revenue=("revenue", "sum"))
            .sort_values("units", ascending=False)
            .head(10)
            .sort_values("units", ascending=True)
        )
        fig_top = px.bar(
            top_prod_df,
            x="units",
            y="product_detail",
            orientation="h",
            color_discrete_sequence=[PALETTE["gold_latte"]],
            text=top_prod_df["units"].apply(lambda x: f"{x:,}"),
        )
        fig_top.update_traces(
            textposition="outside",
            textfont=dict(color=PALETTE["cream"]),
        )
        fig_top.update_layout(
            xaxis_title="Units Sold",
            yaxis_title="",
            xaxis_range=[0, top_prod_df["units"].max() * 1.18],
        )
        st.plotly_chart(style_plotly_fig(fig_top, 420), width="stretch")

    st.markdown("#### Category Mix Across Stores")
    store_cat_df = df.groupby(["product_category", "store_location"], as_index=False)[
        "revenue"
    ].sum()
    fig_sc = px.bar(
        store_cat_df,
        x="product_category",
        y="revenue",
        color="store_location",
        barmode="group",
        color_discrete_map=STORE_COLORS,
    )
    fig_sc.update_layout(
        xaxis_title="",
        yaxis_title="Revenue ($)",
        legend_title="Store",
    )
    st.plotly_chart(style_plotly_fig(fig_sc, 360), width="stretch")

# --- TAB 5: INSIGHTS & DATA EXPLORER ---
with tab_insights:
    st.markdown("#### Operational Takeaways & Recommendations")
    i1, i2 = st.columns(2)
    with i1:
        st.markdown(
            """
            <div class="insight-pill">
                <strong>Morning Rush Staffing (8 AM – 10 AM):</strong> Demand peaks sharply at
                <strong>10 AM</strong> across all three locations. Front-load barista shifts and
                espresso/chai prep before 8 AM to protect speed of service.
            </div>
            <div class="insight-pill">
                <strong>Core Beverage Anchors:</strong> <em>Coffee</em> and <em>Tea</em> drive
                the majority of revenue and volume, led by Earl Grey, Dark Chocolate, Morning
                Sunrise Chai, and Lattes.
            </div>
            """,
            unsafe_allow_html=True,
        )
    with i2:
        st.markdown(
            """
            <div class="insight-pill">
                <strong>Ticket Size vs. Volume:</strong> Lower Manhattan posts the highest
                average transaction value (<strong>$4.81</strong>), while Hell's Kitchen leads
                in total revenue (<strong>$236.5K</strong>). Bundle bakery add-ons at Astoria to lift ATV.
            </div>
            <div class="insight-pill">
                <strong>Data Engineering Recommendation:</strong> Adding a <code>transaction_date</code>
                column to POS exports will unlock full 1–30 day Prophet/SARIMA calendar forecasting
                with day-of-week and seasonal indicators.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Filtered Transaction Explorer")
    search_term = st.text_input(
        "Search product detail or type",
        placeholder="e.g., Chai, Latte, Ethiopia, Croissant...",
    )
    explorer_df = df
    if search_term.strip():
        mask = explorer_df["product_detail"].str.contains(
            search_term, case=False, na=False
        ) | explorer_df["product_type"].str.contains(search_term, case=False, na=False)
        explorer_df = explorer_df[mask]

    st.dataframe(explorer_df.head(500), width="stretch", hide_index=True)

    csv_export = explorer_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered Data (CSV)",
        data=csv_export,
        file_name="afficionado_filtered_transactions.csv",
        mime="text/csv",
    )