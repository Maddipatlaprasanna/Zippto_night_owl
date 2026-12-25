"""
Zippto Night Owl - Night Delivery Business Analysis Dashboard
Interactive Streamlit + Plotly dashboard built on verified, cleaned data.
"""

from __future__ import annotations

import datetime as dt
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from data_processing import (
    LAUNCH_DATE,
    ZipptoDataset,
    compute_experiment_metrics,
    compute_operations_metrics,
    compute_overview_metrics,
    filter_orders,
    load_and_clean_data,
)

# ---------------------------------------------------------------------------
# Page Config & Theme Palette
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Zippto Night Owl | Business Analytics",
    page_icon="🦉",
    layout="wide",
    initial_sidebar_state="expanded",
)

COLORS = {
    "bg": "#0B1026",
    "surface": "#131A38",
    "surface_alt": "#192247",
    "border": "rgba(139, 92, 246, 0.25)",
    "text": "#F1F5F9",
    "muted": "#94A3B8",
    "purple": "#8B5CF6",
    "violet": "#A855F7",
    "indigo": "#6366F1",
    "cyan": "#22D3EE",
    "emerald": "#10B981",
    "amber": "#F59E0B",
    "rose": "#F43F5E",
    "slate": "#64748B",
}

CITY_COLORS = {
    "Bengaluru": "#8B5CF6",
    "Mumbai": "#22D3EE",
    "Gurugram": "#F59E0B",
    "Hyderabad": "#EC4899",
}

BAND_COLORS = {
    "Day": "#38BDF8",
    "Night": "#A855F7",
}

GROUP_COLORS = {
    "free_delivery": "#A855F7",
    "control": "#38BDF8",
}

STATUS_COLORS = {
    "DELIVERED": "#10B981",
    "REFUNDED": "#F43F5E",
    "CANCELLED": "#F59E0B",
}

# ---------------------------------------------------------------------------
# Custom CSS (Dark Navy & Purple Theme)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background: radial-gradient(circle at 12% 10%, rgba(124, 58, 237, 0.14), transparent 36%),
                    radial-gradient(circle at 88% 8%, rgba(34, 211, 238, 0.08), transparent 32%),
                    linear-gradient(180deg, #090D20 0%, #0B1026 55%, #0D1230 100%);
        color: #F1F5F9;
    }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0E1430 0%, #0A0F24 100%);
        border-right: 1px solid rgba(139, 92, 246, 0.22);
    }

    section[data-testid="stSidebar"] .stRadio > div[role="radiogroup"] {
        gap: 6px;
    }

    section[data-testid="stSidebar"] .stRadio label {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(148, 163, 184, 0.12);
        border-radius: 10px;
        padding: 8px 12px;
        transition: all 0.2s ease;
    }

    section[data-testid="stSidebar"] .stRadio label:hover {
        border-color: rgba(168, 85, 247, 0.55);
        background: rgba(139, 92, 246, 0.14);
    }

    .hero-box {
        background: linear-gradient(135deg, rgba(25, 34, 71, 0.92) 0%, rgba(45, 26, 87, 0.85) 100%);
        border: 1px solid rgba(168, 85, 247, 0.35);
        border-radius: 18px;
        padding: 22px 26px;
        margin-bottom: 18px;
        box-shadow: 0 12px 32px rgba(0, 0, 0, 0.32);
    }

    .hero-eyebrow {
        color: #C4B5FD;
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        margin-bottom: 6px;
    }

    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        line-height: 1.18;
        margin: 0 0 6px 0;
        background: linear-gradient(90deg, #FFFFFF 0%, #E9D5FF 55%, #A5F3FC 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero-subtitle {
        color: #CBD5E1;
        font-size: 0.92rem;
        margin: 0;
    }

    .scope-pill {
        display: inline-block;
        margin-top: 10px;
        padding: 4px 12px;
        border-radius: 999px;
        background: rgba(139, 92, 246, 0.2);
        border: 1px solid rgba(168, 85, 247, 0.4);
        color: #DDD6FE;
        font-size: 0.76rem;
        font-weight: 600;
    }

    .kpi-card {
        background: linear-gradient(160deg, rgba(21, 29, 59, 0.95) 0%, rgba(16, 22, 46, 0.95) 100%);
        border: 1px solid rgba(139, 92, 246, 0.26);
        border-radius: 14px;
        padding: 16px 18px;
        height: 100%;
        box-shadow: 0 8px 22px rgba(0, 0, 0, 0.24);
        transition: transform 0.18s ease, border-color 0.18s ease;
    }

    .kpi-card:hover {
        transform: translateY(-2px);
        border-color: rgba(168, 85, 247, 0.65);
    }

    .kpi-accent-purple { border-top: 3px solid #A855F7; }
    .kpi-accent-cyan   { border-top: 3px solid #22D3EE; }
    .kpi-accent-green  { border-top: 3px solid #10B981; }
    .kpi-accent-rose   { border-top: 3px solid #F43F5E; }
    .kpi-accent-amber  { border-top: 3px solid #F59E0B; }

    .kpi-label {
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 6px;
    }

    .kpi-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: #F8FAFC;
        line-height: 1.2;
        margin-bottom: 6px;
    }

    .kpi-sub {
        font-size: 0.78rem;
        color: #CBD5E1;
        line-height: 1.3;
    }

    .badge-pos {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        background: rgba(16, 185, 129, 0.16);
        color: #6EE7B7;
        font-weight: 600;
        font-size: 0.74rem;
    }

    .badge-neg {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        background: rgba(244, 63, 94, 0.16);
        color: #FDA4AF;
        font-weight: 600;
        font-size: 0.74rem;
    }

    .badge-info {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        background: rgba(139, 92, 246, 0.2);
        color: #DDD6FE;
        font-weight: 600;
        font-size: 0.74rem;
    }

    .section-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #E2E8F0;
        margin: 18px 0 8px 0;
        padding-left: 10px;
        border-left: 3px solid #A855F7;
    }

    .insight-card {
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.13) 0%, rgba(34, 211, 238, 0.06) 100%);
        border: 1px solid rgba(168, 85, 247, 0.32);
        border-radius: 12px;
        padding: 14px 18px;
        margin: 12px 0;
        color: #E2E8F0;
        font-size: 0.89rem;
        line-height: 1.5;
    }

    .insight-card-warn {
        background: linear-gradient(135deg, rgba(244, 63, 94, 0.12) 0%, rgba(245, 158, 11, 0.06) 100%);
        border: 1px solid rgba(244, 63, 94, 0.35);
    }

    .sidebar-brand {
        background: linear-gradient(135deg, rgba(124, 58, 237, 0.28) 0%, rgba(30, 41, 82, 0.65) 100%);
        border: 1px solid rgba(168, 85, 247, 0.35);
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 14px;
    }

    .sidebar-brand h2 {
        margin: 0;
        font-size: 1.15rem;
        font-weight: 800;
        color: #FFFFFF;
    }

    .sidebar-brand p {
        margin: 3px 0 0 0;
        font-size: 0.76rem;
        color: #C4B5FD;
    }

    div[data-testid="stExpander"] {
        background: rgba(19, 26, 56, 0.72);
        border: 1px solid rgba(139, 92, 246, 0.24);
        border-radius: 12px;
    }

    div[data-testid="stTabs"] button[role="tab"] {
        color: #94A3B8;
        font-weight: 600;
    }

    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        color: #E9D5FF;
        border-bottom-color: #A855F7;
    }

    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Formatting & UI Helpers
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading & cleaning 340,249 Zippto order records...")
def get_dataset() -> ZipptoDataset:
    return load_and_clean_data()


def fmt_int(val: float | int) -> str:
    return f"{int(round(val)):,}"


def fmt_inr(val: float, decimals: int = 0) -> str:
    sign = "-" if val < 0 else ""
    abs_val = abs(val)
    if decimals == 0:
        return f"{sign}₹{abs_val:,.0f}"
    return f"{sign}₹{abs_val:,.{decimals}f}"


def fmt_inr_compact(val: float) -> str:
    sign = "-" if val < 0 else ""
    v = abs(val)
    if v >= 1e7:
        return f"{sign}₹{v / 1e7:.2f} Cr"
    if v >= 1e5:
        return f"{sign}₹{v / 1e5:.2f} L"
    if v >= 1e3:
        return f"{sign}₹{v / 1e3:.1f} K"
    return f"{sign}₹{v:,.0f}"


def render_kpi(
    label: str,
    value: str,
    subtitle: str = "",
    accent: str = "purple",
) -> None:
    st.markdown(
        f"""
        <div class="kpi-card kpi-accent-{accent}">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero(eyebrow: str, title: str, subtitle: str, scope_text: str) -> None:
    st.markdown(
        f"""
        <div class="hero-box">
            <div class="hero-eyebrow">{eyebrow}</div>
            <div class="hero-title">{title}</div>
            <div class="hero-subtitle">{subtitle}</div>
            <div class="scope-pill">{scope_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_fig(
    fig: go.Figure,
    title: str = "",
    height: int = 380,
    x_title: str = "",
    y_title: str = "",
    show_legend: bool = True,
) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=15, color="#F1F5F9", family="Inter, sans-serif"),
            x=0.01,
            xanchor="left",
        ),
        paper_bgcolor="rgba(19, 26, 56, 0.86)",
        plot_bgcolor="rgba(11, 16, 38, 0.45)",
        font=dict(color="#CBD5E1", family="Inter, sans-serif", size=12),
        height=height,
        margin=dict(l=46, r=24, t=54, b=46),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color="#CBD5E1"),
        ),
        hoverlabel=dict(
            bgcolor="#1E293B",
            bordercolor="#8B5CF6",
            font=dict(color="#F8FAFC", size=12),
        ),
    )
    fig.update_xaxes(
        title_text=x_title,
        gridcolor="rgba(148, 163, 184, 0.12)",
        linecolor="rgba(148, 163, 184, 0.2)",
        zeroline=False,
    )
    fig.update_yaxes(
        title_text=y_title,
        gridcolor="rgba(148, 163, 184, 0.12)",
        linecolor="rgba(148, 163, 184, 0.2)",
        zerolinecolor="rgba(148, 163, 184, 0.35)",
    )
    return fig


def chart_empty_notice(message: str = "No records match the current filter selection.") -> None:
    st.info(message)


# ---------------------------------------------------------------------------
# Load Dataset
# ---------------------------------------------------------------------------
ds = get_dataset()
audit = ds.audit
all_cities = sorted(ds.orders_clean["city"].dropna().unique().tolist())
all_statuses = ["DELIVERED", "REFUNDED", "CANCELLED"]
all_bands = ["Day", "Night"]
all_groups = ["free_delivery", "control"]
min_date: dt.date = audit["min_date"]
max_date: dt.date = audit["max_date"]

# ---------------------------------------------------------------------------
# Sidebar Navigation & Filters
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <h2>🦉 Zippto Night Owl</h2>
            <p>Night Delivery Business Analytics</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        options=[
            "Business Overview",
            "Night Operations & Profitability",
            "Free Delivery Experiment",
        ],
        index=0,
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("#### Interactive Filters")

    # Initialize session state filter keys once so Reset works without Streamlit warnings
    if "f_launch" not in st.session_state:
        st.session_state["f_launch"] = False
    if "f_cities" not in st.session_state:
        st.session_state["f_cities"] = all_cities
    if "f_dates" not in st.session_state:
        st.session_state["f_dates"] = (min_date, max_date)
    if "f_bands" not in st.session_state:
        st.session_state["f_bands"] = all_bands
    if "f_statuses" not in st.session_state:
        st.session_state["f_statuses"] = all_statuses
    if "f_groups" not in st.session_state:
        st.session_state["f_groups"] = all_groups

    # Reset button support via session state
    if st.button("↺ Reset All Filters", width="stretch"):
        st.session_state["f_cities"] = all_cities
        st.session_state["f_dates"] = (min_date, max_date)
        st.session_state["f_launch"] = False
        st.session_state["f_bands"] = all_bands
        st.session_state["f_statuses"] = all_statuses
        st.session_state["f_groups"] = all_groups
        st.rerun()

    since_launch_only = st.checkbox(
        "Since Launch Only (Sep 28 – Nov 22)",
        key="f_launch",
        help="Focus strictly on weeks 9–16 when night delivery (00:00–04:00 IST) was live.",
    )

    selected_cities = st.multiselect(
        "City",
        options=all_cities,
        key="f_cities",
    )

    # Date picker bounds
    raw_date_val = st.date_input(
        "Date Range (IST)",
        min_value=min_date,
        max_value=max_date,
        key="f_dates",
    )
    if isinstance(raw_date_val, tuple) and len(raw_date_val) == 2:
        start_date, end_date = raw_date_val
    elif isinstance(raw_date_val, list) and len(raw_date_val) == 2:
        start_date, end_date = raw_date_val[0], raw_date_val[1]
    else:
        start_date = raw_date_val[0] if isinstance(raw_date_val, (tuple, list)) else raw_date_val
        end_date = start_date

    selected_bands = st.multiselect(
        "Day / Night Band",
        options=all_bands,
        key="f_bands",
        help="Night = 00:00–04:00 IST | Day = 04:00–23:59 IST",
    )

    selected_statuses = st.multiselect(
        "Order Status",
        options=all_statuses,
        key="f_statuses",
    )

    selected_groups = st.multiselect(
        "Experiment Group",
        options=all_groups,
        key="f_groups",
        format_func=lambda g: "Free Delivery" if g == "free_delivery" else "Control",
    )

    st.markdown("---")
    st.markdown(
        f"""
        <div style="font-size:0.75rem; color:#94A3B8; line-height:1.55;">
            <strong style="color:#C4B5FD;">Dataset Health</strong><br>
            • Raw rows: <code>{audit['raw_rows']:,}</code><br>
            • Duplicates removed: <code>{audit['total_duplicates_removed']:,}</code><br>
            • Test orders removed: <code>{audit['test_orders_removed']:,}</code><br>
            • UTC rows converted: <code>{audit['raw_utc_rows']:,}</code><br>
            • Cities standardized: <code>{audit['raw_city_variants']} → {audit['clean_city_count']}</code>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Effective date range when "Since Launch Only" is toggled
eff_start = max(start_date, LAUNCH_DATE) if since_launch_only else start_date
eff_end = end_date

if not selected_cities or not selected_bands or not selected_statuses or not selected_groups:
    st.warning("Select at least one option in each sidebar filter to display analytics.")
    st.stop()

if eff_end < eff_start:
    st.warning(
        f"The selected date range ({start_date} to {end_date}) has no dates on or after the "
        f"launch date ({LAUNCH_DATE}). Uncheck 'Since Launch Only' or widen the date range."
    )
    st.stop()

scope_badge = (
    f"📅 {eff_start.strftime('%b %d, %Y')} – {eff_end.strftime('%b %d, %Y')}  •  "
    f"🏙️ {len(selected_cities)}/{len(all_cities)} Cities  •  "
    f"🌗 {', '.join(selected_bands)}  •  "
    f"🧪 {', '.join('Free Delivery' if g == 'free_delivery' else 'Control' for g in selected_groups)}"
)

# Filtered datasets
filtered_all_orders = filter_orders(
    ds.orders_clean,
    cities=selected_cities,
    date_range=(eff_start, eff_end),
    hour_bands=selected_bands,
    statuses=selected_statuses,
    experiment_groups=selected_groups,
    since_launch_only=since_launch_only,
)

# Delivered orders obey City, Date, Day/Night, Experiment Group, and Status ('DELIVERED' must be selected)
if "DELIVERED" in selected_statuses:
    filtered_delivered = filter_orders(
        ds.delivered_orders,
        cities=selected_cities,
        date_range=(eff_start, eff_end),
        hour_bands=selected_bands,
        experiment_groups=selected_groups,
        since_launch_only=since_launch_only,
    )
else:
    filtered_delivered = ds.delivered_orders.iloc[0:0].copy()

# ---------------------------------------------------------------------------
# PAGE 1: BUSINESS OVERVIEW
# ---------------------------------------------------------------------------
if page == "Business Overview":
    render_hero(
        eyebrow="Page 1 of 3  •  Executive Summary",
        title="Zippto Night Owl — Business Overview",
        subtitle="16-week order volume, net GMV, customer reach, city mix, and operational trends across Bengaluru, Mumbai, Gurugram, and Hyderabad.",
        scope_text=scope_badge,
    )

    if "DELIVERED" not in selected_statuses:
        st.info("Note: 'DELIVERED' is unchecked in Order Status filter — delivered order KPIs show 0 while Order Status chart reflects selected statuses.")

    ov = compute_overview_metrics(filtered_delivered, filtered_all_orders)

    # KPI Row (5 cards)
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi(
            "Delivered Orders",
            fmt_int(ov["total_delivered"]),
            f"Night: <b>{fmt_int(ov['night_orders'])}</b> orders",
            accent="purple",
        )
    with k2:
        render_kpi(
            "Net GMV",
            fmt_inr_compact(ov["net_gmv"]),
            f"Gross: {fmt_inr_compact(ov['gross_gmv'])}  |  Ref: -{fmt_inr_compact(ov['total_refunded'])}",
            accent="cyan",
        )
    with k3:
        render_kpi(
            "Avg Order Value",
            fmt_inr(ov["aov"], 2),
            "Gross GMV per delivered order",
            accent="green",
        )
    with k4:
        render_kpi(
            "Active Customers",
            fmt_int(ov["total_customers"]),
            f"Avg {ov['total_delivered']/ov['total_customers']:.1f} orders/user" if ov["total_customers"] else "No customers",
            accent="amber",
        )
    with k5:
        render_kpi(
            "Night Order Share",
            f"{ov['night_pct']:.2f}%",
            "00:00–04:00 IST window",
            accent="rose",
        )

    # Row 1: City Distribution & Order Status Distribution
    st.markdown('<div class="section-title">City Performance & Order Status Mix</div>', unsafe_allow_html=True)
    col_left, col_right = st.columns([1.45, 1])

    with col_left:
        city_df = ov["city_summary"]
        if len(city_df):
            metric_choice = st.radio(
                "City Chart Metric",
                ["Delivered Orders", "Net GMV (₹)", "Gross GMV (₹)"],
                horizontal=True,
                label_visibility="collapsed",
            )
            y_col = (
                "delivered_orders" if metric_choice == "Delivered Orders"
                else "net_gmv" if metric_choice == "Net GMV (₹)"
                else "gross_gmv"
            )
            text_vals = (
                [f"{int(v):,}" for v in city_df[y_col]]
                if y_col == "delivered_orders"
                else [fmt_inr_compact(v) for v in city_df[y_col]]
            )
            fig_city = go.Figure(
                go.Bar(
                    x=city_df["city"],
                    y=city_df[y_col],
                    marker=dict(
                        color=[CITY_COLORS.get(c, COLORS["purple"]) for c in city_df["city"]],
                        line=dict(color="rgba(255,255,255,0.18)", width=1),
                    ),
                    text=text_vals,
                    textposition="outside",
                    textfont=dict(color="#F8FAFC", size=12),
                    hovertemplate="<b>%{x}</b><br>" + metric_choice + ": %{y:,.2f}<extra></extra>",
                )
            )
            style_fig(
                fig_city,
                title=f"City-wise {metric_choice} Distribution",
                height=370,
                x_title="City (Standardized)",
                y_title=metric_choice,
                show_legend=False,
            )
            fig_city.update_yaxes(range=[0, float(city_df[y_col].max()) * 1.18])
            st.plotly_chart(fig_city, width="stretch")
        else:
            chart_empty_notice()

    with col_right:
        st_df = ov["status_dist"]
        if len(st_df):
            # Keep vertical alignment with radio above
            st.markdown("<div style='height: 36px;'></div>", unsafe_allow_html=True)
            total_status_rows = int(st_df["count"].sum())
            fig_status = go.Figure(
                go.Pie(
                    labels=st_df["status"],
                    values=st_df["count"],
                    hole=0.62,
                    marker=dict(
                        colors=[STATUS_COLORS.get(s, COLORS["slate"]) for s in st_df["status"]],
                        line=dict(color="#0B1026", width=2),
                    ),
                    textinfo="label+percent",
                    textfont=dict(size=12, color="#F8FAFC"),
                    hovertemplate="<b>%{label}</b><br>Rows: %{value:,}<br>Share: %{percent}<extra></extra>",
                )
            )
            fig_status.add_annotation(
                text=f"<b>{total_status_rows:,}</b><br><span style='font-size:11px;color:#94A3B8'>Clean Rows</span>",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=17, color="#F8FAFC"),
            )
            style_fig(fig_status, title="Order Status Distribution", height=370, show_legend=True)
            fig_status.update_layout(margin=dict(l=20, r=20, t=54, b=24))
            st.plotly_chart(fig_status, width="stretch")
        else:
            chart_empty_notice()

    # Row 2: Daily & Weekly Order Trends
    st.markdown('<div class="section-title">Daily & Weekly Order Trends</div>', unsafe_allow_html=True)
    t_week, t_day = st.tabs(["Weekly Trend (Stacked Day vs Night)", "Daily Trend (Orders & Launch Marker)"])

    with t_week:
        wk = ov["weekly_trend"]
        if len(wk):
            fig_wk = go.Figure()
            for band in ["Day", "Night"]:
                sub = wk[wk["hour_band"] == band]
                if len(sub):
                    fig_wk.add_trace(
                        go.Bar(
                            x=sub["week_label"],
                            y=sub["orders"],
                            name=f"{band} Orders",
                            marker_color=BAND_COLORS[band],
                            hovertemplate="<b>%{x}</b><br>" + band + " Orders: %{y:,}<extra></extra>",
                        )
                    )
            fig_wk.update_layout(barmode="stack")
            style_fig(
                fig_wk,
                title="Weekly Delivered Orders (Day vs Night)",
                height=390,
                x_title="Week (Monday Start, IST)",
                y_title="Delivered Orders",
            )
            fig_wk.update_xaxes(tickangle=-30)
            st.plotly_chart(fig_wk, width="stretch")
        else:
            chart_empty_notice()

    with t_day:
        dy = ov["daily_trend"]
        if len(dy):
            fig_dy = go.Figure()
            for band in ["Day", "Night"]:
                sub = dy[dy["hour_band"] == band].sort_values("date")
                if len(sub):
                    fig_dy.add_trace(
                        go.Scatter(
                            x=sub["date"],
                            y=sub["orders"],
                            mode="lines",
                            name=f"{band} Orders",
                            line=dict(color=BAND_COLORS[band], width=2.4),
                            fill="tozeroy" if band == "Night" else None,
                            fillcolor="rgba(168, 85, 247, 0.22)" if band == "Night" else None,
                            hovertemplate="<b>%{x}</b><br>" + band + " Orders: %{y:,}<extra></extra>",
                        )
                    )
            if eff_start <= LAUNCH_DATE <= eff_end:
                fig_dy.add_vline(
                    x=str(LAUNCH_DATE),
                    line_dash="dash",
                    line_color="#F59E0B",
                    line_width=2,
                )
                fig_dy.add_annotation(
                    x=str(LAUNCH_DATE),
                    y=1.0,
                    yref="paper",
                    text="Night Launch (Sep 28)",
                    showarrow=False,
                    xanchor="left",
                    yanchor="bottom",
                    font=dict(color="#FCD34D", size=11),
                )
            style_fig(
                fig_dy,
                title="Daily Delivered Orders Trend (IST)",
                height=390,
                x_title="Date (IST)",
                y_title="Delivered Orders",
            )
            st.plotly_chart(fig_dy, width="stretch")
        else:
            chart_empty_notice()

    # Dynamic insight box
    if len(ov["city_summary"]):
        top_city = ov["city_summary"].iloc[0]
        second_city = ov["city_summary"].iloc[1] if len(ov["city_summary"]) > 1 else None
        share_top = (top_city["net_gmv"] / ov["net_gmv"] * 100.0) if ov["net_gmv"] > 0 else 0
        extra_txt = (
            f", followed by <b>{second_city['city']}</b> ({fmt_inr_compact(second_city['net_gmv'])})"
            if second_city is not None else ""
        )
        st.markdown(
            f"""
            <div class="insight-card">
                <b>Key Business Takeaway:</b> <b>{top_city['city']}</b> leads the current view with
                <b>{fmt_inr_compact(top_city['net_gmv'])}</b> in Net GMV ({share_top:.1f}% share) across
                <b>{fmt_int(top_city['delivered_orders'])}</b> delivered orders{extra_txt}.
                Overall night orders represent <b>{ov['night_pct']:.2f}%</b> of delivered volume
                ({fmt_int(ov['night_orders'])} orders).
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Row 3: City Summary Table + Export
    st.markdown('<div class="section-title">City-wise Summary Table (Ranked by Net GMV)</div>', unsafe_allow_html=True)
    if len(ov["city_summary"]):
        disp = ov["city_summary"][
            ["rank", "city", "delivered_orders", "customers", "gross_gmv", "refunded_gmv", "net_gmv", "aov", "night_orders", "night_share_pct"]
        ].copy()
        disp.columns = [
            "Rank", "City", "Delivered Orders", "Customers", "Gross GMV (₹)",
            "Refunded GMV (₹)", "Net GMV (₹)", "AOV (₹)", "Night Orders", "Night Share (%)"
        ]
        st.dataframe(
            disp.style.format(
                {
                    "Delivered Orders": "{:,.0f}",
                    "Customers": "{:,.0f}",
                    "Gross GMV (₹)": "₹{:,.2f}",
                    "Refunded GMV (₹)": "₹{:,.2f}",
                    "Net GMV (₹)": "₹{:,.2f}",
                    "AOV (₹)": "₹{:,.2f}",
                    "Night Orders": "{:,.0f}",
                    "Night Share (%)": "{:.2f}%",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "⬇ Download City Summary CSV",
            data=disp.to_csv(index=False).encode("utf-8"),
            file_name="zippto_city_summary.csv",
            mime="text/csv",
        )

    # Expandable Data Quality Audit Panel
    with st.expander("🔍 Data Quality & Cleaning Audit Pipeline (Q10 & Q11 Verification)"):
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Raw Order Rows", f"{audit['raw_rows']:,}")
        a2.metric("Duplicates Removed (Q10)", f"{audit['total_duplicates_removed']:,}", f"{audit['exact_duplicates_removed']:,} exact + {audit['order_id_duplicates_removed']:,} ID")
        a3.metric("Raw UTC Rows (Q11)", f"{audit['raw_utc_rows']:,}", "Converted to IST")
        a4.metric("Refund Rows Matched", f"{audit['matched_refunds']:,} / {audit['refund_records']:,}", f"{audit['unmatched_refunds']} unmatched")

        funnel_df = pd.DataFrame(
            {
                "Stage": [
                    "Raw orders.csv",
                    "After Exact Dedupe",
                    "After order_id Dedupe",
                    "After Removing Test Orders",
                    "Delivered Orders (Q1)",
                ],
                "Rows": [
                    audit["raw_rows"],
                    audit["raw_rows"] - audit["exact_duplicates_removed"],
                    audit["raw_rows"] - audit["total_duplicates_removed"],
                    audit["clean_total_rows"],
                    audit["delivered_orders"],
                ],
            }
        )
        fig_funnel = go.Figure(
            go.Funnel(
                y=funnel_df["Stage"],
                x=funnel_df["Rows"],
                textinfo="value+percent initial",
                marker=dict(color=["#6366F1", "#7C3AED", "#8B5CF6", "#A855F7", "#10B981"]),
            )
        )
        style_fig(fig_funnel, title="Data Cleaning Pipeline Funnel", height=320, show_legend=False)
        st.plotly_chart(fig_funnel, width="stretch")


# ---------------------------------------------------------------------------
# PAGE 2: NIGHT OPERATIONS AND PROFITABILITY
# ---------------------------------------------------------------------------
elif page == "Night Operations & Profitability":
    render_hero(
        eyebrow="Page 2 of 3  •  Unit Economics & SLA",
        title="Night Operations & Profitability",
        subtitle="Comparing Day (04:00–23:59 IST) vs Night (00:00–04:00 IST) order economics, SLA reliability, city contribution margins, refunds, and hourly throughput.",
        scope_text=scope_badge,
    )

    if eff_start < LAUNCH_DATE:
        st.info(
            "💡 Showing both pre-launch and post-launch weeks. Night delivery launched on **28 Sep 2026**; "
            "fixed night store costs (₹2,300/store/night) are applied strictly to launch nights "
            f"within your date range (**{LAUNCH_DATE}** – **{eff_end}**). Toggle **Since Launch Only** in the sidebar to match Q3–Q9 exactly."
        )

    ops = compute_operations_metrics(
        filtered_delivered,
        ds.stores,
        ds.cost_sheet,
        selected_cities,
        eff_start,
        eff_end,
    )

    # KPI Grid (2 rows × 3 cards)
    r1c1, r1c2, r1c3 = st.columns(3)
    with r1c1:
        total_ops = ops["n_night"] + ops["n_day"]
        night_share = (ops["n_night"] / total_ops * 100.0) if total_ops else 0.0
        render_kpi(
            "Night vs Day Orders",
            f"{fmt_int(ops['n_night'])}  /  {fmt_int(ops['n_day'])}",
            f"Night share: <b>{night_share:.2f}%</b> of filtered delivered orders",
            accent="purple",
        )
    with r1c2:
        aov_diff = ops["night_aov"] - ops["day_aov"]
        badge_cls = "badge-pos" if aov_diff >= 0 else "badge-neg"
        render_kpi(
            "Night vs Day Avg GMV (AOV)",
            f"{fmt_inr(ops['night_aov'], 2)}  /  {fmt_inr(ops['day_aov'], 2)}",
            f"<span class='{badge_cls}'>{aov_diff:+.2f} ₹</span> Night vs Day basket",
            accent="cyan",
        )
    with r1c3:
        ot_diff = ops["night_ontime"] - ops["day_ontime"]
        badge_cls = "badge-pos" if ot_diff >= 0 else "badge-neg"
        render_kpi(
            "Night vs Day On-Time %",
            f"{ops['night_ontime']:.2f}%  /  {ops['day_ontime']:.2f}%",
            f"<span class='{badge_cls}'>{ot_diff:+.2f} pp</span>  •  Avg {ops['night_avg_del']:.1f} vs {ops['day_avg_del']:.1f} min",
            accent="green",
        )

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    r2c1, r2c2, r2c3 = st.columns(3)
    with r2c1:
        cm_n_str = fmt_inr(ops["night_cm_per_order"], 2) if ops["night_cm_per_order"] is not None else "N/A"
        cm_d_str = fmt_inr(ops["day_cm_per_order"], 2) if ops["day_cm_per_order"] is not None else "N/A"
        render_kpi(
            "Contribution Margin / Order",
            f"{cm_n_str}  /  {cm_d_str}",
            f"Night incl. <b>{fmt_inr_compact(ops['total_night_store_cost'])}</b> fixed store cost ({ops['num_launch_nights']} nights)",
            accent="rose" if (ops["night_cm_per_order"] or 0) < 0 else "green",
        )
    with r2c2:
        render_kpi(
            "Night Repeat Customer Rate",
            f"{ops['night_repeat_rate']:.2f}%",
            f"<b>{fmt_int(ops['repeat_customers'])}</b> of {fmt_int(ops['night_customers'])} night users placed 2+ orders",
            accent="amber",
        )
    with r2c3:
        rf_diff = ops["night_refund_rate"] - ops["day_refund_rate"]
        badge_cls = "badge-neg" if rf_diff > 0 else "badge-pos"
        render_kpi(
            "Refund Rate (Night vs Day)",
            f"{ops['night_refund_rate']:.2f}%  /  {ops['day_refund_rate']:.2f}%",
            f"<span class='{badge_cls}'>{rf_diff:+.2f} pp</span>  •  Ref GMV: {fmt_inr_compact(ops['night_refunded_gmv'])} night",
            accent="rose",
        )

    # Row 1: Day vs Night Comparative Charts
    st.markdown('<div class="section-title">Day vs Night Operational Comparison</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)

    with c1:
        fig_aov = go.Figure(
            go.Bar(
                x=["Day", "Night"],
                y=[ops["day_aov"], ops["night_aov"]],
                marker_color=[BAND_COLORS["Day"], BAND_COLORS["Night"]],
                text=[fmt_inr(ops["day_aov"], 2), fmt_inr(ops["night_aov"], 2)],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Avg GMV: ₹%{y:,.2f}<extra></extra>",
            )
        )
        style_fig(fig_aov, title="Average Order Value (GMV)", height=330, y_title="₹ per Order", show_legend=False)
        fig_aov.update_yaxes(range=[0, max(ops["day_aov"], ops["night_aov"], 1) * 1.24])
        st.plotly_chart(fig_aov, width="stretch")

    with c2:
        fig_ot = go.Figure(
            go.Bar(
                x=["Day", "Night"],
                y=[ops["day_ontime"], ops["night_ontime"]],
                marker_color=[BAND_COLORS["Day"], BAND_COLORS["Night"]],
                text=[f"{ops['day_ontime']:.2f}%", f"{ops['night_ontime']:.2f}%"],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>On-Time: %{y:.2f}%<extra></extra>",
            )
        )
        style_fig(fig_ot, title="On-Time Delivery Rate (%)", height=330, y_title="% Delivered ≤ Promised", show_legend=False)
        fig_ot.update_yaxes(range=[0, 108])
        st.plotly_chart(fig_ot, width="stretch")

    with c3:
        fig_ref = go.Figure(
            go.Bar(
                x=["Day", "Night"],
                y=[ops["day_refund_rate"], ops["night_refund_rate"]],
                marker_color=[COLORS["cyan"], COLORS["rose"]],
                text=[f"{ops['day_refund_rate']:.2f}%", f"{ops['night_refund_rate']:.2f}%"],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Refund Rate: %{y:.2f}%<extra></extra>",
            )
        )
        style_fig(fig_ref, title="Refund Rate Comparison (% GMV)", height=330, y_title="Refunded GMV %", show_legend=False)
        fig_ref.update_yaxes(range=[0, max(ops["day_refund_rate"], ops["night_refund_rate"], 1) * 1.32])
        st.plotly_chart(fig_ref, width="stretch")

    # Row 2: City-wise Night Orders & Night Contribution Margin
    st.markdown('<div class="section-title">City-wise Night Volume & Contribution Margin</div>', unsafe_allow_html=True)
    cn_df = ops["city_night_df"].copy()
    left_m, right_m = st.columns(2)

    with left_m:
        cn_orders = cn_df.sort_values("night_orders", ascending=False)
        fig_cno = go.Figure(
            go.Bar(
                x=cn_orders["city"],
                y=cn_orders["night_orders"],
                marker_color=[CITY_COLORS.get(c, COLORS["purple"]) for c in cn_orders["city"]],
                text=[f"{int(v):,}" for v in cn_orders["night_orders"]],
                textposition="outside",
                hovertemplate="<b>%{x}</b><br>Night Orders: %{y:,}<extra></extra>",
            )
        )
        style_fig(fig_cno, title="City-wise Night Orders", height=360, x_title="City", y_title="Night Orders", show_legend=False)
        fig_cno.update_yaxes(range=[0, max(cn_orders["night_orders"].max(), 1) * 1.2])
        st.plotly_chart(fig_cno, width="stretch")

    with right_m:
        cn_cm = cn_df.dropna(subset=["margin_per_order"]).sort_values("margin_per_order", ascending=True)
        if len(cn_cm):
            bar_cols = [COLORS["emerald"] if v >= 0 else COLORS["rose"] for v in cn_cm["margin_per_order"]]
            fig_cm = go.Figure(
                go.Bar(
                    y=cn_cm["city"],
                    x=cn_cm["margin_per_order"],
                    orientation="h",
                    marker_color=bar_cols,
                    text=[fmt_inr(v, 2) for v in cn_cm["margin_per_order"]],
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>Night CM / Order: ₹%{x:,.2f}<extra></extra>",
                )
            )
            fig_cm.add_vline(x=0, line_color="#F8FAFC", line_width=1.4, line_dash="dash")
            min_v = float(cn_cm["margin_per_order"].min())
            max_v = float(cn_cm["margin_per_order"].max())
            pad = max(abs(min_v), abs(max_v), 10) * 0.35
            fig_cm.update_xaxes(range=[min(min_v - pad, -10), max(max_v + pad, 12)])
            style_fig(
                fig_cm,
                title="City-wise Night Contribution Margin / Order (₹)",
                height=360,
                x_title="Contribution Margin per Night Order (₹)",
                show_legend=False,
            )
            st.plotly_chart(fig_cm, width="stretch")
        else:
            chart_empty_notice("No night orders in the current selection to compute contribution margin per order.")

    # Row 3: Unit Economics Waterfall & City Night Refund/Table
    st.markdown('<div class="section-title">Night Unit Economics Breakdown (Per Order)</div>', unsafe_allow_html=True)
    wf_col, tbl_col = st.columns([1.2, 1])

    with wf_col:
        ue = ops["night_unit_econ"]
        if ue:
            gross_margin_inr = (ue["avg_gmv"] - ue["avg_discount"]) * ds.cost_sheet["gross_margin_on_goods"]
            wf_labels = [
                "Gross Margin<br>(22% Net Sales)",
                "Delivery Fee<br>Revenue",
                "Rider Cost<br>(Night)",
                "Packaging<br>Cost",
                "Fixed Night<br>Store Cost",
                "Net CM /<br>Night Order",
            ]
            wf_values = [
                gross_margin_inr,
                ue["avg_delivery_fee"],
                -ue["avg_rider_cost"],
                -ue["avg_packaging_cost"],
                -ue["avg_fixed_store_cost"],
                ue["avg_net_contribution"],
            ]
            fig_wf = go.Figure(
                go.Waterfall(
                    orientation="v",
                    measure=["relative", "relative", "relative", "relative", "relative", "total"],
                    x=wf_labels,
                    y=wf_values,
                    text=[fmt_inr(v, 1) for v in wf_values],
                    textposition="outside",
                    connector=dict(line=dict(color="rgba(148,163,184,0.45)", width=1.2)),
                    increasing=dict(marker=dict(color=COLORS["emerald"])),
                    decreasing=dict(marker=dict(color=COLORS["rose"])),
                    totals=dict(marker=dict(color=COLORS["purple"] if ue["avg_net_contribution"] >= 0 else "#E11D48")),
                    hovertemplate="<b>%{x}</b><br>₹%{y:,.2f} / order<extra></extra>",
                )
            )
            style_fig(fig_wf, title="Night Order Contribution Margin Bridge (₹ / Order)", height=370, y_title="₹ per Night Order", show_legend=False)
            st.plotly_chart(fig_wf, width="stretch")
        else:
            chart_empty_notice("Select Night band with orders since launch to inspect the unit economics waterfall.")

    with tbl_col:
        st.markdown("<div style='height: 6px;'></div>", unsafe_allow_html=True)
        disp_cn = cn_df[
            ["city", "night_orders", "variable_contribution", "fixed_store_cost", "total_contribution", "margin_per_order", "on_time_pct", "refund_rate_pct"]
        ].copy()
        disp_cn.columns = [
            "City", "Orders", "Var. Contrib (₹)", "Store Cost (₹)",
            "Net Contrib (₹)", "CM/Order (₹)", "On-Time %", "Refund %"
        ]
        st.dataframe(
            disp_cn.style.format(
                {
                    "Orders": "{:,.0f}",
                    "Var. Contrib (₹)": "₹{:,.0f}",
                    "Store Cost (₹)": "₹{:,.0f}",
                    "Net Contrib (₹)": "₹{:,.0f}",
                    "CM/Order (₹)": lambda v: "N/A" if pd.isna(v) else f"₹{v:,.2f}",
                    "On-Time %": "{:.1f}%",
                    "Refund %": "{:.2f}%",
                }
            ),
            width="stretch",
            hide_index=True,
            height=290,
        )
        st.download_button(
            "⬇ Download City Night Profitability CSV",
            data=disp_cn.to_csv(index=False).encode("utf-8"),
            file_name="zippto_city_night_profitability.csv",
            mime="text/csv",
        )

    # Row 4: Hourly Delivery Performance (0-23 IST)
    st.markdown('<div class="section-title">Hourly Delivery Performance (00:00 – 23:59 IST)</div>', unsafe_allow_html=True)
    hr_df = ops["hourly_df"]
    if len(hr_df):
        fig_hr = make_subplots(specs=[[{"secondary_y": True}]])
        bar_colors = [BAND_COLORS["Night"] if b == "Night" else "#38BDF8" for b in hr_df["hour_band"]]
        fig_hr.add_trace(
            go.Bar(
                x=hr_df["hour"],
                y=hr_df["orders"],
                name="Orders",
                marker_color=bar_colors,
                opacity=0.88,
                hovertemplate="<b>Hour %{x}:00 IST</b><br>Orders: %{y:,}<extra></extra>",
            ),
            secondary_y=False,
        )
        fig_hr.add_trace(
            go.Scatter(
                x=hr_df["hour"],
                y=hr_df["on_time_pct"],
                name="On-Time %",
                mode="lines+markers",
                line=dict(color=COLORS["emerald"], width=2.8),
                marker=dict(size=7, color=COLORS["emerald"]),
                hovertemplate="<b>Hour %{x}:00 IST</b><br>On-Time: %{y:.2f}%<extra></extra>",
            ),
            secondary_y=True,
        )
        fig_hr.add_vrect(
            x0=-0.5, x1=3.5,
            fillcolor="rgba(168, 85, 247, 0.14)",
            line_width=0,
            annotation_text="Night Window",
            annotation_position="top left",
            annotation_font=dict(color="#E9D5FF", size=11),
        )
        style_fig(fig_hr, title="Hourly Order Volume & On-Time Delivery % (IST)", height=400, x_title="Hour of Day (IST)")
        fig_hr.update_xaxes(tickmode="linear", tick0=0, dtick=1)
        fig_hr.update_yaxes(title_text="Delivered Orders", secondary_y=False)
        fig_hr.update_yaxes(title_text="On-Time Delivery %", range=[0, 105], secondary_y=True, showgrid=False)
        st.plotly_chart(fig_hr, width="stretch")

        # Secondary hourly rider cost vs variable contribution
        fig_hc = go.Figure()
        fig_hc.add_trace(
            go.Scatter(
                x=hr_df["hour"],
                y=hr_df["avg_var_contrib"],
                name="Avg Var. Contribution (₹)",
                mode="lines+markers",
                line=dict(color=COLORS["cyan"], width=2.6),
                hovertemplate="<b>Hour %{x}:00 IST</b><br>Var. Contrib: ₹%{y:,.2f}<extra></extra>",
            )
        )
        fig_hc.add_trace(
            go.Bar(
                x=hr_df["hour"],
                y=hr_df["avg_rider_cost"],
                name="Rider Cost / Order (₹)",
                marker_color="rgba(244, 63, 94, 0.55)",
                hovertemplate="<b>Hour %{x}:00 IST</b><br>Rider Cost: ₹%{y:,.2f}<extra></extra>",
            )
        )
        fig_hc.add_vrect(x0=-0.5, x1=3.5, fillcolor="rgba(168, 85, 247, 0.11)", line_width=0)
        style_fig(fig_hc, title="Hourly Rider Cost vs Variable Contribution per Order (₹)", height=330, x_title="Hour of Day (IST)", y_title="₹ per Order")
        fig_hc.update_xaxes(tickmode="linear", tick0=0, dtick=1)
        st.plotly_chart(fig_hc, width="stretch")
    else:
        chart_empty_notice()

    # Dynamic insight callout
    valid_cn = cn_df.dropna(subset=["margin_per_order"])
    if len(valid_cn):
        worst = valid_cn.iloc[0]
        best = valid_cn.iloc[-1]
        st.markdown(
            f"""
            <div class="insight-card insight-card-warn">
                <b>Profitability Insight:</b> While night delivery achieves stronger SLA performance
                (<b>{ops['night_ontime']:.2f}%</b> on-time vs {ops['day_ontime']:.2f}% day) and high retention
                (<b>{ops['night_repeat_rate']:.2f}%</b> repeat rate), fixed night store overhead
                (₹2,300/store/night) and higher rider payouts (₹58/order) push <b>{worst['city']}</b> to the lowest
                margin at <b>{fmt_inr(worst['margin_per_order'], 2)}/order</b> ({fmt_int(worst['night_orders'])} orders),
                whereas <b>{best['city']}</b> is closest to break-even at
                <b>{fmt_inr(best['margin_per_order'], 2)}/order</b> ({fmt_int(best['night_orders'])} orders).
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# PAGE 3: FREE DELIVERY EXPERIMENT
# ---------------------------------------------------------------------------
elif page == "Free Delivery Experiment":
    render_hero(
        eyebrow="Page 3 of 3  •  A/B Experimentation",
        title="Free Delivery Experiment (Night Orders)",
        subtitle="Randomized controlled test evaluating Free Delivery vs Control on night order frequency, user conversion, variable contribution, and week-over-week lift decay since Sep 28, 2026.",
        scope_text=f"📅 Launch Window: {max(eff_start, LAUNCH_DATE).strftime('%b %d, %Y')} – {eff_end.strftime('%b %d, %Y')}  •  🏙️ {len(selected_cities)} Cities  •  🧪 {', '.join('Free Delivery' if g == 'free_delivery' else 'Control' for g in selected_groups)}",
    )

    if eff_end < LAUNCH_DATE:
        st.warning(f"No experiment data exists before launch ({LAUNCH_DATE}). Please adjust the Date Range filter.")
        st.stop()

    exp_start = max(eff_start, LAUNCH_DATE)
    exp = compute_experiment_metrics(
        ds.delivered_orders,
        ds.experiment,
        selected_cities,
        exp_start,
        eff_end,
        selected_groups,
    )

    gs = exp["group_summary"]
    gs_map = gs.set_index("experiment_group").to_dict("index") if len(gs) else {}
    free_m = gs_map.get("free_delivery")
    ctrl_m = gs_map.get("control")

    # KPI Row (5 cards)
    e1, e2, e3, e4, e5 = st.columns(5)
    with e1:
        sub_txt = (
            f"Free: <b>{fmt_int(free_m['assigned_users'])}</b>  •  Ctrl: <b>{fmt_int(ctrl_m['assigned_users'])}</b>"
            if free_m and ctrl_m else f"Selected groups: {len(gs)}"
        )
        render_kpi("Assigned Users", fmt_int(exp["total_assigned"]), sub_txt, accent="purple")

    with e2:
        if free_m and ctrl_m:
            val_str = f"{free_m['night_orders_per_user']:.4f} vs {ctrl_m['night_orders_per_user']:.4f}"
            sub_str = f"Orders: {fmt_int(free_m['total_night_orders'])} vs {fmt_int(ctrl_m['total_night_orders'])}"
        elif free_m:
            val_str = f"{free_m['night_orders_per_user']:.4f}"
            sub_str = f"Free Delivery • {fmt_int(free_m['total_night_orders'])} orders"
        elif ctrl_m:
            val_str = f"{ctrl_m['night_orders_per_user']:.4f}"
            sub_str = f"Control • {fmt_int(ctrl_m['total_night_orders'])} orders"
        else:
            val_str, sub_str = "N/A", "No data"
        render_kpi("Night Orders / User", val_str, sub_str, accent="cyan")

    with e3:
        if exp["lift_pct"] is not None:
            sig_tag = "badge-pos" if (exp["p_value"] is not None and exp["p_value"] < 0.05) else "badge-info"
            p_str = "< 0.0001" if (exp["p_value"] is not None and exp["p_value"] < 0.0001) else (f"{exp['p_value']:.4f}" if exp["p_value"] is not None else "N/A")
            render_kpi(
                "Relative Order Lift",
                f"{exp['lift_pct']:+.2f}%",
                f"<span class='{sig_tag}'>p {p_str}</span>  •  t = {exp['t_stat']:.2f}" if exp["t_stat"] is not None else "",
                accent="green" if exp["lift_pct"] > 0 else "rose",
            )
        else:
            render_kpi("Relative Order Lift", "N/A", "Select both groups to compute lift", accent="amber")

    with e4:
        if free_m and ctrl_m:
            conv_str = f"{free_m['conversion_rate_pct']:.2f}% vs {ctrl_m['conversion_rate_pct']:.2f}%"
            sub_str = f"Diff: <b>{exp['conv_lift_pp']:+.2f} pp</b> conversion"
        elif free_m:
            conv_str, sub_str = f"{free_m['conversion_rate_pct']:.2f}%", "Free Delivery group"
        elif ctrl_m:
            conv_str, sub_str = f"{ctrl_m['conversion_rate_pct']:.2f}%", "Control group"
        else:
            conv_str, sub_str = "N/A", ""
        render_kpi("Night Conversion Rate", conv_str, sub_str, accent="amber")

    with e5:
        if free_m and ctrl_m and not pd.isna(free_m.get("avg_var_contribution")) and not pd.isna(ctrl_m.get("avg_var_contribution")):
            diff_cm = free_m["avg_var_contribution"] - ctrl_m["avg_var_contribution"]
            render_kpi(
                "Avg Var. Contrib / Order",
                f"{fmt_inr(free_m['avg_var_contribution'], 2)} vs {fmt_inr(ctrl_m['avg_var_contribution'], 2)}",
                f"<span class='badge-neg'>{diff_cm:+.2f} ₹</span>/order before store cost",
                accent="rose",
            )
        elif free_m and not pd.isna(free_m.get("avg_var_contribution")):
            render_kpi("Avg Var. Contrib / Order", fmt_inr(free_m["avg_var_contribution"], 2), "Free Delivery (before store cost)", accent="rose")
        elif ctrl_m and not pd.isna(ctrl_m.get("avg_var_contribution")):
            render_kpi("Avg Var. Contrib / Order", fmt_inr(ctrl_m["avg_var_contribution"], 2), "Control (before store cost)", accent="green")
        else:
            render_kpi("Avg Var. Contrib / Order", "N/A", "No night orders", accent="slate")

    # Statistical note banner
    if exp["ci_low"] is not None and exp["ci_high"] is not None:
        st.markdown(
            f"""
            <div class="insight-card">
                <b>Statistical Validation (Welch's Test):</b> Treatment increases night orders per user by
                <b>{exp['diff_opu']:+.4f}</b> (<b>{exp['lift_pct']:+.2f}%</b> lift) with a 95% confidence interval of
                <b>[{exp['ci_low']:.4f}, {exp['ci_high']:.4f}]</b> (t = <b>{exp['t_stat']:.4f}</b>,
                p = <b>{'< 0.0001' if exp['p_value'] < 0.0001 else f"{exp['p_value']:.5f}"}</b>).
                <i>Note: Experiment scope evaluates delivered night orders since launch; Day/Night &amp; Order Status filters apply to Pages 1–2.</i>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Row 1: Weekly Experiment Performance (the headline novelty-decay story!)
    st.markdown('<div class="section-title">Weekly Experiment Performance & Novelty Decay</div>', unsafe_allow_html=True)
    wk_exp = exp["weekly"]
    wk_lift = exp["weekly_lift"]

    col_w1, col_w2 = st.columns([1.35, 1])
    with col_w1:
        if len(wk_exp):
            fig_wexp = go.Figure()
            for grp in ["free_delivery", "control"]:
                sub = wk_exp[wk_exp["experiment_group"] == grp]
                if len(sub):
                    label = "Free Delivery" if grp == "free_delivery" else "Control"
                    fig_wexp.add_trace(
                        go.Scatter(
                            x=sub["week_label"],
                            y=sub["orders_per_user"],
                            mode="lines+markers",
                            name=label,
                            line=dict(color=GROUP_COLORS[grp], width=3),
                            marker=dict(size=8, color=GROUP_COLORS[grp]),
                            hovertemplate="<b>%{x}</b><br>" + label + ": %{y:.4f} orders/user<extra></extra>",
                        )
                    )
            style_fig(
                fig_wexp,
                title="Weekly Night Orders per Assigned User",
                height=380,
                x_title="Experiment Week (IST)",
                y_title="Night Orders per User",
            )
            fig_wexp.update_xaxes(tickangle=-25)
            st.plotly_chart(fig_wexp, width="stretch")
        else:
            chart_empty_notice()

    with col_w2:
        if len(wk_lift):
            colors_lift = [COLORS["emerald"] if v >= 0 else COLORS["rose"] for v in wk_lift["weekly_lift_pct"]]
            fig_wlift = go.Figure(
                go.Bar(
                    x=wk_lift["week_label"],
                    y=wk_lift["weekly_lift_pct"],
                    marker_color=colors_lift,
                    text=[f"{v:+.1f}%" for v in wk_lift["weekly_lift_pct"]],
                    textposition="outside",
                    hovertemplate="<b>%{x}</b><br>Weekly Lift: %{y:+.2f}%<extra></extra>",
                )
            )
            fig_wlift.add_hline(y=0, line_color="#F8FAFC", line_width=1.2, line_dash="dash")
            style_fig(
                fig_wlift,
                title="Weekly Lift % (Free Delivery vs Control)",
                height=380,
                x_title="Experiment Week (IST)",
                y_title="% Lift",
                show_legend=False,
            )
            fig_wlift.update_xaxes(tickangle=-25)
            max_l = max(float(wk_lift["weekly_lift_pct"].max()), 5)
            min_l = min(float(wk_lift["weekly_lift_pct"].min()), -3)
            fig_wlift.update_yaxes(range=[min_l - 6, max_l + 8])
            st.plotly_chart(fig_wlift, width="stretch")
        else:
            chart_empty_notice("Select both Free Delivery and Control groups to view weekly lift %.")

    # Row 2: Head-to-head comparison charts
    st.markdown('<div class="section-title">Group Comparison Charts</div>', unsafe_allow_html=True)
    if len(gs):
        gs_plot = gs.copy()
        gs_plot["label"] = gs_plot["experiment_group"].map(
            {"free_delivery": "Free Delivery", "control": "Control"}
        )
        bar_cols = [GROUP_COLORS[g] for g in gs_plot["experiment_group"]]

        g1, g2, g3, g4 = st.columns(4)
        with g1:
            f1 = go.Figure(go.Bar(
                x=gs_plot["label"], y=gs_plot["night_orders_per_user"],
                marker_color=bar_cols,
                text=[f"{v:.4f}" for v in gs_plot["night_orders_per_user"]],
                textposition="outside",
            ))
            style_fig(f1, title="Orders / Assigned User", height=300, show_legend=False)
            f1.update_yaxes(range=[0, max(gs_plot["night_orders_per_user"].max(), 0.1) * 1.28])
            st.plotly_chart(f1, width="stretch")

        with g2:
            f2 = go.Figure(go.Bar(
                x=gs_plot["label"], y=gs_plot["conversion_rate_pct"],
                marker_color=bar_cols,
                text=[f"{v:.2f}%" for v in gs_plot["conversion_rate_pct"]],
                textposition="outside",
            ))
            style_fig(f2, title="Conversion Rate (%)", height=300, show_legend=False)
            f2.update_yaxes(range=[0, max(gs_plot["conversion_rate_pct"].max(), 1) * 1.28])
            st.plotly_chart(f2, width="stretch")

        with g3:
            f3 = go.Figure(go.Bar(
                x=gs_plot["label"], y=gs_plot["avg_aov"].fillna(0),
                marker_color=bar_cols,
                text=[fmt_inr(v, 2) for v in gs_plot["avg_aov"].fillna(0)],
                textposition="outside",
            ))
            style_fig(f3, title="Avg Night AOV (₹)", height=300, show_legend=False)
            f3.update_yaxes(range=[0, max(gs_plot["avg_aov"].fillna(0).max(), 1) * 1.25])
            st.plotly_chart(f3, width="stretch")

        with g4:
            f4 = go.Figure(go.Bar(
                x=gs_plot["label"], y=gs_plot["avg_var_contribution"].fillna(0),
                marker_color=bar_cols,
                text=[fmt_inr(v, 2) for v in gs_plot["avg_var_contribution"].fillna(0)],
                textposition="outside",
            ))
            style_fig(f4, title="Var. Contribution / Order (₹)", height=300, show_legend=False)
            f4.update_yaxes(range=[0, max(gs_plot["avg_var_contribution"].fillna(0).max(), 1) * 1.28])
            st.plotly_chart(f4, width="stretch")

    # Row 3: City-wise Experiment Breakdown & Weekly Table
    st.markdown('<div class="section-title">City-level Experiment Breakdown & Balance Check</div>', unsafe_allow_html=True)
    ce_left, ce_right = st.columns([1.25, 1])

    with ce_left:
        ce_df = exp["city_exp"]
        if len(ce_df):
            fig_ce = go.Figure()
            for grp in ["free_delivery", "control"]:
                sub = ce_df[ce_df["experiment_group"] == grp].sort_values("city")
                if len(sub):
                    label = "Free Delivery" if grp == "free_delivery" else "Control"
                    fig_ce.add_trace(
                        go.Bar(
                            x=sub["city"],
                            y=sub["orders_per_user"],
                            name=label,
                            marker_color=GROUP_COLORS[grp],
                            text=[f"{v:.3f}" for v in sub["orders_per_user"]],
                            textposition="outside",
                        )
                    )
            fig_ce.update_layout(barmode="group")
            style_fig(fig_ce, title="Night Orders per User by City & Group", height=340, x_title="City", y_title="Orders / User")
            fig_ce.update_yaxes(range=[0, max(ce_df["orders_per_user"].max(), 0.1) * 1.28])
            st.plotly_chart(fig_ce, width="stretch")

    with ce_right:
        bal = exp["balance_ct"]
        if len(bal):
            bal_disp = bal.copy()
            bal_disp.columns = [
                "Control (%)" if c == "control" else "Free Delivery (%)" for c in bal_disp.columns
            ]
            bal_disp = bal_disp.reset_index().rename(columns={"city": "City"})
            st.markdown("<p style='font-size:0.92rem;font-weight:700;color:#F1F5F9;margin:8px 0 8px 0;'>Randomization Balance by City (%)</p>", unsafe_allow_html=True)
            st.dataframe(
                bal_disp.style.format({c: "{:.2f}%" for c in bal_disp.columns if c != "City"}),
                width="stretch",
                hide_index=True,
            )
            st.caption("Balanced city shares confirm clean user-level randomization with no geographic bias.")

    # Business recommendation callout computed from actual weekly decay
    if len(wk_lift) >= 2:
        w1 = wk_lift.iloc[0]
        wl = wk_lift.iloc[-1]
        st.markdown(
            f"""
            <div class="insight-card insight-card-warn">
                <b>Experiment Recommendation (Do Not Roll Out Permanently):</b>
                Overall lift of <b>{exp['lift_pct']:+.2f}%</b> looks statistically significant, but
                weekly decomposition reveals a sharp <b>novelty decay</b>: lift dropped from
                <b>{w1['weekly_lift_pct']:+.1f}%</b> ({w1['week_label']}) down to
                <b>{wl['weekly_lift_pct']:+.1f}%</b> ({wl['week_label']}), while Free Delivery reduced
                variable contribution from <b>{fmt_inr(ctrl_m['avg_var_contribution'], 2)}</b> to
                <b>{fmt_inr(free_m['avg_var_contribution'], 2)}</b> per night order.
                Consider targeted, time-boxed promos in high-density cities instead of blanket free delivery.
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Weekly data table & download
    if len(wk_exp):
        st.markdown('<div class="section-title">Weekly Experiment Summary Table</div>', unsafe_allow_html=True)
        wk_disp = wk_exp[
            ["week_label", "experiment_group", "assigned_users", "night_orders", "orders_per_user", "avg_delivery_fee", "avg_var_contribution", "total_gmv"]
        ].copy()
        wk_disp["experiment_group"] = wk_disp["experiment_group"].map({"free_delivery": "Free Delivery", "control": "Control"})
        wk_disp.columns = [
            "Week", "Group", "Assigned Users", "Night Orders",
            "Orders / User", "Avg Delivery Fee (₹)", "Avg Var. Contrib (₹)", "Total GMV (₹)"
        ]
        st.dataframe(
            wk_disp.style.format(
                {
                    "Assigned Users": "{:,.0f}",
                    "Night Orders": "{:,.0f}",
                    "Orders / User": "{:.4f}",
                    "Avg Delivery Fee (₹)": "₹{:,.2f}",
                    "Avg Var. Contrib (₹)": "₹{:,.2f}",
                    "Total GMV (₹)": "₹{:,.2f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "⬇ Download Weekly Experiment CSV",
            data=wk_disp.to_csv(index=False).encode("utf-8"),
            file_name="zippto_experiment_weekly.csv",
            mime="text/csv",
        )

# Footer
st.markdown(
    """
    <hr style="border-color: rgba(139, 92, 246, 0.2); margin-top: 2rem;">
    <div style="text-align:center; color:#64748B; font-size:0.78rem;">
        Zippto Night Owl Analytics Dashboard  •  Built with Python, Streamlit, Plotly, Pandas &amp; NumPy  •  All figures computed live from cleaned v1.1 dataset
    </div>
    """,
    unsafe_allow_html=True,
)
