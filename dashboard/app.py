"""DemandSense Streamlit dashboard.

Run the FastAPI service first, then start this app:
    python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
    streamlit run dashboard/app.py --server.port 8501
"""

from __future__ import annotations

import html
import io
import os
import textwrap
import time
from datetime import datetime
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from plotly.subplots import make_subplots

API_URL = os.getenv("DEMANDSENSE_API_URL", "http://127.0.0.1:8000").rstrip("/")
PAGES = ["Stockout Alerts", "Forecast Explorer", "Upload & Retrain", "Model Performance"]
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALERT_HORIZON = 14
PAGE_SIZE = 5

COLORS = {
    "ink": "#0B1F2A",
    "navy": "#17384A",
    "green": "#10B981",
    "green_dark": "#0B7A55",
    "red": "#9A3412",
    "amber": "#C2410C",
    "muted": "#607A8E",
    "grid": "#EEF4F6",
    "border": "#D5E2E8",
}
PLOTLY_FONT = "DM Sans, Segoe UI, sans-serif"
STATUS_SHORT = {"critical": "Critical", "low": "Low stock", "healthy": "Healthy"}
STATUS_TONE = {"critical": "red", "low": "amber", "healthy": "green"}

st.set_page_config(
    page_title="DemandSense | Retail Demand Forecasting",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="auto",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');

/* Colour palette: only three base colours.
   Primary: Emerald #10B981  |  Secondary: Navy #0B1F2A  |  Third: Orange #F97316
   Every other value is a tint, shade or alpha of these three, plus white and black. */
:root {
  --primary: #10B981;
  --secondary: #0B1F2A;
  --third: #F97316;
  --ink: #0B1F2A;
  --muted: #607A8E;
  --border: #D5E2E8;
  --green: #10B981;
}
html, body, [class*="css"], .stApp {
  font-family: 'DM Sans', 'Segoe UI', sans-serif;
  color: var(--ink);
}
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
  background: #F4F8FA;
}
header[data-testid="stHeader"] { background: transparent; height: 0; }
[data-testid="stToolbar"], #MainMenu, footer { display: none !important; }
.block-container {
  padding: 1.7rem 2.2rem 3.2rem 2.2rem !important;
  max-width: 1480px !important;
}
h1, h2, h3, h4 { font-family: 'Manrope', 'Segoe UI', sans-serif !important; color: var(--ink); }

/* Sidebar */
[data-testid="stSidebar"] {
  background: #0B1F2A !important;
  border-right: none !important;
}
[data-testid="stSidebar"] > div:first-child,
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  background: #0B1F2A !important;
}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
  padding: 1.35rem 1.05rem 1.2rem 1.05rem;
}
[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button,
[data-testid="stSidebar"] [data-testid="stSidebarCollapsedControl"] button {
  color: #94ABB9 !important;
}
.side-brand { display: flex; align-items: center; gap: .75rem; padding: .1rem .35rem .2rem; }
.brand-mark {
  width: 40px; height: 40px; border-radius: 12px; flex: 0 0 40px;
  background: linear-gradient(145deg, #10B981 0%, #0B7A55 100%);
  color: #fff; font-family: 'Manrope', sans-serif; font-weight: 800; font-size: 1rem;
  display: flex; align-items: center; justify-content: center; letter-spacing: -.03em;
  box-shadow: 0 6px 16px rgba(16,185,129,.28);
}
.brand-name { font-family: 'Manrope', sans-serif; font-weight: 800; color: #fff; font-size: 1.17rem; line-height: 1.15; letter-spacing: -.02em; }
.brand-sub { color: #94ABB9; font-size: .74rem; margin-top: .14rem; letter-spacing: .01em; }
.side-label { color: #7A94A5; font-size: .66rem; font-weight: 700; letter-spacing: .16em; text-transform: uppercase; margin: 1.5rem .45rem .45rem; }
.side-rule { height: 1px; background: rgba(255,255,255,.08); margin: 1.35rem .2rem 0; }
[data-testid="stSidebar"] div[role="radiogroup"] { gap: .22rem; }
[data-testid="stSidebar"] div[role="radiogroup"] label {
  width: 100%; margin: 0; padding: .62rem .7rem; border-radius: 10px;
  transition: background .15s ease; cursor: pointer;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover { background: rgba(255,255,255,.055); }
[data-testid="stSidebar"] div[role="radiogroup"] label p {
  color: #B7C9D3 !important; font-size: .9rem !important; font-weight: 500 !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
  background: rgba(16,185,129,.17);
  box-shadow: inset 2px 0 0 #34D399;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
  color: #FFFFFF !important; font-weight: 700 !important;
}
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div { gap: 0 !important; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child { display: none !important; }
.side-status {
  display: flex; align-items: flex-start; gap: .6rem; margin: .3rem .45rem .9rem;
}
.status-dot {
  width: 8px; height: 8px; border-radius: 50%; margin-top: .3rem; flex: 0 0 8px;
  background: #34D399; box-shadow: 0 0 0 4px rgba(16,185,129,.14);
}
.status-dot.offline { background: #F97316; box-shadow: 0 0 0 4px rgba(249,115,22,.14); }
.side-status-title { color: #E4EDF0; font-size: .83rem; font-weight: 600; line-height: 1.25; }
.side-status-sub { color: #7A94A5; font-size: .72rem; margin-top: .16rem; word-break: break-all; }
.side-kv { display: flex; justify-content: space-between; gap: .7rem; padding: .4rem .45rem; font-size: .78rem; border-bottom: 1px solid rgba(255,255,255,.055); }
.side-kv span:first-child { color: #7A94A5; }
.side-kv span:last-child { color: #D5E2E8; font-weight: 600; text-align: right; }
.side-foot { color: #607A8E; font-size: .7rem; line-height: 1.55; margin: 1.2rem .45rem 0; }
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
  background: rgba(255,255,255,.055) !important; color: #D5E2E8 !important;
  border: 1px solid rgba(255,255,255,.11) !important; border-radius: 10px !important;
  font-weight: 600 !important; font-size: .82rem !important; min-height: 2.3rem;
}
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
  background: rgba(255,255,255,.1) !important; border-color: rgba(255,255,255,.2) !important;
}

/* Hero header */
.hero { display: flex; justify-content: space-between; align-items: flex-end; gap: 1.5rem; margin: .1rem 0 1.25rem; }
.hero-copy { min-width: 0; }
.eyebrow { text-transform: uppercase; letter-spacing: .13em; font-size: .69rem; font-weight: 700; color: #10B981; margin-bottom: .38rem; }
.hero h1 { font-size: 2.05rem; line-height: 1.13; font-weight: 800; letter-spacing: -.028em; margin: 0; color: #0B1F2A; }
.hero p { color: #607A8E; margin: .46rem 0 0; font-size: .94rem; line-height: 1.55; max-width: 760px; }
.hero-right { display: flex; align-items: center; gap: .55rem; flex-wrap: wrap; justify-content: flex-end; padding-bottom: .2rem; }
.date-chip {
  display: inline-flex; align-items: center; gap: .45rem; white-space: nowrap;
  background: #FFFFFF; border: 1px solid #D5E2E8; border-radius: 999px;
  padding: .42rem .78rem; font-size: .76rem; font-weight: 600; color: #2C4A5E;
  box-shadow: 0 1px 2px rgba(11,31,42,.03);
}
.date-chip i { width: 7px; height: 7px; border-radius: 50%; background: #10B981; display: inline-block; }

/* Metric cards */
.metric-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 1rem; margin: 1.1rem 0 1.35rem; }
.metric-grid.five { grid-template-columns: repeat(5, minmax(0, 1fr)); }
.metric-card {
  background: #FFFFFF; border: 1px solid #D5E2E8; border-radius: 16px; padding: 1.02rem 1.12rem 1rem;
  box-shadow: 0 1px 2px rgba(11,31,42,.035); min-width: 0;
}
.metric-label { display: flex; align-items: center; gap: .42rem; color: #607A8E; font-size: .75rem; font-weight: 600; letter-spacing: .015em; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.metric-label .dot { width: 7px; height: 7px; border-radius: 50%; background: #94ABB9; flex: 0 0 7px; }
.metric-value { font-family: 'Manrope', 'Segoe UI', sans-serif; font-size: 1.88rem; font-weight: 800; color: #0B1F2A; line-height: 1.12; margin: .42rem 0 .24rem; letter-spacing: -.03em; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.metric-grid.five .metric-value { font-size: 1.68rem; }
.metric-value small { font-family: 'DM Sans', sans-serif; font-size: .78rem; font-weight: 600; color: #607A8E; margin-left: .24rem; letter-spacing: 0; }
.metric-note { color: #607A8E; font-size: .755rem; line-height: 1.38; }
.tone-red .metric-label .dot { background: #C2410C; }
.tone-red .metric-value { color: #9A3412; }
.tone-amber .metric-label .dot { background: #FB923C; }
.tone-amber .metric-value { color: #C2410C; }
.tone-green .metric-label .dot { background: #10B981; }
.tone-green .metric-value { color: #065F46; }
.tone-blue .metric-label .dot { background: #F97316; }
.tone-neutral .metric-label .dot { background: #94ABB9; }

/* Section headers and small text */
.section-head { display: flex; justify-content: space-between; align-items: flex-end; gap: 1rem; margin: 1.5rem 0 .65rem; }
.section-title { font-family: 'Manrope', 'Segoe UI', sans-serif; font-weight: 700; font-size: 1.06rem; color: #0B1F2A; letter-spacing: -.01em; }
.section-sub { font-size: .82rem; color: #607A8E; margin-top: .18rem; line-height: 1.45; }
.table-meta { text-align: right; color: #607A8E; font-size: .79rem; padding-bottom: .1rem; }
.footnote { color: #7A94A5; font-size: .77rem; line-height: 1.55; margin-top: .55rem; }
.flash { border-radius: 12px; padding: .78rem 1rem; font-size: .87rem; font-weight: 500; margin-bottom: 1rem; border: 1px solid #A7F3D0; background: #ECFDF3; color: #065F46; }
.upload-result { background: #FFFFFF; border: 1px solid #D5E2E8; border-radius: 16px; padding: 1.08rem 1.15rem; margin-top: 1.25rem; box-shadow: 0 1px 2px rgba(11,31,42,.035); }
.mini-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .7rem; margin-top: .55rem; }
.mini-tile { background: #F4F8FA; border: 1px solid #E4EDF0; border-radius: 12px; padding: .72rem .8rem; min-width: 0; }
.mini-label { color: #607A8E; font-size: .7rem; font-weight: 600; letter-spacing: .03em; text-transform: uppercase; }
.mini-value { font-family: 'Manrope', 'Segoe UI', sans-serif; color: #0B1F2A; font-size: 1.05rem; font-weight: 800; margin: .24rem 0 .12rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.mini-note { color: #7A94A5; font-size: .72rem; line-height: 1.4; }
.check-list { display: flex; flex-direction: column; gap: .55rem; margin-top: .95rem; }
.check-row { display: flex; align-items: flex-start; gap: .55rem; color: #3A5668; font-size: .81rem; line-height: 1.55; }
.check-row b { color: #0B1F2A; font-weight: 600; }
.check-mark { flex: 0 0 18px; width: 18px; height: 18px; border-radius: 50%; background: #D1FAE5; color: #065F46; font-size: .68rem; font-weight: 800; display: inline-flex; align-items: center; justify-content: center; margin-top: .08rem; }
@media (max-width: 900px) { .mini-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); } }

/* Pills */
.pill { display: inline-flex; align-items: center; gap: .38rem; padding: .27rem .62rem; border-radius: 999px; font-size: .72rem; font-weight: 700; white-space: nowrap; letter-spacing: .01em; }
.pill::before { content: ''; width: 6px; height: 6px; border-radius: 50%; background: currentColor; display: inline-block; }
.pill.critical { color: #9A3412; background: #FFE4D1; }
.pill.low { color: #C2410C; background: #FFEDD5; }
.pill.healthy { color: #065F46; background: #D1FAE5; }

/* Alerts table */
.table-card { background: #FFFFFF; border: 1px solid #D5E2E8; border-radius: 16px; overflow: hidden; box-shadow: 0 1px 2px rgba(11,31,42,.035); margin-top: .55rem; }
.table-card.has-gap { margin-bottom: 1.35rem; }
table.ds-table { width: 100%; border-collapse: collapse; font-size: .87rem; }
.ds-table thead th { text-align: left; font-size: .67rem; letter-spacing: .085em; text-transform: uppercase; color: #607A8E; font-weight: 700; padding: .82rem .95rem; background: #F4F8FA; border: none; border-bottom: 1px solid #E4EDF0; white-space: nowrap; }
.ds-table tbody td { padding: .82rem .95rem; border: none; border-bottom: 1px solid #EEF4F6; vertical-align: middle; color: #17384A; }
.ds-table tbody tr:last-child td { border-bottom: none; }
.ds-table tbody tr:hover { background: #F4F8FA; }
.ds-table tbody tr.best-row { background: #ECFDF3; }
.ds-table .num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
.prod-name { font-weight: 600; color: #0B1F2A; font-size: .88rem; white-space: nowrap; }
.prod-sku { font-size: .69rem; color: #7A94A5; letter-spacing: .035em; margin-top: .12rem; font-weight: 600; white-space: nowrap; }
.cover-days { font-weight: 700; color: #0B1F2A; font-size: .85rem; white-space: nowrap; }
.cover-bar { height: 5px; border-radius: 99px; background: #E4EDF0; width: 86px; margin-top: .28rem; overflow: hidden; }
.cover-bar span { display: block; height: 100%; border-radius: 99px; }
.bar-critical { background: #C2410C; }
.bar-low { background: #FB923C; }
.bar-healthy { background: #10B981; }
.order-qty { font-weight: 700; color: #0B1F2A; }
.order-zero { color: #94ABB9; }
.best-tag { display: inline-block; margin-left: .35rem; padding: .14rem .42rem; border-radius: 99px; background: #D1FAE5; color: #065F46; font-size: .62rem; font-weight: 700; letter-spacing: .03em; text-transform: uppercase; vertical-align: middle; }
.model-desc { color: #7A94A5; font-size: .73rem; margin-top: .2rem; white-space: normal; max-width: 360px; line-height: 1.4; }
.table-note { color: #7A94A5; font-size: .76rem; line-height: 1.55; margin: .65rem .15rem 1.4rem; }

/* Plotly card */
[data-testid="stPlotlyChart"] {
  background: #FFFFFF; border: 1px solid #D5E2E8; border-radius: 16px;
  padding: .55rem .65rem .2rem .55rem; box-shadow: 0 1px 2px rgba(11,31,42,.035); margin-top: .45rem;
}

/* Bordered containers used as cards (Streamlit 1.50+ renders border on the block itself) */
[data-testid="stMain"] [data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlock"] .panel-title) > [data-testid="stVerticalBlock"] {
  background: #FFFFFF !important; border: 1px solid #D5E2E8 !important; border-radius: 16px !important;
  box-shadow: 0 1px 2px rgba(11,31,42,.035) !important; padding: 1.08rem 1.15rem !important;
}
.panel-title { font-family: 'Manrope', 'Segoe UI', sans-serif; font-weight: 700; font-size: 1rem; color: #0B1F2A; margin: 0 0 .28rem; letter-spacing: -.01em; }
.panel-sub { color: #607A8E; font-size: .8rem; line-height: 1.5; margin: 0 0 .8rem; }
.guidance-status { display: flex; align-items: center; gap: .55rem; flex-wrap: wrap; margin-bottom: .65rem; }
.order-headline { font-family: 'Manrope', 'Segoe UI', sans-serif; font-size: 1.28rem; font-weight: 800; color: #0B1F2A; letter-spacing: -.02em; line-height: 1.25; margin: .15rem 0 .35rem; }
.guidance-text { color: #3A5668; font-size: .86rem; line-height: 1.58; margin: 0 0 .65rem; }
.kv-row { display: flex; justify-content: space-between; gap: 1rem; padding: .5rem 0; border-top: 1px solid #EEF4F6; font-size: .82rem; }
.kv-row span:first-child { color: #607A8E; }
.kv-row span:last-child { color: #0B1F2A; font-weight: 600; text-align: right; font-variant-numeric: tabular-nums; }
.policy-row { display: flex; align-items: flex-start; gap: .6rem; padding: .55rem 0; border-top: 1px solid #EEF4F6; }
.policy-row:first-of-type { border-top: none; padding-top: .15rem; }
.policy-row .pill { flex: 0 0 auto; margin-top: .05rem; }
.policy-row p { margin: 0; color: #3A5668; font-size: .81rem; line-height: 1.5; }
.formula-box { margin-top: .7rem; padding: .72rem .82rem; background: #F4F8FA; border-radius: 10px; color: #3A5668; font-size: .76rem; line-height: 1.65; }
.formula-box b { color: #0B1F2A; font-weight: 600; }
.chip-row { display: flex; flex-wrap: wrap; gap: .4rem; margin-top: .25rem; }
.info-chip { display: inline-flex; align-items: center; background: #EEF4F6; color: #3A5668; border: 1px solid #E4EDF0; border-radius: 8px; padding: .26rem .52rem; font-size: .73rem; font-weight: 500; }

/* Widgets */
[data-testid="stWidgetLabel"] p, label p { font-size: .78rem !important; font-weight: 600 !important; color: #2C4A5E !important; }
[data-baseweb="select"] > div { border-radius: 10px !important; border-color: #D5E2E8 !important; background: #FFFFFF !important; min-height: 2.55rem; }
[data-testid="stNumberInput"] input { border-radius: 10px !important; }
[data-testid="stNumberInput"] button { border-color: #D5E2E8 !important; }
[data-testid="stFileUploaderDropzone"] { border-radius: 12px !important; border: 1.5px dashed #B7C9D3 !important; background: #F4F8FA !important; padding: 1rem .9rem !important; }
[data-testid="stFileUploaderDropzone"] button { border-radius: 9px !important; }
button[data-testid="stBaseButton-primary"] {
  background: #10B981 !important; color: #FFFFFF !important; border: 1px solid #10B981 !important;
  border-radius: 10px !important; font-weight: 700 !important; min-height: 2.55rem;
  box-shadow: 0 1px 2px rgba(16,185,129,.18);
}
button[data-testid="stBaseButton-primary"]:hover { background: #0B8F64 !important; border-color: #0B8F64 !important; }
button[data-testid="stBaseButton-secondary"] {
  background: #FFFFFF !important; color: #0B1F2A !important; border: 1px solid #D5E2E8 !important;
  border-radius: 10px !important; font-weight: 600 !important; min-height: 2.55rem;
}
button[data-testid="stBaseButton-secondary"]:hover { border-color: #10B981 !important; color: #0B7A55 !important; }
[data-testid="stSegmentedControl"] button { font-weight: 600 !important; font-size: .82rem !important; }
[data-testid="stAlert"] { border-radius: 12px !important; }

@media (max-width: 1180px) {
  .metric-grid.five { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
@media (max-width: 900px) {
  .metric-grid, .metric-grid.five { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .hero { flex-direction: column; align-items: flex-start; }
  .block-container { padding: 1.2rem 1rem 2.5rem 1rem !important; }
}
</style>
"""


# --------------------------------------------------------------------------- glass theme
GLASS_CSS = """
<style>
/* ======================= Animated glass theme ======================= */
@keyframes bgShift { 0% { background-position: 0% 50%; } 100% { background-position: 100% 50%; } }
@keyframes orbA { 0% { transform: translate3d(0,0,0) scale(1); } 100% { transform: translate3d(13vw, 9vh, 0) scale(1.16); } }
@keyframes orbB { 0% { transform: translate3d(0,0,0) scale(1.08); } 100% { transform: translate3d(-11vw, 12vh, 0) scale(.92); } }
@keyframes orbC { 0% { transform: translate3d(0,0,0) scale(1); } 100% { transform: translate3d(9vw, -12vh, 0) scale(1.2); } }
@keyframes orbD { 0% { transform: translate3d(0,0,0) scale(1); } 100% { transform: translate3d(-7vw, -8vh, 0) scale(1.25); } }
@keyframes gridDrift { from { transform: translate3d(0,0,0); } to { transform: translate3d(54px, 54px, 0); } }
@keyframes logoFloat { 0%,100% { transform: translateY(0) rotate(0); } 50% { transform: translateY(-3px) rotate(-2deg); } }
@keyframes logoShift { 0% { background-position: 0% 50%; } 100% { background-position: 100% 50%; } }
@keyframes logoGlow { 0%,100% { box-shadow: 0 6px 16px rgba(16,185,129,.30), 0 0 0 0 rgba(249,115,22,0); } 50% { box-shadow: 0 12px 28px rgba(249,115,22,.42), 0 0 0 5px rgba(110,231,183,.08); } }
@keyframes haloPulse { 0% { transform: scale(.88); opacity:.75; } 70%,100% { transform: scale(1.32); opacity:0; } }
@keyframes iconBob { 0%,100% { transform: translateY(0) rotate(0); } 50% { transform: translateY(-2px) rotate(-4deg); } }
@keyframes letterRise { 0% { opacity:0; transform: translateY(12px) rotateX(55deg) scale(.9); filter: blur(6px); } 100% { opacity:1; transform: none; filter: blur(0); } }
@keyframes nameShine { 0%,100% { background-position: 0% 50%; } 50% { background-position: 100% 50%; } }
@keyframes fadeUp { 0% { opacity:0; transform: translateY(12px); } 100% { opacity:1; transform: none; } }
@keyframes pageFromSidebar { 0% { opacity:0; transform: translateX(-34px) scale(.985); filter: blur(6px); } 60% { opacity:1; } 100% { opacity:1; transform: none; filter: none; } }
@keyframes panelIn { 0% { opacity:0; transform: translateY(14px) scale(.992); } 100% { opacity:1; transform: none; } }
@keyframes navSelect { 0% { transform: translateX(-8px) scale(.96); opacity:.45; } 60% { transform: translateX(1px) scale(1.012); opacity:1; } 100% { transform: none; opacity:1; } }
@keyframes iconPop { 0% { transform: scale(.7) rotate(-14deg); } 60% { transform: scale(1.2) rotate(4deg); } 100% { transform: none; } }
@keyframes navArrow { 0%,100% { transform: translateY(-50%) translateX(0) rotate(45deg); opacity:.65; } 50% { transform: translateY(-50%) translateX(3px) rotate(45deg); opacity:1; } }
@keyframes topBeam { 0% { transform: scaleX(0); opacity:0; } 30% { opacity:.9; } 100% { transform: scaleX(1); opacity:0; } }
@keyframes dotPulse { 0%,100% { transform: scale(1); opacity:1; } 50% { transform: scale(1.45); opacity:.6; } }
@keyframes statusPulse { 0% { box-shadow: 0 0 0 0 rgba(16,185,129,.45); } 70%,100% { box-shadow: 0 0 0 7px rgba(16,185,129,0); } }
@keyframes statusPulseRed { 0% { box-shadow: 0 0 0 0 rgba(249,115,22,.45); } 70%,100% { box-shadow: 0 0 0 7px rgba(249,115,22,0); } }
@keyframes blinkDot { 0%,100% { opacity:1; transform: scale(1); } 50% { opacity:.45; transform: scale(.8); } }
@keyframes tickIn { 0% { transform: scale(.3); opacity:0; } 70% { transform: scale(1.2); } 100% { transform: scale(1); opacity:1; } }
@keyframes rowIn { 0% { opacity:0; transform: translateY(6px); } 100% { opacity:1; transform: none; } }
@keyframes flashSlide { 0% { opacity:0; transform: translateY(-8px); } 100% { opacity:1; transform: none; } }

html { background: #04141D; }
body { background: transparent !important; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: transparent !important; }
.block-container { position: relative; }
.block-container::before {
  content: ""; position: absolute; top: .3rem; left: 2.2rem; right: 2.2rem; height: 2px; border-radius: 99px;
  background: linear-gradient(90deg, rgba(110,231,183,0), rgba(110,231,183,.9) 14%, rgba(249,115,22,.85) 55%, rgba(110,231,183,0));
  transform-origin: left center; animation: topBeam .85s cubic-bezier(.2,.8,.2,1) both; pointer-events: none; opacity: 0; z-index: 2;
}

/* Animated background scene */
.bg-scene {
  position: fixed; inset: 0; z-index: -1; overflow: hidden; pointer-events: none;
  background: linear-gradient(135deg, #04141D 0%, #0B2F3B 46%, #0B1F2A 100%);
  background-size: 180% 180%; animation: bgShift 26s ease-in-out infinite alternate;
}
.bg-orb { position: absolute; border-radius: 50%; opacity: .64; mix-blend-mode: screen; will-change: transform; }
.orb-1 { width: 46vw; height: 46vw; left: -12vw; top: -13vw; background: radial-gradient(circle at 36% 36%, #10B981 0%, rgba(16,185,129,.46) 28%, rgba(16,185,129,0) 68%); animation: orbA 19s ease-in-out infinite alternate; }
.orb-2 { width: 40vw; height: 40vw; right: -9vw; top: 5vh; background: radial-gradient(circle at 50% 50%, #F97316 0%, rgba(249,115,22,.45) 30%, rgba(249,115,22,0) 68%); animation: orbB 23s ease-in-out infinite alternate; }
.orb-3 { width: 42vw; height: 42vw; left: 26vw; bottom: -24vw; background: radial-gradient(circle at 50% 50%, #34D399 0%, rgba(52,211,153,.42) 30%, rgba(52,211,153,0) 68%); animation: orbC 26s ease-in-out infinite alternate; }
.orb-4 { width: 22vw; height: 22vw; right: 14vw; bottom: 4vh; opacity: .4; background: radial-gradient(circle at 50% 50%, #F97316 0%, rgba(249,115,22,.5) 26%, rgba(249,115,22,0) 66%); animation: orbD 17s ease-in-out infinite alternate; }
.bg-grid {
  position: absolute; inset: -54px;
  background-image: linear-gradient(rgba(255,255,255,.055) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,.055) 1px, transparent 1px);
  background-size: 54px 54px; opacity: .75; animation: gridDrift 28s linear infinite;
  -webkit-mask-image: radial-gradient(ellipse at 50% 38%, rgba(0,0,0,.85), transparent 72%);
  mask-image: radial-gradient(ellipse at 50% 38%, rgba(0,0,0,.85), transparent 72%);
}
.bg-sheen { position: absolute; inset: 0; background: radial-gradient(ellipse at 50% 0%, rgba(255,255,255,.09), transparent 55%); }

/* Glass sidebar */
[data-testid="stSidebar"] {
  position: relative; z-index: 50 !important;
  background: linear-gradient(180deg, rgba(4,20,29,.80) 0%, rgba(11,31,42,.64) 55%, rgba(11,31,42,.70) 100%) !important;
  -webkit-backdrop-filter: blur(26px) saturate(140%); backdrop-filter: blur(26px) saturate(140%);
  border-right: 1px solid rgba(255,255,255,.12) !important;
  box-shadow: 10px 0 40px rgba(0,0,0,.25);
}
[data-testid="stSidebar"] > div:first-child,
[data-testid="stSidebar"] [data-testid="stSidebarContent"] { background: transparent !important; }
.side-label { color: rgba(148,171,185,.78); }
.side-rule { background: rgba(255,255,255,.10); }
.side-foot { color: #7A94A5; }
.side-kv { border-bottom-color: rgba(255,255,255,.075); }

/* Animated logo and brand name */
.brand-mark {
  position: relative; overflow: visible;
  background: linear-gradient(135deg, #34D399 0%, #10B981 48%, #F97316 100%);
  background-size: 200% 200%;
  animation: logoFloat 5.5s ease-in-out infinite, logoShift 7s ease-in-out infinite alternate, logoGlow 4.5s ease-in-out infinite;
}
.brand-mark svg {
  width: 22px; height: 22px; display: block; fill: none; stroke: #FFFFFF; stroke-width: 1.8;
  stroke-linecap: round; stroke-linejoin: round; filter: drop-shadow(0 2px 4px rgba(0,0,0,.22));
  animation: iconBob 4.4s ease-in-out infinite;
}
.brand-mark::after {
  content: ""; position: absolute; inset: -5px; border-radius: 16px; border: 1px solid rgba(110,231,183,.4);
  animation: haloPulse 3.2s ease-out infinite; pointer-events: none;
}
.brand-name { display: flex; align-items: baseline; gap: 0; perspective: 300px; color: #FFFFFF; }
.brand-letter {
  display: inline-block; opacity: 0; transform-origin: 50% 100%;
  background: linear-gradient(110deg, #FFFFFF 0%, #A7F3D0 28%, #FFFFFF 52%, #FDBA74 78%, #FFFFFF 100%);
  background-size: 240% 100%; -webkit-background-clip: text; background-clip: text;
  color: transparent !important; -webkit-text-fill-color: transparent;
  animation: letterRise .6s cubic-bezier(.2,.9,.25,1.25) forwards, nameShine 7s ease-in-out infinite;
  animation-delay: calc(var(--i) * 55ms + 150ms), 1.2s;
}
.brand-sub { opacity: 0; animation: fadeUp .7s ease-out .75s forwards; }

/* Sidebar navigation buttons and icons */
[data-testid="stSidebar"] div[role="radiogroup"] { gap: .38rem; }
[data-testid="stSidebar"] div[role="radiogroup"] label {
  position: relative; overflow: hidden; border: 1px solid transparent; border-radius: 13px !important;
  padding: .68rem 1.75rem .68rem .8rem !important;
  transition: background .25s ease, border-color .25s ease, transform .25s ease, box-shadow .25s ease;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
  background: rgba(255,255,255,.075) !important; border-color: rgba(255,255,255,.14); transform: translateX(3px);
}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
  background: linear-gradient(135deg, rgba(52,211,153,.25) 0%, rgba(249,115,22,.14) 55%, rgba(249,115,22,.19) 100%) !important;
  border-color: rgba(167,243,208,.38) !important;
  box-shadow: 0 10px 26px rgba(4,20,29,.28), inset 0 1px 0 rgba(255,255,255,.22) !important;
  -webkit-backdrop-filter: blur(10px); backdrop-filter: blur(10px);
  animation: navSelect .5s cubic-bezier(.2,.9,.3,1.25);
}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked)::after {
  content: ""; position: absolute; right: .95rem; top: 50%; width: 6px; height: 6px;
  border-top: 1.8px solid #A7F3D0; border-right: 1.8px solid #A7F3D0;
  transform: translateY(-50%) rotate(45deg); animation: navArrow 1.7s ease-in-out infinite;
}
[data-testid="stSidebar"] div[role="radiogroup"] label p {
  display: flex; align-items: center; gap: .65rem;
  color: rgba(255,255,255,.82) !important; font-size: .9rem !important; font-weight: 500 !important;
}
[data-testid="stSidebar"] div[role="radiogroup"] > div:nth-child(1) label p { --nav-icon: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23000' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 3 2.5 20h19L12 3Z'/%3E%3Cpath d='M12 9v5'/%3E%3Ccircle cx='12' cy='17' r='1' fill='%23000'/%3E%3C/svg%3E"); }
[data-testid="stSidebar"] div[role="radiogroup"] > div:nth-child(2) label p { --nav-icon: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23000' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3 17l5-6 4 3 6-8'/%3E%3Cpath d='M3 21h18'/%3E%3Ccircle cx='18' cy='6' r='1.4' fill='%23000'/%3E%3C/svg%3E"); }
[data-testid="stSidebar"] div[role="radiogroup"] > div:nth-child(3) label p { --nav-icon: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23000' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 16V4'/%3E%3Cpath d='M7 9l5-5 5 5'/%3E%3Cpath d='M4 20h16'/%3E%3C/svg%3E"); }
[data-testid="stSidebar"] div[role="radiogroup"] > div:nth-child(4) label p { --nav-icon: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23000' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M4.5 17a9 9 0 1 1 15 0'/%3E%3Cpath d='M12 13l4-4'/%3E%3Ccircle cx='12' cy='13' r='1.5' fill='%23000'/%3E%3C/svg%3E"); }
[data-testid="stSidebar"] div[role="radiogroup"] label p::before {
  content: ""; width: 19px; height: 19px; flex: 0 0 19px; background-color: currentColor; opacity: .78;
  -webkit-mask-image: var(--nav-icon); -webkit-mask-repeat: no-repeat; -webkit-mask-position: center; -webkit-mask-size: contain;
  mask-image: var(--nav-icon); mask-repeat: no-repeat; mask-position: center; mask-size: contain;
  transition: transform .3s cubic-bezier(.2,.9,.3,1.5), opacity .25s ease, filter .25s ease;
}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover p::before { transform: scale(1.15) rotate(-6deg) translateX(1px); opacity: 1; }
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p { color: #FFFFFF !important; font-weight: 700 !important; }
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p::before {
  opacity: 1; filter: drop-shadow(0 0 6px rgba(110,231,183,.65)); animation: iconPop .55s cubic-bezier(.2,.9,.3,1.5);
}
.status-dot { animation: statusPulse 2.7s ease-out infinite; }
.status-dot.offline { animation: statusPulseRed 2.7s ease-out infinite; }
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
  background: rgba(255,255,255,.08) !important; border-color: rgba(255,255,255,.16) !important;
  -webkit-backdrop-filter: blur(12px); backdrop-filter: blur(12px);
  box-shadow: inset 0 1px 0 rgba(255,255,255,.14), 0 8px 20px rgba(0,0,0,.16);
  transition: transform .2s ease, background .2s ease, border-color .2s ease;
}
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
  background: rgba(255,255,255,.15) !important; border-color: rgba(110,231,183,.4) !important; transform: translateY(-1px);
}

/* Glass surfaces */
.metric-card {
  background: linear-gradient(145deg, rgba(255,255,255,.90) 0%, rgba(255,255,255,.70) 100%) !important;
  border: 1px solid rgba(255,255,255,.68) !important; border-radius: 20px !important;
  -webkit-backdrop-filter: blur(20px) saturate(135%); backdrop-filter: blur(20px) saturate(135%);
  box-shadow: 0 14px 36px rgba(4,20,29,.22), inset 0 1px 0 rgba(255,255,255,.82) !important;
  transition: transform .25s ease, box-shadow .25s ease, background .25s ease;
}
.metric-card:hover {
  transform: translateY(-3px);
  background: linear-gradient(145deg, rgba(255,255,255,.95) 0%, rgba(255,255,255,.78) 100%) !important;
  box-shadow: 0 20px 44px rgba(4,20,29,.28), inset 0 1px 0 rgba(255,255,255,.9) !important;
}
.table-card {
  background: linear-gradient(145deg, rgba(255,255,255,.88) 0%, rgba(255,255,255,.68) 100%) !important;
  border: 1px solid rgba(255,255,255,.66) !important; border-radius: 20px !important;
  -webkit-backdrop-filter: blur(22px) saturate(135%); backdrop-filter: blur(22px) saturate(135%);
  box-shadow: 0 16px 42px rgba(4,20,29,.24), inset 0 1px 0 rgba(255,255,255,.78) !important;
  overflow-x: auto; -webkit-overflow-scrolling: touch;
}
.table-card table.ds-table { min-width: 700px; }
[data-testid="stMain"] [class*="st-key-pagination_"] { gap: .4rem !important; margin: .15rem 0 .2rem; }
[data-testid="stMain"] [class*="st-key-pagination_"] button {
  width: 40px !important; height: 40px !important; min-width: 40px !important; min-height: 40px !important;
  padding: 0 !important; border-radius: 12px !important;
  display: inline-flex; align-items: center; justify-content: center;
}
[data-testid="stMain"] [class*="st-key-pagination_"] button p {
  font-size: .84rem !important; font-weight: 700 !important; margin: 0 !important; line-height: 1 !important;
}
[data-testid="stMain"] [class*="st-key-pagination_"] button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, #10B981 0%, #0B8F64 100%) !important;
  border: 1px solid rgba(110,231,183,.75) !important; color: #FFFFFF !important;
  box-shadow: 0 10px 24px rgba(6,78,59,.34), inset 0 1px 0 rgba(255,255,255,.35) !important;
  cursor: default;
}
[data-testid="stMain"] [class*="st-key-pagination_"] button[data-testid="stBaseButton-primary"]:hover {
  transform: none !important; filter: none !important;
}
[data-testid="stMain"] [class*="st-key-pagination_"] button[data-testid="stBaseButton-secondary"] {
  background: rgba(255,255,255,.14) !important; color: #FFFFFF !important;
  border: 1px solid rgba(255,255,255,.22) !important;
  box-shadow: 0 6px 16px rgba(4,20,29,.16), inset 0 1px 0 rgba(255,255,255,.16);
}
[data-testid="stMain"] [class*="st-key-pagination_"] button[data-testid="stBaseButton-secondary"] p { color: #FFFFFF !important; }
[data-testid="stMain"] [class*="st-key-pagination_"] button[data-testid="stBaseButton-secondary"]:hover {
  background: rgba(255,255,255,.24) !important; border-color: rgba(110,231,183,.55) !important; color: #FFFFFF !important;
}
[data-testid="stMain"] [class*="st-key-pagination_"] button:disabled { opacity: .38 !important; cursor: not-allowed; }
.page-ellipsis {
  display: inline-flex; align-items: center; justify-content: center; width: 24px; height: 40px;
  color: rgba(255,255,255,.72); font-weight: 700; font-size: .9rem; user-select: none;
}
.ds-table thead th { background: rgba(255,255,255,.42) !important; border-bottom: 1px solid rgba(11,31,42,.08) !important; color: #4B6577 !important; }
.ds-table tbody td { border-bottom: 1px solid rgba(11,31,42,.07) !important; }
.ds-table tbody tr:hover { background: rgba(255,255,255,.46) !important; }
.ds-table tbody tr.best-row { background: rgba(16,185,129,.13) !important; }
[data-testid="stPlotlyChart"] {
  background: linear-gradient(145deg, rgba(255,255,255,.88) 0%, rgba(255,255,255,.68) 100%) !important;
  border: 1px solid rgba(255,255,255,.66) !important; border-radius: 20px !important;
  -webkit-backdrop-filter: blur(22px) saturate(135%); backdrop-filter: blur(22px) saturate(135%);
  box-shadow: 0 16px 42px rgba(4,20,29,.24), inset 0 1px 0 rgba(255,255,255,.78) !important;
}
.upload-result {
  background: linear-gradient(145deg, rgba(255,255,255,.88) 0%, rgba(255,255,255,.68) 100%) !important;
  border: 1px solid rgba(255,255,255,.66) !important; border-radius: 20px !important;
  -webkit-backdrop-filter: blur(22px) saturate(135%); backdrop-filter: blur(22px) saturate(135%);
  box-shadow: 0 16px 42px rgba(4,20,29,.24), inset 0 1px 0 rgba(255,255,255,.78) !important;
}
.mini-tile { background: rgba(255,255,255,.56) !important; border: 1px solid rgba(255,255,255,.65) !important; }
.formula-box { background: rgba(255,255,255,.56) !important; border: 1px solid rgba(255,255,255,.6); }
.info-chip { background: rgba(255,255,255,.58) !important; border: 1px solid rgba(255,255,255,.66) !important; }
.flash {
  border: 1px solid rgba(110,231,183,.75) !important; color: #065F46 !important;
  background: linear-gradient(135deg, rgba(236,253,243,.90), rgba(209,250,229,.74)) !important;
  -webkit-backdrop-filter: blur(16px); backdrop-filter: blur(16px);
  box-shadow: 0 10px 28px rgba(6,78,59,.18), inset 0 1px 0 rgba(255,255,255,.75);
  animation: flashSlide .45s cubic-bezier(.2,.85,.25,1) both;
}
[data-testid="stMain"] [data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlock"] .panel-title) > [data-testid="stVerticalBlock"],
[data-testid="stMain"] [data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlock"] .glass-marker) > [data-testid="stVerticalBlock"] {
  background: linear-gradient(145deg, rgba(255,255,255,.88) 0%, rgba(255,255,255,.68) 100%) !important;
  border: 1px solid rgba(255,255,255,.68) !important; border-radius: 20px !important;
  box-shadow: 0 16px 42px rgba(4,20,29,.24), inset 0 1px 0 rgba(255,255,255,.78) !important;
  -webkit-backdrop-filter: blur(22px) saturate(135%); backdrop-filter: blur(22px) saturate(135%);
  animation: panelIn .52s cubic-bezier(.2,.85,.25,1) .12s both;
}
.glass-marker { display: none; }
.upload-result .panel-title, .upload-result .panel-sub { color: #0B1F2A; }
.upload-result .panel-sub { color: #607A8E; }

/* Text on the dark animated background */
.eyebrow { color: #6EE7B7; }
.hero h1 { color: #FFFFFF !important; text-shadow: 0 6px 30px rgba(0,0,0,.30); }
.hero p { color: rgba(255,255,255,.82); }
.date-chip {
  background: rgba(255,255,255,.12) !important; border: 1px solid rgba(255,255,255,.24) !important; color: #FFFFFF !important;
  -webkit-backdrop-filter: blur(14px); backdrop-filter: blur(14px);
  box-shadow: inset 0 1px 0 rgba(255,255,255,.2), 0 8px 24px rgba(4,20,29,.18);
}
.section-title { color: #FFFFFF; }
.section-sub, .table-meta { color: rgba(255,255,255,.72); }
.footnote { color: rgba(255,255,255,.68); }
.table-note { color: rgba(255,255,255,.66); }
.panel-title { color: #FFFFFF; }
.panel-sub { color: rgba(255,255,255,.74); }
[data-testid="stMain"] [data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlock"] .panel-title) .panel-title,
[data-testid="stMain"] [data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlock"] .glass-marker) .panel-title,
.upload-result .panel-title { color: #0B1F2A !important; }
[data-testid="stMain"] [data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlock"] .panel-title) .panel-sub,
[data-testid="stMain"] [data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlock"] .glass-marker) .panel-sub,
.upload-result .panel-sub { color: #607A8E !important; }
.footnote.on-card, .upload-result .footnote,
[data-testid="stMain"] [data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlock"] .panel-title) .footnote,
[data-testid="stMain"] [data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlock"] .glass-marker) .footnote { color: #7A94A5; }
[data-testid="stCaptionContainer"] p { color: #607A8E !important; }
[data-testid="stMain"] pre { background: rgba(4,20,29,.74) !important; border: 1px solid rgba(255,255,255,.12) !important; border-radius: 12px !important; color: #D1FAE5 !important; }

/* Widgets: glass controls inside cards */
[data-baseweb="select"] > div { background: rgba(255,255,255,.78) !important; border-color: rgba(11,31,42,.30) !important; -webkit-backdrop-filter: blur(8px); backdrop-filter: blur(8px); }
[data-testid="stNumberInput"] input { background: rgba(255,255,255,.78) !important; border-color: rgba(11,31,42,.30) !important; }
[data-testid="stFileUploaderDropzone"] { background: rgba(255,255,255,.32) !important; border: 1.5px dashed rgba(16,185,129,.45) !important; }
button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, #10B981 0%, #0B8F64 100%) !important; border: 1px solid rgba(110,231,183,.55) !important;
  box-shadow: 0 10px 24px rgba(6,78,59,.30), inset 0 1px 0 rgba(255,255,255,.32) !important;
  transition: transform .18s ease, box-shadow .18s ease, filter .18s ease;
}
button[data-testid="stBaseButton-primary"]:hover { filter: brightness(1.06); transform: translateY(-1px); box-shadow: 0 14px 30px rgba(6,78,59,.36), inset 0 1px 0 rgba(255,255,255,.36) !important; }
button[data-testid="stBaseButton-secondary"] {
  background: rgba(255,255,255,.54) !important; color: #0B1F2A !important; border: 1px solid rgba(255,255,255,.7) !important;
  -webkit-backdrop-filter: blur(10px); backdrop-filter: blur(10px);
  box-shadow: 0 6px 18px rgba(4,20,29,.12), inset 0 1px 0 rgba(255,255,255,.7);
  transition: transform .18s ease, background .18s ease, border-color .18s ease;
}
button[data-testid="stBaseButton-secondary"]:hover { background: rgba(255,255,255,.74) !important; border-color: rgba(110,231,183,.7) !important; color: #0B7A55 !important; transform: translateY(-1px); }

/* Alert filter and horizon segmented controls */
[data-testid="stMain"] [role="radiogroup"][aria-orientation="horizontal"] {
  background: rgba(255,255,255,.11) !important; border: 1px solid rgba(255,255,255,.24) !important; border-radius: 13px !important;
  padding: 4px !important; gap: 2px !important; width: fit-content;
  -webkit-backdrop-filter: blur(16px); backdrop-filter: blur(16px);
  box-shadow: inset 0 1px 0 rgba(255,255,255,.16), 0 8px 24px rgba(4,20,29,.16);
}
[data-testid="stMain"] [role="radiogroup"][aria-orientation="horizontal"] button[data-variant="segmented_control"] {
  background: transparent !important; border: none !important; border-radius: 9px !important; min-height: 2rem;
  transition: background .2s ease, color .2s ease, transform .2s ease;
}
[data-testid="stMain"] [role="radiogroup"][aria-orientation="horizontal"] button[data-variant="segmented_control"] p {
  color: rgba(255,255,255,.86) !important; font-size: .81rem !important; font-weight: 600 !important;
}
[data-testid="stMain"] [role="radiogroup"][aria-orientation="horizontal"] button[data-variant="segmented_control"]:hover { background: rgba(255,255,255,.12) !important; }
[data-testid="stMain"] [role="radiogroup"][aria-orientation="horizontal"] button[data-variant="segmented_control"][aria-checked="true"] {
  background: linear-gradient(145deg, rgba(255,255,255,.96), rgba(236,253,243,.86)) !important;
  box-shadow: 0 4px 14px rgba(4,20,29,.22), inset 0 1px 0 rgba(255,255,255,.9) !important;
}
[data-testid="stMain"] [role="radiogroup"][aria-orientation="horizontal"] button[data-variant="segmented_control"][aria-checked="true"] p { color: #0B7A55 !important; font-weight: 700 !important; }
[data-testid="stMain"] [data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlock"] .glass-marker) [role="radiogroup"][aria-orientation="horizontal"] {
  background: rgba(255,255,255,.72) !important; border-color: rgba(11,31,42,.26) !important;
  box-shadow: inset 0 1px 0 rgba(255,255,255,.7);
}
[data-testid="stMain"] [data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlock"] .glass-marker) [role="radiogroup"][aria-orientation="horizontal"] button[data-variant="segmented_control"] p { color: #3A5668 !important; }
[data-testid="stMain"] [data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlock"] .glass-marker) [role="radiogroup"][aria-orientation="horizontal"] button[data-variant="segmented_control"]:hover { background: rgba(255,255,255,.45) !important; }
[data-testid="stMain"] [data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlock"] .glass-marker) [role="radiogroup"][aria-orientation="horizontal"] button[data-variant="segmented_control"][aria-checked="true"] {
  background: #FFFFFF !important; box-shadow: 0 2px 8px rgba(4,20,29,.12) !important;
}
[data-testid="stMain"] [data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlock"] .glass-marker) [role="radiogroup"][aria-orientation="horizontal"] button[data-variant="segmented_control"][aria-checked="true"] p { color: #065F46 !important; }

/* Page transition and icon motion */
.hero { animation: pageFromSidebar .6s cubic-bezier(.2,.85,.25,1) both; }
.metric-grid { animation: fadeUp .55s cubic-bezier(.2,.85,.25,1) .08s both; }
.metric-card .metric-label .dot { animation: dotPulse 3.2s ease-in-out infinite; }
.metric-card:nth-child(2) .metric-label .dot { animation-delay: .35s; }
.metric-card:nth-child(3) .metric-label .dot { animation-delay: .7s; }
.metric-card:nth-child(4) .metric-label .dot { animation-delay: 1.05s; }
.metric-card:nth-child(5) .metric-label .dot { animation-delay: 1.4s; }
.section-head { animation: fadeUp .5s cubic-bezier(.2,.85,.25,1) .12s both; }
.table-card { animation: panelIn .55s cubic-bezier(.2,.85,.25,1) .16s both; }
[data-testid="stPlotlyChart"] { animation: panelIn .55s cubic-bezier(.2,.85,.25,1) .12s both; }
.table-card tbody tr { animation: rowIn .42s ease-out .18s both; }
.table-card tbody tr:nth-child(1) { animation-delay: .20s; }
.table-card tbody tr:nth-child(2) { animation-delay: .235s; }
.table-card tbody tr:nth-child(3) { animation-delay: .27s; }
.table-card tbody tr:nth-child(4) { animation-delay: .305s; }
.table-card tbody tr:nth-child(5) { animation-delay: .34s; }
.table-card tbody tr:nth-child(6) { animation-delay: .375s; }
.table-card tbody tr:nth-child(7) { animation-delay: .41s; }
.table-card tbody tr:nth-child(8) { animation-delay: .445s; }
.pill.critical::before { animation: blinkDot 1.6s ease-in-out infinite; }
.check-mark { animation: tickIn .45s cubic-bezier(.2,.9,.3,1.5) both; }
.check-row:nth-child(2) .check-mark { animation-delay: .1s; }
.check-row:nth-child(3) .check-mark { animation-delay: .2s; }
.check-row:nth-child(4) .check-mark { animation-delay: .3s; }
.check-row:nth-child(5) .check-mark { animation-delay: .4s; }
.check-row:nth-child(6) .check-mark { animation-delay: .5s; }

/* Links and Streamlit helper elements follow the primary colour */
a { color: #10B981; }
[data-testid="stHeaderActionElements"] a,
[data-testid="stSkipToContent"] { color: #10B981 !important; }
[data-testid="stHeaderActionElements"] { opacity: .55; }

@media (max-width: 900px) {
  [data-testid="stHeader"] { height: auto !important; }
  [data-testid="stToolbar"] {
    display: flex !important; background: transparent !important;
    padding: .55rem .7rem !important; pointer-events: none;
  }
  [data-testid="stToolbar"] > div:not(:has([data-testid="stExpandSidebarButton"])) { display: none !important; }
  [data-testid="stExpandSidebarButton"] {
    pointer-events: auto !important; width: 40px !important; height: 40px !important; min-width: 40px;
    border-radius: 12px !important; border: 1px solid rgba(255,255,255,.28) !important;
    background: rgba(255,255,255,.14) !important; align-items: center; justify-content: center;
    -webkit-backdrop-filter: blur(16px); backdrop-filter: blur(16px);
    box-shadow: 0 8px 22px rgba(4,20,29,.25), inset 0 1px 0 rgba(255,255,255,.2);
  }
  [data-testid="stExpandSidebarButton"] span { color: #FFFFFF !important; }
  [data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] { display: block !important; }
  [data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button {
    width: 34px !important; height: 34px !important; min-width: 34px; border-radius: 10px !important;
    background: rgba(255,255,255,.12) !important; border: 1px solid rgba(255,255,255,.24) !important;
    color: #FFFFFF !important; align-items: center; justify-content: center;
  }
  [data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button span { color: #FFFFFF !important; }
  .block-container { padding-top: 3.5rem !important; }
}

@media (max-width: 640px) {
  .block-container { padding: .9rem .7rem 2.2rem .7rem !important; padding-top: 3.3rem !important; }
  .block-container::before { left: .7rem; right: .7rem; }
  .hero { margin: .1rem 0 1rem; gap: .8rem; }
  .hero h1 { font-size: 1.5rem; }
  .hero p { font-size: .86rem; }
  .date-chip { white-space: normal; }
  .metric-grid, .metric-grid.five { gap: .7rem; }
  .metric-card { padding: .82rem .85rem; border-radius: 16px !important; }
  .metric-label { font-size: .68rem; white-space: normal; }
  .metric-value, .metric-grid.five .metric-value { font-size: 1.42rem; }
  .section-head { flex-direction: column; align-items: flex-start; gap: .35rem; }
  .table-meta { text-align: left; }
  .mini-grid { grid-template-columns: 1fr 1fr; gap: .55rem; }
  .ds-table thead th, .ds-table tbody td { padding: .68rem .7rem; }
  [data-testid="stMain"] [role="radiogroup"][aria-orientation="horizontal"] { max-width: 100%; flex-wrap: wrap; }
}

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation-duration: .01ms !important; animation-iteration-count: 1 !important; transition-duration: .01ms !important; }
  .brand-letter { opacity: 1 !important; }
}
</style>
"""

BG_SCENE = """
<div class="bg-scene" aria-hidden="true">
  <span class="bg-orb orb-1"></span>
  <span class="bg-orb orb-2"></span>
  <span class="bg-orb orb-3"></span>
  <span class="bg-orb orb-4"></span>
  <span class="bg-grid"></span>
  <span class="bg-sheen"></span>
</div>
"""

BRAND_LETTERS = "".join(
    f'<span class="brand-letter" style="--i:{index}" aria-hidden="true">{letter}</span>'
    for index, letter in enumerate("DemandSense")
)


# --------------------------------------------------------------------------- API helpers
class ApiError(Exception):
    """A friendly error raised for failed API requests."""


def _error_detail(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return f"The API returned HTTP {response.status_code}."
    detail = payload.get("detail") if isinstance(payload, dict) else None
    if isinstance(detail, list):
        parts = []
        for item in detail:
            if isinstance(item, dict):
                location = ".".join(str(x) for x in item.get("loc", ()) if x not in {"body", "query", "path"})
                parts.append(f"{location}: {item.get('msg', 'Invalid value')}" if location else str(item.get("msg")))
            else:
                parts.append(str(item))
        detail = "; ".join(parts)
    if detail:
        return str(detail)
    return f"The API returned HTTP {response.status_code}."


def _request(method: str, path: str, timeout: int = 30, **kwargs: Any) -> Any:
    url = f"{API_URL}{path}"
    try:
        response = requests.request(method, url, timeout=timeout, **kwargs)
    except requests.RequestException as exc:
        raise ApiError(
            f"Cannot reach the DemandSense API at {API_URL}. Start it with "
            f"`python -m uvicorn api.main:app --host 127.0.0.1 --port 8000`. Detail: {exc}"
        ) from exc
    if not response.ok:
        raise ApiError(_error_detail(response))
    try:
        return response.json()
    except ValueError as exc:
        raise ApiError("The API returned a response that was not valid JSON.") from exc


@st.cache_data(ttl=30, show_spinner=False)
def _cached_get(path: str, params: tuple[tuple[str, Any], ...] = ()) -> Any:
    return _request("GET", path, params=dict(params))


def api_get(path: str, **params: Any) -> Any:
    return _cached_get(path, tuple(sorted(params.items())))


def api_put(path: str, payload: dict[str, Any]) -> Any:
    return _request("PUT", path, json=payload)


def api_upload(content: bytes, filename: str) -> Any:
    return _request(
        "POST",
        "/api/v1/sales/upload",
        timeout=180,
        files={"file": (filename, content, "text/csv")},
    )


def api_training_status() -> Any:
    return _request("GET", "/api/v1/models/training", timeout=30)


def wait_for_training(timeout_seconds: int = 20 * 60, poll_seconds: float = 3.0) -> None:
    """Poll the API until the background training job ends, then rerun the app."""
    started = time.monotonic()
    deadline = started + timeout_seconds
    box = st.status(
        "Training models in the background. The current model stays online while it runs.",
        expanded=True,
    )
    line = box.empty()
    while time.monotonic() < deadline:
        time.sleep(poll_seconds)
        try:
            job = api_training_status()
        except ApiError as exc:
            box.update(label="Lost contact with the API while training.", state="error", expanded=True)
            st.error(str(exc))
            return
        state = job.get("state")
        if state == "succeeded":
            box.update(label="Training finished. The new model is active.", state="complete", expanded=False)
            st.session_state["flash"] = "Sales CSV accepted. The model was retrained and alerts were refreshed."
            st.session_state["upload_result"] = job.get("result")
            st.cache_data.clear()
            st.rerun()
        if state == "failed":
            box.update(label="Training failed. The previous model is still active.", state="error", expanded=True)
            st.error(job.get("error") or "Training failed. The previous model is still active.")
            return
        if state == "idle":
            box.update(label="Training stopped before it finished.", state="error", expanded=True)
            st.error("The server restarted before training finished. Upload the CSV again to retry.")
            return
        elapsed = int(time.monotonic() - started)
        line.write(f"Training... {elapsed} s elapsed. This can take several minutes on the free hosted API.")
    box.update(label="Training is still running.", state="error", expanded=True)
    st.warning(
        "Training is still running on the API. Wait a few minutes, then click Refresh data. "
        "Do not upload the file again."
    )


# --------------------------------------------------------------------------- formatting helpers
def esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def render(markup: str, container: Any = None) -> None:
    target = container if container is not None else st
    target.markdown(textwrap.dedent(markup).strip(), unsafe_allow_html=True)


def pretty_date(value: str | None, short: bool = False) -> str:
    if not value:
        return "Not available"
    try:
        text = str(value).replace("Z", "+00:00")
        if "T" in text:
            parsed = datetime.fromisoformat(text)
        else:
            parsed = datetime.strptime(str(value)[:10], "%Y-%m-%d")
    except ValueError:
        return str(value)
    return parsed.strftime("%b %d" if short else "%b %d, %Y")


def short_model_name(label: str | None) -> str:
    text = label or "Not trained"
    if "XGBoost" in text:
        return "XGBoost"
    if "LightGBM" in text:
        return "LightGBM"
    if "moving average" in text.lower():
        return "7-day average"
    return text


def fmt_days(value: float) -> str:
    if value >= 999:
        return "No stockout in view"
    if value >= 100:
        return "100+ days"
    if float(value).is_integer():
        return f"{int(value)} days"
    return f"{value:.1f} days"


def days_value(value: float) -> str:
    if value >= 100:
        return "100+"
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.1f}"


def hero(eyebrow: str, title: str, subtitle: str, right_html: str = "") -> None:
    render(
        f"""
        <div class="hero">
          <div class="hero-copy">
            <div class="eyebrow">{esc(eyebrow)}</div>
            <h1>{esc(title)}</h1>
            <p>{esc(subtitle)}</p>
          </div>
          <div class="hero-right">{right_html}</div>
        </div>
        """
    )


def date_chip(text: str) -> str:
    return f'<span class="date-chip"><i></i>{esc(text)}</span>'


def metric_card(label: str, value: str, unit: str = "", note: str = "", tone: str = "neutral") -> str:
    unit_html = f"<small>{esc(unit)}</small>" if unit else ""
    return (
        f'<div class="metric-card tone-{tone}">'
        f'<div class="metric-label"><span class="dot"></span>{esc(label)}</div>'
        f'<div class="metric-value">{esc(value)}{unit_html}</div>'
        f'<div class="metric-note">{esc(note)}</div>'
        f"</div>"
    )


def metric_grid(cards: list[str], five: bool = False) -> None:
    css_class = "metric-grid five" if five else "metric-grid"
    render(f'<div class="{css_class}">{"".join(cards)}</div>')


def section_head(title: str, subtitle: str = "", right_html: str = "") -> None:
    sub_html = f'<div class="section-sub">{esc(subtitle)}</div>' if subtitle else ""
    render(
        f"""
        <div class="section-head">
          <div><div class="section-title">{esc(title)}</div>{sub_html}</div>
          <div>{right_html}</div>
        </div>
        """
    )


def show_flash() -> None:
    message = st.session_state.pop("flash", None)
    if message:
        render(f'<div class="flash">{esc(message)}</div>')


def paginate(items: list[Any], key: str) -> tuple[list[Any], int, int, int]:
    """Slice items to one page. Returns (page items, page number, total pages, start index)."""
    total_pages = max(1, -(-len(items) // PAGE_SIZE))
    state_key = f"{key}_page"
    try:
        page_num = int(st.session_state.get(state_key, 1))
    except (TypeError, ValueError):
        page_num = 1
    page_num = min(max(page_num, 1), total_pages)
    st.session_state[state_key] = page_num
    start = (page_num - 1) * PAGE_SIZE
    return items[start:start + PAGE_SIZE], page_num, total_pages, start


def page_numbers(current: int, total: int, siblings: int = 1) -> list[int | str]:
    """Build React-style page items. Long ranges collapse to first/last, neighbors and an ellipsis."""
    if total <= 7:
        return list(range(1, total + 1))
    visible = {1, total, current}
    for offset in range(1, siblings + 1):
        visible.add(current - offset)
        visible.add(current + offset)
    if current <= 4:
        visible.update(range(2, 6))
    if current >= total - 3:
        visible.update(range(total - 4, total))
    items: list[int | str] = []
    previous = 0
    for number in sorted(item for item in visible if 1 <= item <= total):
        if number - previous > 1:
            items.append("ellipsis")
        items.append(number)
        previous = number
    return items


def pagination_controls(key: str, page_num: int, total_pages: int) -> None:
    if total_pages <= 1:
        return
    with st.container(
        key=f"pagination_{key}",
        horizontal=True,
        horizontal_alignment="center",
        vertical_alignment="center",
        gap="small",
    ):
        if st.button("‹", key=f"{key}_prev", help="Previous page", disabled=page_num <= 1, width="content"):
            st.session_state[f"{key}_page"] = page_num - 1
            st.rerun()
        for item in page_numbers(page_num, total_pages):
            if item == "ellipsis":
                render('<span class="page-ellipsis" aria-hidden="true">…</span>')
            elif item == page_num:
                st.button(str(item), key=f"{key}_page_{item}_active", type="primary", width="content")
            elif st.button(str(item), key=f"{key}_page_{item}", width="content"):
                st.session_state[f"{key}_page"] = int(item)
                st.rerun()
        if st.button("›", key=f"{key}_next", help="Next page", disabled=page_num >= total_pages, width="content"):
            st.session_state[f"{key}_page"] = page_num + 1
            st.rerun()


def _alert_cover_percent(alert: dict[str, Any]) -> float:
    cover_days = max(1, int(alert["lead_time_days"]) + int(alert["safety_stock_days"]))
    return min(100.0, max(4.0, float(alert["days_until_stockout"]) / cover_days * 100.0))


def alerts_table_html(alerts: list[dict[str, Any]]) -> str:
    rows: list[str] = []
    for item in alerts:
        code = item["status_code"]
        quantity = int(item["recommended_order_quantity"])
        quantity_html = (
            f'<span class="order-qty">{quantity:,}</span>'
            if quantity > 0
            else '<span class="order-zero">—</span>'
        )
        cover_text = fmt_days(float(item["days_until_stockout"]))
        rows.append(
            f'<tr>'
            f'<td><div class="prod-name">{esc(item["product_name"])}</div>'
            f'<div class="prod-sku">{esc(item["sku"])} · {esc(item["category"])}</div></td>'
            f'<td><span class="pill {code}">{STATUS_SHORT.get(code, code)}</span></td>'
            f'<td><div class="cover-days">{esc(cover_text)}</div>'
            f'<div class="cover-bar"><span class="bar-{code}" style="width:{_alert_cover_percent(item):.0f}%"></span></div></td>'
            f'<td class="num">{int(item["current_stock"]):,}</td>'
            f'<td class="num">{int(item["reorder_point"]):,}</td>'
            f'<td class="num">{quantity_html}</td>'
            f'<td class="num">{int(item["lead_time_days"])} d</td>'
            f'</tr>'
        )
    return (
        '<div class="table-card"><table class="ds-table"><thead><tr>'
        '<th>Product</th><th>Status</th><th>Stock cover</th>'
        '<th class="num">On hand</th><th class="num">Reorder point</th>'
        '<th class="num">Order qty</th><th class="num">Lead time</th>'
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


# --------------------------------------------------------------------------- sidebar
def render_sidebar() -> tuple[str, dict[str, Any] | None, str | None]:
    health: dict[str, Any] | None = None
    health_error: str | None = None
    try:
        health = api_get("/health")
    except ApiError as exc:
        health_error = str(exc)

    with st.sidebar:
        render(
            f"""
            <div class="side-brand">
              <div class="brand-mark" aria-hidden="true">
                <svg viewBox="0 0 24 24"><path d="M21 8.5 12 3 3 8.5v7L12 21l9-5.5v-7Z"/><path d="M3 8.5 12 14l9-5.5"/><path d="M12 14v7"/></svg>
              </div>
              <div>
                <div class="brand-name" aria-label="DemandSense">{BRAND_LETTERS}</div>
                <div class="brand-sub">Retail demand intelligence</div>
              </div>
            </div>
            """
        )
        render('<div class="side-label">Workspace</div>')
        page = st.radio("Workspace", PAGES, label_visibility="collapsed", key="nav_page")
        render('<div class="side-rule"></div><div class="side-label">System</div>')

        ready = bool(health and health.get("model_ready"))
        if health_error:
            status_title = "API offline"
            status_sub = "Start the FastAPI service to connect."
            dot_class = "status-dot offline"
        elif ready:
            status_title = "API connected"
            host = API_URL.replace("https://", "").replace("http://", "")
            status_sub = host
            dot_class = "status-dot"
        else:
            status_title = "API connected · no model"
            host = API_URL.replace("https://", "").replace("http://", "")
            status_sub = host
            dot_class = "status-dot offline"

        render(
            f"""
            <div class="side-status">
              <span class="{dot_class}"></span>
              <div>
                <div class="side-status-title">{esc(status_title)}</div>
                <div class="side-status-sub">{esc(status_sub)}</div>
              </div>
            </div>
            """
        )

        if ready and health:
            render(
                f"""
                <div class="side-kv"><span>Model</span><span>{esc(short_model_name(health.get("best_model")))}</span></div>
                <div class="side-kv"><span>SKUs</span><span>{esc(health.get("sku_count", "—"))}</span></div>
                <div class="side-kv"><span>Trained</span><span>{esc(pretty_date(health.get("trained_at"), short=True))}</span></div>
                """
            )

        st.button("Refresh data", key="sidebar_refresh", width="stretch")
        render(
            """
            <div class="side-foot">
              Demo data is synthetic and reproducible.<br>
              Forecasts cover 14 or 30 days. Alerts cover the next 14 days.
            </div>
            """
        )
    return page, health, health_error


# --------------------------------------------------------------------------- alerts page
def alerts_page() -> None:
    report = api_get("/api/v1/alerts/stockout", horizon=ALERT_HORIZON)
    alerts = report["alerts"]
    summary = report["summary"]
    as_of = pretty_date(report["generated_for_date"])

    hero(
        "Operations",
        "Stockout risk overview",
        "A prioritized reorder plan for every product, built from the latest demand forecast.",
        date_chip(f"Forecast as of {as_of} · {ALERT_HORIZON}-day horizon"),
    )

    metric_grid(
        [
            metric_card("Critical stockout risk", str(summary["critical"]), "SKUs", "Runs out before delivery or inside safety buffer", "red"),
            metric_card("Low stock", str(summary["low"]), "SKUs", "At or below the reorder point", "amber"),
            metric_card("Healthy stock", str(summary["healthy"]), "SKUs", "Above the reorder point", "green"),
            metric_card("Units to reorder", f"{summary['total_recommended_units']:,}", "units", f"Across {summary['needs_reorder']} recommended orders", "blue"),
        ]
    )

    section_head("Prioritized reorder plan", "Critical products appear first, then low stock, then healthy stock.")
    filter_col, meta_col = st.columns([3, 2], vertical_alignment="center")
    with filter_col:
        selected_filter = st.segmented_control(
            "Filter alerts",
            ["All", "Critical", "Low stock", "Healthy"],
            default="All",
            required=True,
            label_visibility="collapsed",
            key="alerts_filter",
        )
    filter_code = {"All": None, "Critical": "critical", "Low stock": "low", "Healthy": "healthy"}.get(
        selected_filter or "All"
    )
    filtered = [item for item in alerts if filter_code is None or item["status_code"] == filter_code]
    page_key = f"alerts_{filter_code or 'all'}"
    page_items, page_num, total_pages, start = paginate(filtered, page_key)
    if filtered:
        scope = f"{selected_filter} SKUs" if filter_code else "SKUs"
        range_text = f"Showing {start + 1}–{start + len(page_items)} of {len(filtered)} {scope}"
    else:
        range_text = "Showing 0 SKUs"
    with meta_col:
        render(f'<div class="table-meta">{range_text} · sorted by urgency</div>')

    if page_items:
        render(alerts_table_html(page_items))
        pagination_controls(page_key, page_num, total_pages)
    else:
        st.info("No products match this filter.")
    render(
        f"""
        <div class="table-note">
          Stock cover compares on-hand units with forecast demand. The bar shows cover against the reorder-point
          cover (lead time + safety days). Reorder point = lead-time demand + safety stock. Recommended order
          covers the supplier lead time plus a {int(report["order_cycle_days"])}-day order cycle.
        </div>
        """
    )

    adjust_col, policy_col = st.columns([1.35, 1], gap="medium")
    alert_by_sku = {item["sku"]: item for item in alerts}
    options = [item["sku"] for item in alerts]

    with adjust_col:
        with st.container(border=True):
            render(
                """
                <div class="panel-title">Adjust stock settings</div>
                <div class="panel-sub">Change on-hand stock, lead time or safety cover. The alert plan updates as soon as you save.</div>
                """
            )
            chosen_sku = st.selectbox(
                "Product",
                options,
                format_func=lambda sku: f"{alert_by_sku[sku]['product_name']} · {sku}",
                key="alert_adjust_sku",
            )
            chosen = alert_by_sku[chosen_sku]
            stamp = f"{chosen['updated_at']}_{chosen['current_stock']}_{chosen['lead_time_days']}_{chosen['safety_stock_days']}"
            cols = st.columns(3, gap="small")
            with cols[0]:
                stock_value = st.number_input(
                    "On-hand stock",
                    min_value=0,
                    max_value=10_000_000,
                    value=int(chosen["current_stock"]),
                    step=10,
                    key=f"alert_stock_{chosen_sku}_{stamp}",
                    help="Units currently available in the store or warehouse.",
                )
            with cols[1]:
                lead_value = st.number_input(
                    "Lead time (days)",
                    min_value=0,
                    max_value=60,
                    value=int(chosen["lead_time_days"]),
                    step=1,
                    key=f"alert_lead_{chosen_sku}_{stamp}",
                    help="Days from placing an order until new stock arrives.",
                )
            with cols[2]:
                safety_value = st.number_input(
                    "Safety stock (days)",
                    min_value=0,
                    max_value=60,
                    value=int(chosen["safety_stock_days"]),
                    step=1,
                    key=f"alert_safety_{chosen_sku}_{stamp}",
                    help="Buffer stock measured in days of forecast demand.",
                )
            if st.button("Update inventory", type="primary", width="stretch", key="alert_update_btn"):
                try:
                    api_put(
                        f"/api/v1/inventory/{chosen_sku}",
                        {
                            "current_stock": int(stock_value),
                            "lead_time_days": int(lead_value),
                            "safety_stock_days": int(safety_value),
                        },
                    )
                except ApiError as exc:
                    st.error(str(exc))
                else:
                    st.session_state["flash"] = f"Stock settings saved for {chosen['product_name']}."
                    st.cache_data.clear()
                    st.rerun()

    with policy_col:
        with st.container(border=True):
            render(
                """
                <div class="panel-title">How status is decided</div>
                <div class="policy-row">
                  <span class="pill critical">Critical</span>
                  <p>Stock runs out within the supplier lead time, or on-hand stock is at or below the safety buffer.</p>
                </div>
                <div class="policy-row">
                  <span class="pill low">Low stock</span>
                  <p>On-hand stock is above the critical line but at or below the reorder point. Order soon.</p>
                </div>
                <div class="policy-row">
                  <span class="pill healthy">Healthy</span>
                  <p>On-hand stock is above the reorder point. No order is needed today.</p>
                </div>
                <div class="formula-box">
                  <b>Reorder point</b> = ceil(lead-time demand + safety stock units)<br>
                  <b>Order up to</b> = lead time + 14-day order cycle + safety stock<br>
                  <b>Order quantity</b> = order-up-to level − on-hand stock
                </div>
                """
            )


# --------------------------------------------------------------------------- forecast helpers
def forecast_chart(history: list[dict[str, Any]], forecast: list[dict[str, Any]]) -> go.Figure:
    hist = pd.DataFrame(history)
    fc = pd.DataFrame(forecast)
    hist["date"] = pd.to_datetime(hist["date"])
    fc["date"] = pd.to_datetime(fc["date"])
    hist = hist.sort_values("date")
    fc = fc.sort_values("date")

    bridge_date = hist["date"].iloc[-1]
    bridge_value = float(hist["units_sold"].iloc[-1])
    fc_dates = pd.concat([pd.Series([bridge_date]), fc["date"]], ignore_index=True)
    fc_point = pd.concat([pd.Series([bridge_value]), fc["predicted_units"]], ignore_index=True)
    fc_low = pd.concat([pd.Series([bridge_value]), fc["lower_bound"]], ignore_index=True)
    fc_high = pd.concat([pd.Series([bridge_value]), fc["upper_bound"]], ignore_index=True)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(fc_dates) + list(fc_dates[::-1]),
            y=list(fc_high) + list(fc_low[::-1]),
            fill="toself",
            fillcolor="rgba(16,185,129,0.14)",
            line=dict(width=0),
            hoverinfo="skip",
            name="80% prediction range",
            legendrank=3,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hist["date"],
            y=hist["units_sold"],
            mode="lines",
            name="Actual sales",
            line=dict(color=COLORS["navy"], width=2.4),
            fill="tozeroy",
            fillcolor="rgba(11,31,42,0.055)",
            hovertemplate="%{x|%b %d}<br>Actual sales: <b>%{y:,.0f}</b> units<extra></extra>",
            legendrank=1,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc_dates,
            y=fc_point,
            mode="lines+markers",
            name="Forecast",
            line=dict(color=COLORS["green"], width=3),
            marker=dict(color="#FFFFFF", size=4.5, line=dict(color=COLORS["green"], width=1.6)),
            customdata=list(zip(fc_low, fc_high)),
            hovertemplate=(
                "%{x|%b %d}<br>Forecast: <b>%{y:.1f}</b> units"
                "<br>80% range: %{customdata[0]:.0f}–%{customdata[1]:.0f}<extra></extra>"
            ),
            legendrank=2,
        )
    )

    boundary = bridge_date + (fc["date"].iloc[0] - bridge_date) / 2
    fig.add_shape(
        type="line",
        x0=boundary,
        x1=boundary,
        y0=0,
        y1=1,
        yref="paper",
        line=dict(color="#94ABB9", width=1, dash="dot"),
        layer="below",
    )
    fig.add_annotation(
        x=boundary,
        y=1.075,
        yref="paper",
        text="Forecast starts",
        showarrow=False,
        xanchor="left",
        xshift=6,
        font=dict(family=PLOTLY_FONT, size=11, color="#607A8E"),
    )
    fig.update_layout(
        template=None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=58, r=22, t=62, b=42),
        height=440,
        font=dict(family=PLOTLY_FONT, size=12, color="#2C4A5E"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.135,
            xanchor="left",
            x=0.01,
            font=dict(size=12, color="#2C4A5E"),
            bgcolor="rgba(0,0,0,0)",
            itemwidth=30,
        ),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="#0B1F2A", bordercolor="#0B1F2A", font=dict(family=PLOTLY_FONT, color="#FFFFFF", size=12)),
        xaxis=dict(
            showgrid=False,
            showline=True,
            linecolor="#D5E2E8",
            tickformat="%b %d",
            ticks="outside",
            tickcolor="rgba(0,0,0,0)",
            tickfont=dict(color="#607A8E", size=11),
            nticks=9,
            title=None,
            rangeslider=dict(visible=False),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor=COLORS["grid"],
            zeroline=False,
            showline=False,
            rangemode="tozero",
            tickfont=dict(color="#607A8E", size=11),
            title=dict(text="Units sold", font=dict(size=11, color="#607A8E")),
        ),
    )
    return fig


def forecast_guidance_html(data: dict[str, Any]) -> str:
    inv = data["inventory"]
    code = inv["status_code"]
    days = float(inv["days_until_stockout"])
    qty = int(inv["recommended_order_quantity"])
    rop = int(inv["reorder_point"])
    lead = int(inv["lead_time_days"])
    safety = int(inv["safety_stock_days"])

    if code == "critical" and days <= lead:
        action = (
            f"Stock runs out in about {fmt_days(days)}, before a {lead}-day delivery can arrive. "
            "Place the order now and ask for expedited delivery or use a backup supplier."
        )
    elif code == "critical":
        action = (
            "Stock is at or below the safety buffer. Place the order now to restore cover "
            "above the reorder point."
        )
    elif code == "low":
        action = (
            f"Stock is at or below the reorder point of {rop:,} units. Place the order now so "
            "it arrives before stock runs out."
        )
    else:
        action = (
            f"Stock is above the reorder point of {rop:,} units. No order is needed today; "
            "review again as new sales arrive."
        )

    headline = f"Order {qty:,} units now" if qty > 0 else "No order needed today"
    stockout_text = f"{pretty_date(inv['estimated_stockout_date'])} · {fmt_days(days)}"
    return (
        f'<div class="panel-title">Reorder guidance</div>'
        f'<div class="guidance-status"><span class="pill {code}">{esc(inv["status"])}</span></div>'
        f'<div class="order-headline">{esc(headline)}</div>'
        f'<p class="guidance-text">{esc(action)}</p>'
        f'<div class="kv-row"><span>Estimated stockout</span><span>{esc(stockout_text)}</span></div>'
        f'<div class="kv-row"><span>Lead-time demand</span><span>{float(inv["lead_time_demand"]):,.0f} units over {lead} days</span></div>'
        f'<div class="kv-row"><span>Safety stock</span><span>{safety} days · {float(inv["safety_stock_units"]):,.0f} units</span></div>'
        f'<div class="kv-row"><span>Reorder point</span><span>{rop:,} units</span></div>'
        f'<div class="kv-row"><span>Order-up-to level</span><span>{int(inv["order_up_to"]):,} units</span></div>'
        f'<div class="kv-row"><span>Order cycle</span><span>{int(inv["order_cycle_days"])} days</span></div>'
    )


# --------------------------------------------------------------------------- forecast page
def forecast_page() -> None:
    product_payload = api_get("/api/v1/products")
    products = product_payload["products"]
    product_by_sku = {item["sku"]: item for item in products}
    sku_options = [item["sku"] for item in products]

    with st.container(border=True):
        render('<span class="glass-marker" aria-hidden="true"></span>')
        select_col, horizon_col, spacer = st.columns([3.4, 1.45, 1.15], vertical_alignment="bottom")
        with select_col:
            selected_sku = st.selectbox(
                "Product",
                sku_options,
                format_func=lambda sku: f"{product_by_sku[sku]['product_name']}  ·  {sku}  ·  {product_by_sku[sku]['category']}",
                key="forecast_sku",
            )
        with horizon_col:
            horizon = st.segmented_control(
                "Forecast horizon",
                [14, 30],
                default=14,
                format_func=lambda value: f"Next {value} days",
                required=True,
                key="forecast_horizon",
            )
    horizon = int(horizon or 14)
    data = api_get(f"/api/v1/products/{selected_sku}/forecast", horizon=horizon)
    inv = data["inventory"]
    summary = data["summary"]
    code = inv["status_code"]
    days = float(inv["days_until_stockout"])
    qty = int(inv["recommended_order_quantity"])

    hero(
        f"Forecast explorer · {data['sku']}",
        data["product_name"],
        f"{data['category']} · Data through {pretty_date(data['as_of'])} · {data['model_label']}",
        f'<span class="pill {code}">{esc(inv["status"])}</span>',
    )

    metric_grid(
        [
            metric_card(f"Next {horizon} days", f"{summary['forecast_total_units']:,.0f}", "units", "Total forecast demand", "blue"),
            metric_card(
                "Avg daily demand",
                f"{summary['forecast_avg_daily']:.1f}",
                "units/day",
                f"{summary['history_avg_daily_30d']:.1f}/day actual over last 30 days",
                "neutral",
            ),
            metric_card(
                "Stock cover",
                days_value(days),
                "days",
                f"Runs out around {pretty_date(inv['estimated_stockout_date'], short=True)}",
                STATUS_TONE.get(code, "neutral"),
            ),
            metric_card(
                "Reorder point",
                f"{int(inv['reorder_point']):,}",
                "units",
                "Order at or below this level",
                "neutral",
            ),
            metric_card(
                "Order now",
                f"{qty:,}",
                "units",
                "Lead time + 14-day cycle" if qty > 0 else "No order needed today",
                STATUS_TONE.get(code, "neutral") if qty > 0 else "green",
            ),
        ],
        five=True,
    )

    section_head(
        "Past sales vs forecast",
        f"Last {data['history_days']} days of actual sales and the next {horizon} days of predicted demand.",
    )
    figure = forecast_chart(data["history"], data["forecast"])
    st.plotly_chart(
        figure,
        width="stretch",
        theme=None,
        config={"displayModeBar": False, "responsive": True},
    )
    render(
        """
        <div class="footnote">
          Shaded area is the 80% prediction range. Forecasts assume no unconfirmed future promotions;
          holidays come from the calendar. Past dates are cleaned actual sales.
        </div>
        """
    )

    guidance_col, settings_col = st.columns([1.22, 1], gap="medium")
    with guidance_col:
        with st.container(border=True):
            render(forecast_guidance_html(data))
    with settings_col:
        with st.container(border=True):
            render(
                """
                <div class="panel-title">Inventory settings</div>
                <div class="panel-sub">Update stock, lead time or safety cover. The status and reorder guidance refresh at once.</div>
                """
            )
            stamp = f"{inv['current_stock']}_{inv['lead_time_days']}_{inv['safety_stock_days']}"
            stock_value = st.number_input(
                "On-hand stock (units)",
                min_value=0,
                max_value=10_000_000,
                value=int(inv["current_stock"]),
                step=10,
                key=f"fc_stock_{selected_sku}_{horizon}_{stamp}",
                help="Units currently available in the store or warehouse.",
            )
            cols = st.columns(2, gap="small")
            with cols[0]:
                lead_value = st.number_input(
                    "Supplier lead time (days)",
                    min_value=0,
                    max_value=60,
                    value=int(inv["lead_time_days"]),
                    step=1,
                    key=f"fc_lead_{selected_sku}_{horizon}_{stamp}",
                )
            with cols[1]:
                safety_value = st.number_input(
                    "Safety stock (days)",
                    min_value=0,
                    max_value=60,
                    value=int(inv["safety_stock_days"]),
                    step=1,
                    key=f"fc_safety_{selected_sku}_{horizon}_{stamp}",
                )
            if st.button("Update inventory", type="primary", width="stretch", key=f"fc_update_{selected_sku}_{horizon}"):
                try:
                    api_put(
                        f"/api/v1/inventory/{selected_sku}",
                        {
                            "current_stock": int(stock_value),
                            "lead_time_days": int(lead_value),
                            "safety_stock_days": int(safety_value),
                        },
                    )
                except ApiError as exc:
                    st.error(str(exc))
                else:
                    st.session_state["flash"] = f"Stock settings saved for {data['product_name']}."
                    st.cache_data.clear()
                    st.rerun()


# --------------------------------------------------------------------------- upload page
def upload_result_html(result: dict[str, Any]) -> str:
    quality = result.get("data_quality", {})
    tiles = [
        ("Rows received", f"{int(result['rows_received']):,}", f"{int(result['rows_cleaned']):,} after cleaning"),
        ("Products", f"{int(result['sku_count'])}", f"{int(quality.get('days_per_sku', 0))} days per SKU"),
        ("Date range", f"{pretty_date(result['start_date'], short=True)} – {pretty_date(result['end_date'], short=True)}", f"{int(quality.get('missing_dates_filled', 0))} missing dates filled"),
        ("Selected model", short_model_name(result["best_model_label"]), f"RMSE {result['metrics'][result['best_model']]['rmse']:.2f} · MAE {result['metrics'][result['best_model']]['mae']:.2f}"),
    ]
    tiles_html = "".join(
        f'<div class="mini-tile"><div class="mini-label">{esc(label)}</div>'
        f'<div class="mini-value">{esc(value)}</div><div class="mini-note">{esc(note)}</div></div>'
        for label, value, note in tiles
    )
    outliers = int(quality.get("outliers_capped", 0))
    duplicates = int(quality.get("duplicate_rows_merged", 0))
    zeros = int(quality.get("zero_sales_days", 0))
    return (
        f'<div class="upload-result">'
        f'<div class="panel-title">Latest upload summary</div>'
        f'<div class="panel-sub">{esc(result["message"])} Trained {esc(pretty_date(result["model_trained_at"]))}.</div>'
        f'<div class="mini-grid">{tiles_html}</div>'
        f'<div class="footnote on-card">Data checks: {outliers} extreme outlier(s) capped, {duplicates} duplicate row(s) merged, '
        f'{zeros} real zero-sales day(s) kept.</div>'
        f"</div>"
    )


def upload_page() -> None:
    hero(
        "Data operations",
        "Upload sales & retrain",
        "Replace the sales history with your own CSV. DemandSense validates every row, cleans the data, compares all three models and refits the winner.",
        date_chip("CSV · max 10 MB · at least 120 days per SKU"),
    )

    left, right = st.columns([1.18, 1], gap="medium")
    with left:
        with st.container(border=True):
            render('<div class="panel-title">Upload a sales CSV</div><div class="panel-sub">Choose a UTF-8 CSV file. You can preview it before training starts.</div>')
            uploaded = st.file_uploader("Sales CSV file", type=["csv"], label_visibility="collapsed", key="sales_upload")
            content: bytes | None = None
            if uploaded is not None:
                content = uploaded.getvalue()
                size_kb = len(content) / 1024.0
                if len(content) > MAX_UPLOAD_BYTES:
                    st.error(f"This file is {size_kb / 1024.0:.1f} MB. The maximum upload size is 10 MB.")
                elif len(content) == 0:
                    st.error("This file is empty. Choose a CSV with a header row and sales rows.")
                else:
                    try:
                        preview = pd.read_csv(io.BytesIO(content), nrows=8)
                        st.caption(f"Preview of {uploaded.name} · {size_kb:.1f} KB · first {len(preview)} row(s)")
                        st.dataframe(preview, width="stretch", hide_index=True, height="auto")
                    except Exception:
                        st.info("A preview is not available. The server will return a clear validation message when you validate the file.")
                    if st.button("Validate and retrain", type="primary", width="stretch", key="upload_train_btn"):
                        try:
                            with st.spinner("Validating data and starting training..."):
                                api_upload(content, uploaded.name)
                        except ApiError as exc:
                            st.error(str(exc))
                        else:
                            wait_for_training()
            download_col, note_col = st.columns([1, 1.15], vertical_alignment="center")
            with download_col:
                template = pd.DataFrame(
                    [
                        ("2026-01-01", "DEMO-001", "Demo Sparkling Water", "Beverages", 24, 0),
                        ("2026-01-02", "DEMO-001", "Demo Sparkling Water", "Beverages", 26, 0),
                        ("2026-01-03", "DEMO-001", "Demo Sparkling Water", "Beverages", 34, 1),
                        ("2026-01-04", "DEMO-001", "Demo Sparkling Water", "Beverages", 31, 0),
                        ("2026-01-05", "DEMO-001", "Demo Sparkling Water", "Beverages", 22, 0),
                        ("2026-01-06", "DEMO-001", "Demo Sparkling Water", "Beverages", 25, 0),
                    ],
                    columns=["date", "sku", "product_name", "category", "units_sold", "promotion"],
                ).to_csv(index=False)
                st.download_button(
                    "Download CSV template",
                    data=template,
                    file_name="demandsense_sales_template.csv",
                    mime="text/csv",
                    width="stretch",
                    key="download_template",
                )
            with note_col:
                render('<div class="footnote on-card" style="margin-top:0;">Uploading replaces the current sales file and retrains the model. Saved stock settings for existing SKUs stay the same.</div>')

    with right:
        with st.container(border=True):
            render(
                """
                <div class="panel-title">Expected CSV format</div>
                <div class="panel-sub">Column names are case-insensitive. Spaces become underscores (for example, <b>Units Sold</b> becomes <b>units_sold</b>).</div>
                <div class="table-card" style="margin-top:.15rem; box-shadow:none;">
                  <table class="ds-table">
                    <thead><tr><th>Column</th><th>Required</th><th>Rule</th></tr></thead>
                    <tbody>
                      <tr><td><b>date</b></td><td>Yes</td><td>Any date pandas can read; YYYY-MM-DD is best.</td></tr>
                      <tr><td><b>sku</b></td><td>Yes</td><td>Product code. Trimmed and uppercased.</td></tr>
                      <tr><td><b>units_sold</b></td><td>Yes</td><td>Number, zero or more. Rounded to whole units.</td></tr>
                      <tr><td><b>product_name</b></td><td>No</td><td>Display name. Defaults to the SKU.</td></tr>
                      <tr><td><b>category</b></td><td>No</td><td>Defaults to “Uncategorized”.</td></tr>
                      <tr><td><b>promotion</b></td><td>No</td><td>0/1 or true/false. Defaults to 0.</td></tr>
                    </tbody>
                  </table>
                </div>
                <div class="check-list">
                  <div class="check-row"><span class="check-mark">✓</span><span>At least <b>120 days of history for every SKU</b>; the newest data is the forecast origin.</span></div>
                  <div class="check-row"><span class="check-mark">✓</span><span>Missing dates are filled by time interpolation. Real zero-sales days stay zero.</span></div>
                  <div class="check-row"><span class="check-mark">✓</span><span>Duplicate SKU-date rows are summed. Extreme spikes above Q3 + 3×IQR are capped.</span></div>
                  <div class="check-row"><span class="check-mark">✓</span><span>New SKUs start with 0 stock, a 7-day lead time and 3 safety days. Update them from Alerts.</span></div>
                  <div class="check-row"><span class="check-mark">✓</span><span>Bad files return a readable error with row numbers and are never saved.</span></div>
                </div>
                """
            )

    result = st.session_state.get("upload_result")
    if result:
        render(upload_result_html(result))


# --------------------------------------------------------------------------- performance page
def model_table_html(metrics: dict[str, Any]) -> str:
    rows: list[str] = []
    for key, model in metrics["models"].items():
        is_best = key == metrics["best_model"]
        coverage = model.get("coverage_80")
        coverage_text = f"{coverage * 100:.1f}%" if coverage is not None else "—"
        best_tag = '<span class="best-tag">Best</span>' if is_best else ""
        rows.append(
            f'<tr class="{"best-row" if is_best else ""}">'
            f'<td><div class="prod-name">{esc(model["label"])}{best_tag}</div><div class="model-desc">{esc(model["description"])}</div></td>'
            f'<td class="num">{model["mae"]:.3f}</td>'
            f'<td class="num">{model["rmse"]:.3f}</td>'
            f'<td class="num">{model["mape"]:.2f}%</td>'
            f'<td class="num">{coverage_text}</td>'
            f'</tr>'
        )
    return (
        '<div class="table-card"><table class="ds-table"><thead><tr>'
        '<th>Model</th><th class="num">MAE (units)</th><th class="num">RMSE (units)</th>'
        '<th class="num">MAPE</th><th class="num">80% range coverage</th>'
        '</tr></thead><tbody>' + "".join(rows) + "</tbody></table></div>"
    )


def horizon_table_html(metrics: dict[str, Any]) -> str:
    rows: list[str] = []
    for key, model in metrics["models"].items():
        is_best = key == metrics["best_model"]
        best_tag = '<span class="best-tag">Best</span>' if is_best else ""
        h14 = model["horizon_14"]
        h30 = model["horizon_30"]
        rows.append(
            f'<tr class="{"best-row" if is_best else ""}">'
            f'<td><div class="prod-name">{esc(short_model_name(model["label"]))}{best_tag}</div></td>'
            f'<td class="num">{h14["rmse"]:.3f}</td>'
            f'<td class="num">{h14["mae"]:.3f}</td>'
            f'<td class="num">{h30["rmse"]:.3f}</td>'
            f'<td class="num">{h30["mae"]:.3f}</td>'
            f'</tr>'
        )
    return (
        '<div class="table-card has-gap"><table class="ds-table"><thead><tr>'
        '<th>Model</th><th class="num">14-day RMSE</th><th class="num">14-day MAE</th>'
        '<th class="num">30-day RMSE</th><th class="num">30-day MAE</th>'
        '</tr></thead><tbody>' + "".join(rows) + "</tbody></table></div>"
    )


def comparison_chart(metrics: dict[str, Any]) -> go.Figure:
    models = metrics["models"]
    keys = list(models.keys())
    names = [short_model_name(models[key]["label"]) for key in keys]
    colors = [COLORS["green"] if key == metrics["best_model"] else "#B7C9D3" for key in keys]
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("MAE · units per day", "RMSE · units per day", "MAPE · percent"),
        horizontal_spacing=0.1,
    )
    for column, (metric_key, suffix) in enumerate((("mae", ""), ("rmse", ""), ("mape", "%")), start=1):
        values = [float(models[key][metric_key]) for key in keys]
        fig.add_trace(
            go.Bar(
                x=names,
                y=values,
                marker=dict(color=colors, cornerradius=6),
                text=[f"{value:.2f}{suffix}" if suffix else f"{value:.2f}" for value in values],
                textposition="outside",
                textfont=dict(family=PLOTLY_FONT, size=12, color="#2C4A5E"),
                cliponaxis=False,
                hovertemplate="%{x}<br>" + metric_key.upper() + ": <b>%{y:.3f}</b><extra></extra>",
                showlegend=False,
                width=0.5,
            ),
            row=1,
            col=column,
        )
        fig.update_yaxes(
            row=1,
            col=column,
            showgrid=True,
            gridcolor=COLORS["grid"],
            zeroline=False,
            rangemode="tozero",
            tickfont=dict(color="#7A94A5", size=10.5),
            showline=False,
        )
        fig.update_xaxes(
            row=1,
            col=column,
            showgrid=False,
            showline=False,
            tickfont=dict(color="#2C4A5E", size=12),
        )
    fig.update_layout(
        template=None,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=355,
        margin=dict(l=14, r=20, t=58, b=48),
        font=dict(family=PLOTLY_FONT, size=12, color="#2C4A5E"),
        bargap=0.38,
    )
    for annotation in fig.layout.annotations:
        annotation.font = dict(family=PLOTLY_FONT, size=12.5, color="#607A8E")
    return fig


def performance_page() -> None:
    metrics = api_get("/api/v1/models/comparison")
    models = metrics["models"]
    best = models[metrics["best_model"]]
    split = metrics["split"]
    data = metrics["data"]

    hero(
        "Model health",
        "Forecast accuracy",
        "All models are scored on the same chronological holdout. The winner is picked by 30-day RMSE, then refit on all cleaned sales.",
        date_chip(f"Holdout {pretty_date(split['test_start'], short=True)} – {pretty_date(split['test_end'])}"),
    )

    coverage = best.get("coverage_80")
    coverage_value = f"{coverage * 100:.1f}%" if coverage is not None else "n/a"
    interval_model = metrics["best_model"] if metrics["best_model"] != "moving_average" else ("xgboost" if "xgboost" in models else None)
    raw_cov = models[interval_model].get("raw_coverage_80") if interval_model else None
    metric_grid(
        [
            metric_card("Selected model", short_model_name(metrics["best_model_label"]), "", f"Lowest 30-day RMSE across {len(models)} models", "green"),
            metric_card("Holdout RMSE", f"{best['rmse']:.2f}", "units/day", f"MAE {best['mae']:.2f} units/day", "neutral"),
            metric_card("Holdout MAPE", f"{best['mape']:.1f}%", "", "Positive-sales days only; zeros kept in MAE/RMSE", "neutral"),
            metric_card("80% range coverage", coverage_value, "", f"Raw quantile range covered {raw_cov * 100:.1f}% before calibration" if raw_cov is not None else "Prediction range on holdout", "blue"),
        ]
    )

    section_head("Model comparison", "Lower values are better for MAE, RMSE and MAPE. Coverage should be close to 80%.")
    render(model_table_html(metrics))
    render(
        """
        <div class="table-note">
          MAPE is calculated on days with positive actual sales because percentage error is undefined on a zero base.
          Zero-sales days still count in MAE and RMSE. The baseline forecasts a flat 7-day mean with a ±1.2816 × RMSE
          interval; XGBoost and LightGBM use 10th/90th quantile models whose widths are calibrated on the holdout residuals.
        </div>
        """
    )

    section_head("Error by metric", "Green bars mark the selected model.")
    st.plotly_chart(
        comparison_chart(metrics),
        width="stretch",
        theme=None,
        config={"displayModeBar": False, "responsive": True},
    )

    section_head("Performance by horizon", "Short-horizon (14-day) and full-horizon (30-day) errors for every model.")
    render(horizon_table_html(metrics))

    split_col, data_col = st.columns(2, gap="medium")
    with split_col:
        with st.container(border=True):
            render(
                f"""
                <div class="panel-title">Chronological backtest</div>
                <div class="panel-sub">No random shuffling. Two forecast origins test true multi-step accuracy.</div>
                <div class="kv-row"><span>Strategy</span><span>{esc(split["strategy"])}</span></div>
                <div class="kv-row"><span>Holdout window</span><span>{esc(pretty_date(split["test_start"]))} – {esc(pretty_date(split["test_end"]))}</span></div>
                <div class="kv-row"><span>Forecast horizon</span><span>{int(split["forecast_horizon_days"])} days</span></div>
                <div class="kv-row"><span>Evaluation origins</span><span>{esc(", ".join(pretty_date(value) for value in split["evaluation_origins"]))}</span></div>
                <div class="kv-row"><span>Training rows scored</span><span>{int(split["evaluation_rows"]):,} forecast points</span></div>
                <div class="kv-row"><span>Final model fit</span><span>{int(metrics["training_rows_final"]):,} rows · all cleaned data</span></div>
                """
            )
    with data_col:
        with st.container(border=True):
            render(
                f"""
                <div class="panel-title">Data profile</div>
                <div class="panel-sub">What the cleaning pipeline did before training.</div>
                <div class="kv-row"><span>Products · history</span><span>{int(data["sku_count"])} SKUs · {int(data["days_per_sku"])} days each</span></div>
                <div class="kv-row"><span>Date range</span><span>{esc(pretty_date(data["start_date"]))} – {esc(pretty_date(data["end_date"]))}</span></div>
                <div class="kv-row"><span>Raw → clean rows</span><span>{int(data["raw_rows"]):,} → {int(data["clean_rows"]):,}</span></div>
                <div class="kv-row"><span>Missing dates filled</span><span>{int(data["missing_dates_filled"]):,}</span></div>
                <div class="kv-row"><span>Extreme outliers capped</span><span>{int(data["outliers_capped"]):,}</span></div>
                <div class="kv-row"><span>Zero-sales days kept</span><span>{int(data["zero_sales_days"]):,}</span></div>
                """
            )

    section_head("Feature set", "Every forecast uses the same recipe, built from data known before each forecast day.")
    chips = "".join(f'<span class="info-chip">{esc(feature)}</span>' for feature in metrics["features"])
    with st.container(border=True):
        render(
            f"""
            <span class="glass-marker" aria-hidden="true"></span>
            <div class="chip-row">{chips}</div>
            <div class="footnote on-card">
              sku_code identifies the product. Lag and rolling features use only earlier days. Calendar features
              (day of week, month, day of year, weekend, holiday) are known for future dates. Future promotions
              are assumed to be 0 because they are not confirmed yet.
            </div>
            """
        )


# --------------------------------------------------------------------------- error pages
def connection_error_page(message: str) -> None:
    hero("Connection problem", "Cannot reach the DemandSense API", "The dashboard needs the FastAPI service to load data and produce forecasts.")
    st.error(message)
    render('<div class="panel-title" style="margin-top:.8rem;">Start the API from the project folder</div>')
    st.code("python -m uvicorn api.main:app --host 127.0.0.1 --port 8000", language="bash")
    render(f'<div class="footnote">Current API address: <b>{esc(API_URL)}</b>. To use another address, set DEMANDSENSE_API_URL before starting Streamlit.</div>')


def model_missing_page(health: dict[str, Any]) -> None:
    hero("Setup needed", "No trained model yet", "Train the model or upload a sales CSV to start using alerts and forecasts.")
    if health.get("detail"):
        st.warning(health["detail"])
    render('<div class="panel-title" style="margin-top:.8rem;">Fastest setup</div>')
    st.code("python scripts/generate_data.py\npython scripts/train.py", language="bash")
    render('<div class="footnote">Then click <b>Refresh data</b> in the sidebar. You can also open <b>Upload & Retrain</b> and add your own sales CSV.</div>')


# --------------------------------------------------------------------------- main
def main() -> None:
    render(BG_SCENE)
    render(CSS + GLASS_CSS)
    page, health, health_error = render_sidebar()

    if health_error is not None:
        connection_error_page(health_error)
        return

    if health is None:
        connection_error_page("The API did not return a health response.")
        return

    if not health.get("model_ready") and page != "Upload & Retrain":
        model_missing_page(health)
        return

    show_flash()
    try:
        if page == "Stockout Alerts":
            alerts_page()
        elif page == "Forecast Explorer":
            forecast_page()
        elif page == "Upload & Retrain":
            upload_page()
        else:
            performance_page()
    except ApiError as exc:
        connection_error_page(str(exc))


if __name__ == "__main__":
    main()
