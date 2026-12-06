"""Dashboard UI components (HTML/CSS) styled like the SKNN mock-up."""
from __future__ import annotations

import streamlit as st

import config
from src.analysis import score_label

RING_COLORS = {"Acne": "#16A34A", "Pigmentation": "#F59E0B", "Hydration": "#2563EB",
               "Pores": "#0D9488", "Texture": "#7C3AED", "Fine Lines": "#EC4899"}
LABEL_COLORS = {"Excellent": "#16A34A", "Good": "#16A34A", "Moderate": "#F59E0B", "Needs Attention": "#DC2626"}
LABEL_CLASSES = {"Excellent": "lab-good", "Good": "lab-good", "Moderate": "lab-warn", "Needs Attention": "lab-bad"}
SEV_STYLE = {"Mild": ("#DCFCE7", "#15803D"), "Moderate": ("#FEF3C7", "#B45309"), "Severe": ("#FEE2E2", "#B91C1C")}
LEVEL_STYLE = {"Low": ("#DCFCE7", "#15803D"), "Medium": ("#FEF3C7", "#B45309"), "High": ("#FEE2E2", "#B91C1C")}
BADGE_CLASSES = {"Mild": "badge-good", "Low": "badge-good", "Moderate": "badge-warn", "Medium": "badge-warn",
                 "Severe": "badge-bad", "High": "badge-bad"}
CONCERN_ICON = {"Acne": ("🔴", "#FEE2E2"), "Pigmentation": ("🟠", "#FEF3C7"), "Pores": ("💧", "#DBEAFE"),
                "Fine Lines": ("〰️", "#DCFCE7"), "Texture": ("🟣", "#EDE9FE"), "Hydration": ("💦", "#DBEAFE")}
CONCERN_CLASS = {"Acne": "ic-acne", "Pigmentation": "ic-pigmentation", "Pores": "ic-pores",
                 "Fine Lines": "ic-finelines", "Texture": "ic-texture", "Hydration": "ic-hydration"}
PROFILE_ICON = {"Skin Type": "🧴", "Skin Age": "🎂", "Skin Tone": "🎨", "Oiliness (shine)": "✨", "Redness": "🌡️",
                "Tone Evenness": "⚖️", "Brightness": "💡", "Dark Marks": "⚫", "Acne Spots": "🔴"}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stApp {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

/* Theme tokens follow Streamlit's dynamic color-scheme on .stApp and sidebar
   so Light, Dark, and System themes switch cleanly without mixed surfaces. */
.stApp, section[data-testid="stSidebar"] {
  --sknn-bg: light-dark(#F5F8FC, #0E1117);
  --sknn-sidebar: light-dark(#FFFFFF, #151B26);
  --sknn-surface: light-dark(#FFFFFF, #1C2431);
  --sknn-raised: light-dark(#FAFCFF, #222D3D);
  --sknn-hover: light-dark(#F1F5F9, #222D3D);
  --sknn-input: light-dark(#FFFFFF, #202938);
  --sknn-text: light-dark(#0F172A, #F1F5F9);
  --sknn-text-body: light-dark(#334155, #CBD5E1);
  --sknn-muted: light-dark(#475569, #A8B3C5);
  --sknn-dim: light-dark(#64748B, #8290A5);
  --sknn-border: light-dark(#E5EAF2, #303B4B);
  --sknn-border-subtle: light-dark(#EEF2F7, #263142);
  --sknn-border-strong: light-dark(#CBD5E1, #3D4B5F);
  --sknn-accent: light-dark(#2563EB, #3B82F6);
  --sknn-accent-hover: light-dark(#1D4ED8, #2563EB);
  --sknn-accent-text: light-dark(#1D4ED8, #60A5FA);
  --sknn-accent-soft: light-dark(#E8F0FE, rgba(59, 130, 246, 0.16));
  --sknn-accent-soft-border: light-dark(transparent, rgba(59, 130, 246, 0.30));
  --sknn-accent-tint: light-dark(#EFF6FF, #162235);
  --sknn-accent-border: light-dark(#DBEAFE, #2A3F5F);
  --sknn-note-bg: light-dark(#EFF6FF, #162235);
  --sknn-note-border: light-dark(#BFDBFE, #2A3F5F);
  --sknn-brand: light-dark(#1D4ED8, #60A5FA);
  --sknn-track: light-dark(#EEF2F7, #2B3648);
  --sknn-sep: light-dark(#CBD5E1, #303B4B);
  --sknn-shadow: light-dark(rgba(15, 23, 42, 0.04), rgba(0, 0, 0, 0.28));
  --sknn-tag-bg: light-dark(#E0F2FE, rgba(59, 130, 246, 0.16));
  --sknn-tag-fg: light-dark(#0369A1, #93C5FD);
  --sknn-focus-bg: light-dark(#FEF3C7, rgba(245, 158, 11, 0.16));
  --sknn-focus-fg: light-dark(#B45309, #FCD34D);
  --sknn-pic-from: light-dark(#D1FAE5, #14332F);
  --sknn-pic-to: light-dark(#A7F3D0, #1B4842);
}

/* App shell & layout */
.stApp { background: var(--sknn-bg); color: var(--sknn-text); }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.4rem; max-width: 1450px; }

/* Sidebar */
section[data-testid="stSidebar"] {
  background: var(--sknn-sidebar);
  border-right: 1px solid var(--sknn-border);
}
section[data-testid="stSidebar"][aria-expanded="true"] {
  min-width: 270px;
  max-width: 270px;
}
section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
section[data-testid="stSidebar"] hr { border-color: var(--sknn-border); margin: 14px 0; }
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: var(--sknn-muted); }
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] strong { color: var(--sknn-text); }
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
  color: var(--sknn-muted);
  font-size: 13px;
  font-weight: 500;
}
section[data-testid="stSidebar"] [data-baseweb="input"],
section[data-testid="stSidebar"] [data-baseweb="base-input"] {
  background-color: var(--sknn-input);
  border-color: var(--sknn-border);
  color: var(--sknn-text);
  border-radius: 10px;
}
section[data-testid="stSidebar"] [data-baseweb="input"] input {
  color: var(--sknn-text);
  caret-color: var(--sknn-accent);
}

.brand { display: flex; align-items: center; gap: 11px; margin-bottom: 20px; padding: 2px 2px 0; }
.brand-logo {
  width: 38px; height: 38px; border-radius: 11px;
  background: linear-gradient(135deg, #14B8A6, #2563EB);
  box-shadow: 0 2px 10px light-dark(rgba(37, 99, 235, 0.22), rgba(59, 130, 246, 0.30));
  display: flex; align-items: center; justify-content: center;
  color: #FFFFFF; font-weight: 700; font-size: 18px; flex-shrink: 0;
}
.brand-name { font-size: 26px; font-weight: 700; color: var(--sknn-brand); line-height: 1; letter-spacing: 1px; }
.brand-tag { font-size: 11.5px; color: var(--sknn-muted); margin-top: 2px; }

/* Sidebar navigation */
section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 4px; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label {
  padding: 10px 14px;
  border-radius: 10px;
  width: 100%;
  cursor: pointer;
  border: 1px solid transparent;
  transition: background-color 140ms ease, border-color 140ms ease;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child { display: none; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label p {
  white-space: nowrap;
  color: var(--sknn-text-body);
  font-size: 14px;
  font-weight: 500;
  margin: 0;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
  background: var(--sknn-hover);
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover p {
  color: var(--sknn-text);
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
  background: var(--sknn-accent-soft);
  border-color: var(--sknn-accent-soft-border);
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
  color: var(--sknn-accent-text);
  font-weight: 600;
}

/* Cards & typography */
div[data-testid="stVerticalBlockBorderWrapper"],
div[data-testid="stLayoutWrapper"] > div[data-testid="stVerticalBlock"] {
  background: var(--sknn-surface);
  border: 1px solid var(--sknn-border);
  border-radius: 14px;
  box-shadow: 0 2px 8px var(--sknn-shadow);
}
.card-title,
.stApp [data-testid="stMarkdownContainer"] p.card-title { font-size: 17px; font-weight: 600; color: var(--sknn-text); margin: 0; }
.card-sub,
.stApp [data-testid="stMarkdownContainer"] p.card-sub { font-size: 12.5px; color: var(--sknn-dim); margin: 2px 0 12px 0; }
.page-title,
.stApp [data-testid="stMarkdownContainer"] p.page-title { font-size: 22px; font-weight: 700; color: var(--sknn-text); margin: 0; }
.page-sub,
.stApp [data-testid="stMarkdownContainer"] p.page-sub { font-size: 13px; color: var(--sknn-dim); margin-bottom: 14px; }

/* Score grid */
.score-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
.score-tile {
  border: 1px solid var(--sknn-border);
  border-radius: 12px;
  padding: 14px 6px 12px;
  text-align: center;
  background: light-dark(#FFFFFF, #202938);
}
.ring { position: relative; width: 92px; height: 92px; margin: 0 auto 6px; }
.ring svg { transform: rotate(-90deg); }
.ring-track { stroke: var(--sknn-track); }
.ring .num { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center; justify-content: center; }
.ring .num b { font-size: 25px; color: var(--sknn-text); line-height: 1; }
.ring .num span { font-size: 11px; color: var(--sknn-dim); }
.tile-name { font-size: 13.5px; font-weight: 600; color: var(--sknn-text); }
.tile-label { font-size: 13px; font-weight: 600; }
.lab-good { color: light-dark(#16A34A, #4ADE80); }
.lab-warn { color: light-dark(#F59E0B, #FBBF24); }
.lab-bad { color: light-dark(#DC2626, #F87171); }

/* Summary bar */
.summary {
  display: flex; align-items: center; gap: 28px;
  background: var(--sknn-accent-tint);
  border: 1px solid var(--sknn-accent-border);
  border-radius: 12px; padding: 14px 20px; margin-top: 12px;
}
.summary .k { font-size: 13px; color: var(--sknn-muted); }
.summary .v { font-size: 34px; font-weight: 700; color: var(--sknn-accent-text); line-height: 1.1; }
.summary .u { font-size: 13px; color: var(--sknn-dim); font-weight: 400; }
.summary .sep { width: 1px; align-self: stretch; background: var(--sknn-sep); }
.spark-line { stroke: var(--sknn-accent); }

/* Concerns & badges */
.concern { display: flex; align-items: center; gap: 12px; padding: 12px 0; border-top: 1px solid var(--sknn-border-subtle); }
.concern:first-child { border-top: none; }
.concern .ic { width: 34px; height: 34px; border-radius: 9px; display: flex; align-items: center; justify-content: center; font-size: 15px; flex-shrink: 0; }
.ic-acne { background: light-dark(#FEE2E2, rgba(239, 68, 68, 0.16)); }
.ic-pigmentation { background: light-dark(#FEF3C7, rgba(245, 158, 11, 0.16)); }
.ic-pores { background: light-dark(#DBEAFE, rgba(59, 130, 246, 0.16)); }
.ic-finelines { background: light-dark(#DCFCE7, rgba(34, 197, 94, 0.16)); }
.ic-texture { background: light-dark(#EDE9FE, rgba(139, 92, 246, 0.18)); }
.ic-hydration { background: light-dark(#DBEAFE, rgba(59, 130, 246, 0.16)); }
.ic-default { background: light-dark(#F1F5F9, #222D3D); }
.concern .tx { flex: 1; }
.concern .tx b { font-size: 14px; color: var(--sknn-text); }
.concern .tx div { font-size: 12.5px; color: var(--sknn-dim); }
.badge { padding: 4px 14px; border-radius: 20px; font-size: 12px; font-weight: 600; border: 1px solid transparent; display: inline-block; }
.badge-compact { padding: 2px 12px; }
.badge-good { background: light-dark(#DCFCE7, rgba(34, 197, 94, 0.15)); color: light-dark(#15803D, #4ADE80); border-color: light-dark(transparent, rgba(34, 197, 94, 0.28)); }
.badge-warn { background: light-dark(#FEF3C7, rgba(245, 158, 11, 0.15)); color: light-dark(#B45309, #FBBF24); border-color: light-dark(transparent, rgba(245, 158, 11, 0.28)); }
.badge-bad { background: light-dark(#FEE2E2, rgba(239, 68, 68, 0.16)); color: light-dark(#B91C1C, #FCA5A5); border-color: light-dark(transparent, rgba(239, 68, 68, 0.30)); }

.legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--sknn-muted); margin-top: 10px; }
.legend i { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 5px; }

/* Product recommendations */
.product { display: flex; gap: 22px; align-items: center; padding: 8px 4px; }
.product .pic {
  width: 90px; height: 120px; border-radius: 12px;
  background: linear-gradient(160deg, var(--sknn-pic-from), var(--sknn-pic-to));
  display: flex; align-items: center; justify-content: center; font-size: 42px; flex-shrink: 0;
}
.product h4 { margin: 0 0 4px; font-size: 16px; color: var(--sknn-text); }
.product p { margin: 0 0 8px; font-size: 13px; color: var(--sknn-muted); }
.tag { display: inline-block; background: var(--sknn-tag-bg); color: var(--sknn-tag-fg); border-radius: 12px; padding: 2px 10px; font-size: 11px; font-weight: 500; margin-right: 6px; }
.tag-focus { background: var(--sknn-focus-bg); color: var(--sknn-focus-fg); }

/* Skin profile grid */
.pgrid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
.ptile { border: 1px solid var(--sknn-border); border-radius: 12px; padding: 12px; background: var(--sknn-raised); }
.ptile .pk { font-size: 11.5px; color: var(--sknn-dim); }
.ptile .pv { font-size: 18px; font-weight: 700; color: var(--sknn-text); margin-top: 2px; }

/* Zone table */
table.zt { width: 100%; border-collapse: collapse; font-size: 13px; }
table.zt th { text-align: left; color: var(--sknn-dim); font-weight: 600; font-size: 12px; padding: 7px 8px; border-bottom: 1px solid var(--sknn-border); }
table.zt td { padding: 9px 8px; border-bottom: 1px solid var(--sknn-border-subtle); color: var(--sknn-text); }
.zt-focus { color: var(--sknn-dim); font-size: 11px; font-weight: 400; }

/* Detection summary & progress bars */
.det-row { margin-bottom: 10px; }
.det-head { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 4px; }
.det-cat { font-weight: 600; color: var(--sknn-text); }
.det-meta { color: var(--sknn-dim); }
.chip { display: inline-block; padding: 3px 11px; border-radius: 14px; font-size: 12px; font-weight: 600; margin: 0 6px 6px 0; }
.bar { height: 8px; background: var(--sknn-track); border-radius: 6px; overflow: hidden; }
.bar > div { height: 100%; border-radius: 6px; }

/* Insights, disclaimer, empty state, routine */
.insight {
  padding: 9px 12px 9px 14px;
  border-left: 3px solid var(--sknn-accent);
  margin-bottom: 8px;
  color: var(--sknn-text-body);
  font-size: 13.5px;
  background: light-dark(#F8FBFF, #162235);
  border-radius: 0 8px 8px 0;
}
.note {
  background: var(--sknn-note-bg);
  border: 1px solid var(--sknn-note-border);
  border-radius: 10px; padding: 11px 16px;
  color: var(--sknn-text-body); font-size: 13px;
}
.empty { text-align: center; padding: 60px 20px; color: var(--sknn-dim); }
.empty h3 { color: var(--sknn-text); }
.routine li { margin-bottom: 6px; font-size: 14px; color: var(--sknn-text-body); }

/* Streamlit native widgets & surfaces */
.stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stMarkdownContainer"] li { color: var(--sknn-text-body); }
.stApp [data-testid="stMarkdownContainer"] p { color: var(--sknn-text-body); }
.stApp [data-testid="stMarkdownContainer"] strong { color: var(--sknn-text); }
.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] p { color: var(--sknn-dim); }
.stApp hr { border-color: var(--sknn-border); }

/* Inputs & selects */
.stApp [data-baseweb="input"],
.stApp [data-baseweb="base-input"],
.stApp [data-baseweb="textarea"],
.stApp [data-baseweb="select"] > div {
  background-color: var(--sknn-input);
  border-color: var(--sknn-border);
  color: var(--sknn-text);
  border-radius: 10px;
}
.stApp [data-baseweb="input"] input,
.stApp [data-baseweb="textarea"] textarea {
  color: var(--sknn-text);
  caret-color: var(--sknn-accent);
}
.stApp input::placeholder,
.stApp textarea::placeholder {
  color: var(--sknn-dim);
  opacity: 1;
}

/* Buttons */
.stApp .stButton button[kind="secondary"],
.stApp [data-testid="stDownloadButton"] button[kind="secondary"],
.stApp [data-testid="stBaseButton-secondary"] {
  background-color: var(--sknn-raised);
  color: var(--sknn-text);
  border: 1px solid var(--sknn-border);
  border-radius: 10px;
  font-weight: 500;
  transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
}
.stApp .stButton button[kind="secondary"] p,
.stApp .stButton button[kind="secondary"] span,
.stApp [data-testid="stDownloadButton"] button[kind="secondary"] p,
.stApp [data-testid="stDownloadButton"] button[kind="secondary"] span,
.stApp [data-testid="stBaseButton-secondary"] p,
.stApp [data-testid="stBaseButton-secondary"] span {
  color: var(--sknn-text);
}
.stApp .stButton button[kind="secondary"]:hover,
.stApp [data-testid="stDownloadButton"] button[kind="secondary"]:hover,
.stApp [data-testid="stBaseButton-secondary"]:hover {
  background-color: var(--sknn-hover);
  border-color: var(--sknn-accent);
  color: var(--sknn-accent-text);
}
.stApp .stButton button[kind="secondary"]:hover p,
.stApp .stButton button[kind="secondary"]:hover span,
.stApp [data-testid="stDownloadButton"] button[kind="secondary"]:hover p,
.stApp [data-testid="stDownloadButton"] button[kind="secondary"]:hover span,
.stApp [data-testid="stBaseButton-secondary"]:hover p,
.stApp [data-testid="stBaseButton-secondary"]:hover span {
  color: var(--sknn-accent-text);
}
.stApp .stButton button[kind="primary"],
.stApp [data-testid="stDownloadButton"] button[kind="primary"],
.stApp [data-testid="stBaseButton-primary"] {
  background-color: var(--sknn-accent);
  border-color: var(--sknn-accent);
  color: #FFFFFF;
  border-radius: 10px;
  font-weight: 600;
}
.stApp .stButton button[kind="primary"] p,
.stApp .stButton button[kind="primary"] span,
.stApp [data-testid="stDownloadButton"] button[kind="primary"] p,
.stApp [data-testid="stDownloadButton"] button[kind="primary"] span,
.stApp [data-testid="stBaseButton-primary"] p,
.stApp [data-testid="stBaseButton-primary"] span {
  color: #FFFFFF;
}
.stApp .stButton button[kind="primary"]:hover,
.stApp [data-testid="stDownloadButton"] button[kind="primary"]:hover,
.stApp [data-testid="stBaseButton-primary"]:hover {
  background-color: var(--sknn-accent-hover);
  border-color: var(--sknn-accent-hover);
  color: #FFFFFF;
}

/* Tabs */
.stApp [data-testid="stTabs"] [role="tablist"] {
  border-bottom: 1px solid var(--sknn-border);
  gap: 6px;
}
.stApp [data-testid="stTabs"] [role="tab"] { color: var(--sknn-muted); font-weight: 500; }
.stApp [data-testid="stTabs"] [role="tab"]:hover { color: var(--sknn-text); }
.stApp [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
  color: var(--sknn-accent-text);
  font-weight: 600;
}
.stApp [data-testid="stTabs"] [data-baseweb="tab-highlight"] { background-color: var(--sknn-accent); }

/* File uploader & camera */
.stApp [data-testid="stFileUploader"] section,
.stApp [data-testid="stFileUploaderDropzone"] {
  background-color: var(--sknn-input);
  border: 1px dashed var(--sknn-border-strong);
  border-radius: 12px;
}
.stApp [data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--sknn-accent);
  background-color: var(--sknn-raised);
}
.stApp [data-testid="stFileUploader"] small,
.stApp [data-testid="stFileUploader"] span { color: var(--sknn-muted); }

/* Tables, dataframes, expanders & alerts */
.stApp [data-testid="stTable"] table { border-collapse: collapse; }
.stApp [data-testid="stTable"] th {
  background-color: var(--sknn-raised);
  color: var(--sknn-muted);
  border-color: var(--sknn-border);
  font-weight: 600;
}
.stApp [data-testid="stTable"] td {
  background-color: var(--sknn-surface);
  color: var(--sknn-text);
  border-color: var(--sknn-border-subtle);
}
.stApp [data-testid="stDataFrame"] {
  border: 1px solid var(--sknn-border);
  border-radius: 10px;
  overflow: hidden;
}
.stApp [data-testid="stExpander"] {
  background: var(--sknn-surface);
  border: 1px solid var(--sknn-border);
  border-radius: 12px;
}
.stApp [data-testid="stAlert"] { border-radius: 10px; }
.stApp [data-testid="stAlert"] p,
.stApp [data-testid="stAlert"] div { color: var(--sknn-text); }

@media (max-width: 720px) {
  .score-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 9px; }
  .pgrid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .summary { gap: 14px; padding: 12px; flex-wrap: wrap; }
}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def brand():
    st.sidebar.markdown(
        f'<div class="brand"><div class="brand-logo">◎</div><div><div class="brand-name">{config.APP_NAME}</div>'
        f'<div class="brand-tag">{config.APP_TAGLINE}</div></div></div>', unsafe_allow_html=True)


def page_header(title: str, subtitle: str = ""):
    st.markdown(f'<p class="page-title">{title}</p><p class="page-sub">{subtitle}</p>', unsafe_allow_html=True)


def card_title(title: str, sub: str = ""):
    st.markdown(f'<p class="card-title">{title}</p><p class="card-sub">{sub}</p>', unsafe_allow_html=True)


def _ring(score: int, color: str) -> str:
    r, c = 40, 2 * 3.14159 * 40
    off = c * (1 - score / 100)
    return (f'<div class="ring"><svg width="92" height="92" viewBox="0 0 100 100">'
            f'<circle class="ring-track" cx="50" cy="50" r="{r}" fill="none" stroke-width="8"/>'
            f'<circle cx="50" cy="50" r="{r}" fill="none" stroke="{color}" stroke-width="8" stroke-linecap="round" '
            f'stroke-dasharray="{c:.1f}" stroke-dashoffset="{off:.1f}"/></svg>'
            f'<div class="num"><b>{score}</b><span>/100</span></div></div>')


def score_grid(scores: dict):
    tiles = []
    for cat in config.CATEGORIES:
        s = scores.get(cat, 0)
        lab = score_label(s)
        lab_cls = LABEL_CLASSES[lab]
        tiles.append(f'<div class="score-tile">{_ring(s, RING_COLORS[cat])}<div class="tile-name">{cat}</div>'
                     f'<div class="tile-label {lab_cls}">{lab}</div></div>')
    st.markdown(f'<div class="score-grid">{"".join(tiles)}</div>', unsafe_allow_html=True)


def summary_bar(skin_age, overall, history_scores=None):
    lab = score_label(overall)
    lab_cls = LABEL_CLASSES[lab]
    spark = ""
    pts = (history_scores or [])[-12:]
    if len(pts) >= 2:
        lo, hi = min(pts), max(pts)
        rng = max(hi - lo, 1)
        xs = [i * (160 / (len(pts) - 1)) for i in range(len(pts))]
        ys = [46 - (p - lo) / rng * 40 for p in pts]
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
        spark = (f'<svg width="170" height="52" viewBox="-4 -2 170 52"><polyline class="spark-line" fill="none" '
                 f'stroke-width="2" points="{path}"/></svg>')
    st.markdown(
        f'<div class="summary"><div><div class="k">Skin Age</div><div class="v">{skin_age} <span class="u">years</span></div></div>'
        f'<div class="sep"></div><div><div class="k">Overall Skin Score</div>'
        f'<div class="v">{overall} <span class="u">/100 &nbsp;<b class="{lab_cls}">{lab}</b></span></div></div>'
        f'<div style="margin-left:auto">{spark}</div></div>', unsafe_allow_html=True)


def concerns_list(concerns: list):
    if not concerns:
        st.markdown('<div class="card-sub">No significant concerns detected. 🎉</div>', unsafe_allow_html=True)
        return
    rows = []
    for c in concerns:
        icon, _ = CONCERN_ICON.get(c["name"], ("•", "#F1F5F9"))
        ic_cls = CONCERN_CLASS.get(c["name"], "ic-default")
        b_cls = BADGE_CLASSES[c["severity"]]
        rows.append(f'<div class="concern"><div class="ic {ic_cls}">{icon}</div>'
                    f'<div class="tx"><b>{c["name"]}</b><div>{c["text"]}</div></div>'
                    f'<span class="badge {b_cls}">{c["severity"]}</span></div>')
    st.markdown("".join(rows), unsafe_allow_html=True)


def profile_grid(profile: dict):
    tiles = "".join(f'<div class="ptile"><div class="pk">{PROFILE_ICON.get(k, "•")} {k}</div><div class="pv">{v}</div></div>'
                    for k, v in profile.items())
    st.markdown(f'<div class="pgrid">{tiles}</div>', unsafe_allow_html=True)


def zone_table(rows: list):
    if not rows:
        st.caption("No zone data.")
        return
    body = ""
    for r in rows:
        b_cls = BADGE_CLASSES[r["level"]]
        focus = f' <span class="zt-focus">({r["focus"]})</span>' if r.get("focus") else ""
        body += (f'<tr><td><b>{r["zone"]}</b>{focus}</td><td>{r["acne"]}</td><td>{r["redness"]}%</td><td>{r["spots"]}%</td>'
                 f'<td>{r["pores"]}%</td><td>{r["lines"]}%</td>'
                 f'<td><span class="badge badge-compact {b_cls}">{r["level"]}</span></td></tr>')
    st.markdown('<table class="zt"><tr><th>Zone</th><th>Acne</th><th>Redness</th><th>Dark spots</th><th>Pores</th>'
                f'<th>Lines</th><th>Level</th></tr>{body}</table>', unsafe_allow_html=True)


def detection_summary(dets: list):
    if not dets:
        st.caption("No bounding-box detections.")
        return
    chips = ""
    for cat in config.CATEGORIES:
        items = [d for d in dets if d["category"] == cat]
        if items:
            col = config.CATEGORY_COLORS[cat]
            avg = sum(d["conf"] for d in items) / len(items)
            chips += (f'<div class="det-row"><div class="det-head">'
                      f'<span class="det-cat">{cat}</span><span class="det-meta">{len(items)} found · avg conf {avg:.2f}</span></div>'
                      f'<div class="bar"><div style="width:{min(100, avg * 100):.0f}%;background:{col}"></div></div></div>')
    st.markdown(chips, unsafe_allow_html=True)


def insights(items: list):
    st.markdown("".join(f'<div class="insight">{t}</div>' for t in items), unsafe_allow_html=True)


def legend():
    items = "".join(f'<span><i style="background:{col}"></i>{name}</span>' for name, col in config.CATEGORY_COLORS.items())
    st.markdown(f'<div class="legend">{items}</div>', unsafe_allow_html=True)


def product_card(step: dict, emoji="🧴"):
    tags = "".join(f'<span class="tag">{t}</span>' for t in step["tags"])
    focus = f' <span class="tag tag-focus">For {step["for"]}</span>' if step.get("for") else ""
    st.markdown(f'<div class="product"><div class="pic">{emoji}</div><div><h4>{step["name"]}</h4>'
                f'<p>{step["description"]}</p>{tags}{focus}</div></div>', unsafe_allow_html=True)


def routine_list(title: str, steps: list):
    items = "".join(f"<li>{s}</li>" for s in steps)
    st.markdown(f'<p class="card-title">{title}</p><ol class="routine">{items}</ol>', unsafe_allow_html=True)


def disclaimer():
    st.markdown(f'<div class="note">ⓘ &nbsp;<b>Note:</b> {config.DISCLAIMER}</div>', unsafe_allow_html=True)


def empty_state(msg: str = "No analysis yet", hint: str = ""):
    hint = hint or "Go to <b>Live Detection</b> or <b>Analysis</b> to scan a face (webcam, image or video)."
    st.markdown(f'<div class="empty"><h3>{msg}</h3><p>{hint}</p></div>', unsafe_allow_html=True)
