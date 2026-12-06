"""Dashboard UI components (HTML/CSS) styled like the SKNN mock-up."""
from __future__ import annotations

import streamlit as st

import config
from src.analysis import score_label

RING_COLORS = {"Acne": "#16A34A", "Pigmentation": "#F59E0B", "Hydration": "#2563EB",
               "Pores": "#0D9488", "Texture": "#7C3AED", "Fine Lines": "#EC4899"}
LABEL_COLORS = {"Excellent": "#16A34A", "Good": "#16A34A", "Moderate": "#F59E0B", "Needs Attention": "#DC2626"}
SEV_STYLE = {"Mild": ("#DCFCE7", "#15803D"), "Moderate": ("#FEF3C7", "#B45309"), "Severe": ("#FEE2E2", "#B91C1C")}
LEVEL_STYLE = {"Low": ("#DCFCE7", "#15803D"), "Medium": ("#FEF3C7", "#B45309"), "High": ("#FEE2E2", "#B91C1C")}
CONCERN_ICON = {"Acne": ("🔴", "#FEE2E2"), "Pigmentation": ("🟠", "#FEF3C7"), "Pores": ("💧", "#DBEAFE"),
                "Fine Lines": ("〰️", "#DCFCE7"), "Texture": ("🟣", "#EDE9FE"), "Hydration": ("💦", "#DBEAFE")}
PROFILE_ICON = {"Skin Type": "🧴", "Skin Age": "🎂", "Skin Tone": "🎨", "Oiliness (shine)": "✨", "Redness": "🌡️",
                "Tone Evenness": "⚖️", "Brightness": "💡", "Dark Marks": "⚫", "Acne Spots": "🔴"}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; }
:root { color-scheme: light; --sknn-bg:#F5F8FC; --sknn-surface:#FFFFFF; --sknn-border:#E5EAF2; --sknn-text:#0F172A; --sknn-muted:#64748B; }
.stApp { background: var(--sknn-bg); color: var(--sknn-text); }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.4rem; max-width: 1450px; }
section[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid #E5EAF2; min-width: 270px !important; max-width: 270px !important; }
section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }

div[data-testid="stVerticalBlockBorderWrapper"] { background: #FFFFFF; border: 1px solid #E5EAF2 !important; border-radius: 14px; box-shadow: 0 1px 3px rgba(15,23,42,.04); }
.card-title { font-size: 17px; font-weight: 600; color: #0F172A; margin: 0; }
.card-sub { font-size: 12.5px; color: #64748B; margin: 2px 0 12px 0; }
.page-title { font-size: 22px; font-weight: 700; color: #0F172A; margin: 0; }
.page-sub { font-size: 13px; color: #64748B; margin-bottom: 14px; }

.brand { display:flex; align-items:center; gap:10px; margin-bottom: 18px; }
.brand-logo { width:38px; height:38px; border-radius:11px; background:linear-gradient(135deg,#14B8A6,#2563EB); display:flex; align-items:center; justify-content:center; color:#fff; font-weight:700; font-size:18px; }
.brand-name { font-size:26px; font-weight:700; color:#1D4ED8; line-height:1; letter-spacing:1px; }
.brand-tag { font-size:11px; color:#475569; }

section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 4px; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label { padding: 10px 14px; border-radius: 10px; width: 100%; cursor: pointer; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label p { white-space: nowrap; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover { background:#F1F5F9; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) { background:#E8F0FE; color:#1D4ED8; font-weight:600; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child { display:none; }

.score-grid { display:grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
.score-tile { border:1px solid #E5EAF2; border-radius:12px; padding:14px 6px 12px; text-align:center; background:#fff; }
.ring { position:relative; width:92px; height:92px; margin:0 auto 6px; }
.ring svg { transform: rotate(-90deg); }
.ring .num { position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center; }
.ring .num b { font-size:25px; color:#0F172A; line-height:1; }
.ring .num span { font-size:11px; color:#64748B; }
.tile-name { font-size:13.5px; font-weight:600; color:#0F172A; }
.tile-label { font-size:13px; font-weight:600; }

.summary { display:flex; align-items:center; gap:28px; background:#EFF6FF; border:1px solid #DBEAFE; border-radius:12px; padding:14px 20px; margin-top:12px; }
.summary .k { font-size:13px; color:#475569; }
.summary .v { font-size:34px; font-weight:700; color:#1D4ED8; line-height:1.1; }
.summary .u { font-size:13px; color:#64748B; font-weight:400; }
.summary .sep { width:1px; align-self:stretch; background:#CBD5E1; }

.concern { display:flex; align-items:center; gap:12px; padding:12px 0; border-top:1px solid #EEF2F7; }
.concern:first-child { border-top:none; }
.concern .ic { width:34px; height:34px; border-radius:9px; display:flex; align-items:center; justify-content:center; font-size:15px; }
.concern .tx { flex:1; }
.concern .tx b { font-size:14px; color:#0F172A; }
.concern .tx div { font-size:12.5px; color:#64748B; }
.badge { padding:4px 16px; border-radius:20px; font-size:12px; font-weight:600; }

.legend { display:flex; flex-wrap:wrap; gap:14px; font-size:12px; color:#475569; margin-top:10px; }
.legend i { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:5px; }

.product { display:flex; gap:22px; align-items:center; padding:8px 4px; }
.product .pic { width:90px; height:120px; border-radius:12px; background:linear-gradient(160deg,#D1FAE5,#A7F3D0); display:flex; align-items:center; justify-content:center; font-size:42px; flex-shrink:0; }
.product h4 { margin:0 0 4px; font-size:16px; color:#0F172A; }
.product p { margin:0 0 8px; font-size:13px; color:#475569; }
.tag { display:inline-block; background:#E0F2FE; color:#0369A1; border-radius:12px; padding:2px 10px; font-size:11px; margin-right:6px; }

.pgrid { display:grid; grid-template-columns: repeat(3, 1fr); gap:10px; }
.ptile { border:1px solid #E5EAF2; border-radius:12px; padding:12px; background:#FAFCFF; }
.ptile .pk { font-size:11.5px; color:#64748B; }
.ptile .pv { font-size:18px; font-weight:700; color:#0F172A; margin-top:2px; }

table.zt { width:100%; border-collapse:collapse; font-size:13px; }
table.zt th { text-align:left; color:#64748B; font-weight:600; font-size:12px; padding:6px 8px; border-bottom:1px solid #E5EAF2; }
table.zt td { padding:9px 8px; border-bottom:1px solid #F1F5F9; color:#0F172A; }

.chip { display:inline-block; padding:3px 11px; border-radius:14px; font-size:12px; font-weight:600; margin:0 6px 6px 0; }
.bar { height:8px; background:#EEF2F7; border-radius:6px; overflow:hidden; }
.bar > div { height:100%; border-radius:6px; }
.insight { padding:8px 0 8px 14px; border-left:3px solid #2563EB; margin-bottom:8px; color:#334155; font-size:13.5px; background:#F8FBFF; border-radius:0 8px 8px 0; }

.note { background:#EFF6FF; border:1px solid #BFDBFE; border-radius:10px; padding:11px 16px; color:#334155; font-size:13px; }
.empty { text-align:center; padding:60px 20px; color:#64748B; }
.empty h3 { color:#0F172A; }
.routine li { margin-bottom:6px; font-size:14px; color:#334155; }

html[data-theme="dark"] { color-scheme:dark; }
html[data-theme="dark"] {
  --sknn-bg:#0E1117; --sknn-sidebar:#151B26; --sknn-surface:#1C2431;
  --sknn-raised:#222D3D; --sknn-text:#F1F5F9; --sknn-muted:#A8B3C5;
  --sknn-dim:#8290A5; --sknn-accent:#3B82F6; --sknn-border:#303B4B;
  --sknn-input:#202938;
}
html[data-theme="dark"] body,html[data-theme="dark"] [data-testid="stAppViewContainer"],html[data-theme="dark"] .stApp { background:#0E1117; color:#F1F5F9; }
html[data-theme="dark"] header[data-testid="stHeader"] { background:rgba(14,17,23,.86); }
html[data-theme="dark"] section[data-testid="stSidebar"] { background:#151B26; border-color:#303B4B; }
html[data-theme="dark"] div[data-testid="stVerticalBlockBorderWrapper"] { background:#1C2431; border-color:#303B4B !important; box-shadow:0 8px 24px rgba(0,0,0,.14); }
html[data-theme="dark"] .card-title,
html[data-theme="dark"] .page-title,
html[data-theme="dark"] .ring .num b,
html[data-theme="dark"] .tile-name,
html[data-theme="dark"] .concern .tx b,
html[data-theme="dark"] .product h4,
html[data-theme="dark"] .ptile .pv,
html[data-theme="dark"] table.zt td,
html[data-theme="dark"] .empty h3 { color:#F1F5F9; }
html[data-theme="dark"] .card-sub,
html[data-theme="dark"] .page-sub,
html[data-theme="dark"] .brand-tag,
html[data-theme="dark"] .ring .num span,
html[data-theme="dark"] .concern .tx div,
html[data-theme="dark"] .product p,
html[data-theme="dark"] .ptile .pk,
html[data-theme="dark"] table.zt th,
html[data-theme="dark"] .empty,
html[data-theme="dark"] .routine li { color:#AAB7C8; }
html[data-theme="dark"] .brand-name { color:#7FB0FF; }
html[data-theme="dark"] .score-tile,
html[data-theme="dark"] .ptile { background:#202938; border-color:#303B4B; }
html[data-theme="dark"] .summary,
html[data-theme="dark"] .insight,
html[data-theme="dark"] .note { background:#19283D; border-color:#30496B; color:#D6E4F5; }
html[data-theme="dark"] .summary .k,
html[data-theme="dark"] .summary .u,
html[data-theme="dark"] .legend { color:#AAB7C8; }
html[data-theme="dark"] .summary .v { color:#7FB0FF; }
html[data-theme="dark"] .bar { background:#303B4B; }
html[data-theme="dark"] table.zt td,
html[data-theme="dark"] table.zt th,
html[data-theme="dark"] .concern { border-color:#303B4B; }
html[data-theme="dark"] section[data-testid="stSidebar"] div[role="radiogroup"] > label { color:#D7DFEA; }
html[data-theme="dark"] section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover { background:#222D3D; }
html[data-theme="dark"] section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) { background:#1D3557; color:#9CC2FF; }
html[data-theme="dark"] [data-testid="stWidgetLabel"] p,
html[data-theme="dark"] [data-testid="stMarkdownContainer"] p,
html[data-theme="dark"] [data-testid="stCaptionContainer"] { color:#D7DFEA; }
html[data-theme="dark"] input,html[data-theme="dark"] textarea,html[data-theme="dark"] [data-baseweb="select"] > div { background:#202938; color:#F1F5F9; border-color:#3A4658; }
html[data-theme="dark"] [data-baseweb="popover"] > div,html[data-theme="dark"] [role="listbox"],html[data-theme="dark"] [data-baseweb="menu"] { background:#1C2431; color:#F1F5F9; }
html[data-theme="dark"] [role="option"]:hover { background:#303B4B; }
html[data-theme="dark"] .stButton button,html[data-theme="dark"] [data-testid="stDownloadButton"] button { border-color:#3A4658; color:#E7EDF6; background:#222D3D; }
html[data-theme="dark"] .stButton button:hover,html[data-theme="dark"] [data-testid="stDownloadButton"] button:hover { border-color:#3B82F6; color:#FFFFFF; }
html[data-theme="dark"] [data-testid="stFileUploader"] section { background:#202938; border-color:#3A4658; }
html[data-theme="dark"] [data-testid="stAlert"] { background:#1C2431; border-color:#3A4658; color:#E7EDF6; }
html[data-theme="dark"] [data-testid="stTabs"] [role="tab"] { color:#A8B3C5; }
html[data-theme="dark"] [data-testid="stTabs"] [role="tab"][aria-selected="true"] { color:#7FB0FF; }
html[data-theme="dark"] [data-testid="stExpander"] { background:#1C2431; border-color:#303B4B; }
html[data-theme="dark"] hr { border-color:#303B4B; }
html[data-theme="dark"] [data-testid="stDataFrame"],html[data-theme="dark"] [data-testid="stTable"] { background:#1C2431; color:#F1F5F9; }
html[data-theme="dark"] [data-testid="stMetric"] label,html[data-theme="dark"] [data-testid="stMetric"] [data-testid="stMetricDelta"] { color:#A8B3C5; }
html[data-theme="dark"] [data-testid="stAlert"] p,html[data-theme="dark"] [data-testid="stAlert"] div { color:#E7EDF6; }
html[data-theme="dark"] [data-testid="stFileUploader"] small,html[data-theme="dark"] [data-testid="stFileUploader"] span { color:#A8B3C5; }
html[data-theme="dark"] [data-testid="stExpander"] summary,html[data-theme="dark"] [data-testid="stExpander"] p { color:#E7EDF6; }
html[data-theme="dark"] [data-baseweb="input"] input,html[data-theme="dark"] [data-baseweb="textarea"] textarea { color:#F1F5F9; caret-color:#F1F5F9; }
html[data-theme="dark"] input::placeholder,html[data-theme="dark"] textarea::placeholder { color:#8290A5; opacity:1; }
html[data-theme="dark"] [data-baseweb="select"] [role="option"] { color:#E7EDF6; }
html[data-theme="dark"] [data-baseweb="select"] [aria-selected="true"] { background:#263B59; }
html[data-theme="dark"] button:focus-visible,input:focus-visible,textarea:focus-visible { outline:2px solid #3B82F6; outline-offset:2px; }
html[data-theme="dark"] .summary .sep { background:#3A4658; }
html[data-theme="dark"] .ring svg circle:first-child { stroke:#303B4B; }
html[data-theme="dark"] .tag { background:#19334F; color:#9CCBFF; }
html[data-theme="dark"] .product .pic { background:linear-gradient(160deg,#16433D,#176457); }
html[data-theme="dark"] .chip { color:#E7EDF6; }
@media (max-width: 720px) {
  .score-grid { grid-template-columns:repeat(2,minmax(0,1fr)); gap:9px; }
  .pgrid { grid-template-columns:repeat(2,minmax(0,1fr)); }
  .summary { gap:14px; padding:12px; flex-wrap:wrap; }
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
            f'<circle cx="50" cy="50" r="{r}" fill="none" stroke="#EEF2F7" stroke-width="8"/>'
            f'<circle cx="50" cy="50" r="{r}" fill="none" stroke="{color}" stroke-width="8" stroke-linecap="round" '
            f'stroke-dasharray="{c:.1f}" stroke-dashoffset="{off:.1f}"/></svg>'
            f'<div class="num"><b>{score}</b><span>/100</span></div></div>')


def score_grid(scores: dict):
    tiles = []
    for cat in config.CATEGORIES:
        s = scores.get(cat, 0)
        lab = score_label(s)
        tiles.append(f'<div class="score-tile">{_ring(s, RING_COLORS[cat])}<div class="tile-name">{cat}</div>'
                     f'<div class="tile-label" style="color:{LABEL_COLORS[lab]}">{lab}</div></div>')
    st.markdown(f'<div class="score-grid">{"".join(tiles)}</div>', unsafe_allow_html=True)


def summary_bar(skin_age, overall, history_scores=None):
    lab = score_label(overall)
    spark = ""
    pts = (history_scores or [])[-12:]
    if len(pts) >= 2:
        lo, hi = min(pts), max(pts)
        rng = max(hi - lo, 1)
        xs = [i * (160 / (len(pts) - 1)) for i in range(len(pts))]
        ys = [46 - (p - lo) / rng * 40 for p in pts]
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
        spark = (f'<svg width="170" height="52" viewBox="-4 -2 170 52"><polyline fill="none" stroke="#2563EB" '
                 f'stroke-width="2" points="{path}"/></svg>')
    st.markdown(
        f'<div class="summary"><div><div class="k">Skin Age</div><div class="v">{skin_age} <span class="u">years</span></div></div>'
        f'<div class="sep"></div><div><div class="k">Overall Skin Score</div>'
        f'<div class="v">{overall} <span class="u">/100 &nbsp;<b style="color:{LABEL_COLORS[lab]}">{lab}</b></span></div></div>'
        f'<div style="margin-left:auto">{spark}</div></div>', unsafe_allow_html=True)


def concerns_list(concerns: list):
    if not concerns:
        st.markdown('<div class="card-sub">No significant concerns detected. 🎉</div>', unsafe_allow_html=True)
        return
    rows = []
    for c in concerns:
        icon, bg = CONCERN_ICON.get(c["name"], ("•", "#F1F5F9"))
        b_bg, b_fg = SEV_STYLE[c["severity"]]
        rows.append(f'<div class="concern"><div class="ic" style="background:{bg}">{icon}</div>'
                    f'<div class="tx"><b>{c["name"]}</b><div>{c["text"]}</div></div>'
                    f'<span class="badge" style="background:{b_bg};color:{b_fg}">{c["severity"]}</span></div>')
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
        bg, fg = LEVEL_STYLE[r["level"]]
        focus = f' <span style="color:#64748B;font-size:11px">({r["focus"]})</span>' if r.get("focus") else ""
        body += (f'<tr><td><b>{r["zone"]}</b>{focus}</td><td>{r["acne"]}</td><td>{r["redness"]}%</td><td>{r["spots"]}%</td>'
                 f'<td>{r["pores"]}%</td><td>{r["lines"]}%</td>'
                 f'<td><span class="badge" style="background:{bg};color:{fg};padding:2px 12px">{r["level"]}</span></td></tr>')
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
            chips += (f'<div style="margin-bottom:10px"><div style="display:flex;justify-content:space-between;font-size:13px">'
                      f'<b style="color:#0F172A">{cat}</b><span style="color:#64748B">{len(items)} found · avg conf {avg:.2f}</span></div>'
                      f'<div class="bar"><div style="width:{min(100, avg * 100):.0f}%;background:{col}"></div></div></div>')
    st.markdown(chips, unsafe_allow_html=True)


def insights(items: list):
    st.markdown("".join(f'<div class="insight">{t}</div>' for t in items), unsafe_allow_html=True)


def legend():
    items = "".join(f'<span><i style="background:{col}"></i>{name}</span>' for name, col in config.CATEGORY_COLORS.items())
    st.markdown(f'<div class="legend">{items}</div>', unsafe_allow_html=True)


def product_card(step: dict, emoji="🧴"):
    tags = "".join(f'<span class="tag">{t}</span>' for t in step["tags"])
    focus = f' <span class="tag" style="background:#FEF3C7;color:#B45309">For {step["for"]}</span>' if step.get("for") else ""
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


