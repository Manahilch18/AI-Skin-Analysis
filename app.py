"""SKNN - AI Skin Analysis  |  run:  streamlit run app.py"""
from __future__ import annotations

import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

import config
from dashboard import components as ui
from src import history, labels
from src.analysis import SkinAnalyzer
from src.report import build_pdf

st.set_page_config(page_title="SKNN - AI Skin Analysis", page_icon="◎", layout="wide")
ui.inject_css()

PAGES = ["Dashboard", "Live Detection", "Analysis", "Recommendations", "Reports", "History", "Settings"]
ICONS = {"Dashboard": "▦", "Live Detection": "◉", "Analysis": "⌕", "Recommendations": "✦",
         "Reports": "▤", "History": "◷", "Settings": "⚙"}


@st.cache_resource(show_spinner="Loading AI models (first start can take a minute)...")
def get_analyzer() -> SkinAnalyzer:
    a = SkinAnalyzer()
    a.load()
    return a


analyzer = get_analyzer()
S = st.session_state
S.setdefault("result", None)
S.setdefault("image", None)
S.setdefault("client", "Guest")
S.setdefault("use_sam", True)
S.setdefault("page", "Dashboard")
S.setdefault("generated_at", None)
S.setdefault("live_proc", None)
S.setdefault("video_result", None)

# Navigation requests made from inside a page are applied BEFORE the nav widget is created
# (Streamlit forbids changing a widget's key after it exists).
if "_goto" in S:
    S["page"] = S.pop("_goto")


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def decode_upload(file) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(file.getvalue(), np.uint8), cv2.IMREAD_COLOR)


def goto(page: str):
    S["_goto"] = page
    st.rerun()


def store_result(res: dict, save: bool = True):
    S.result, S.image, S.generated_at = res, res["image"], datetime.now()
    if res["face_found"] and save:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        img_path = config.REPORTS_DIR / f"scan_{stamp}.jpg"
        cv2.imwrite(str(img_path), res["overview"])
        pdf_path = config.REPORTS_DIR / f"report_{stamp}.pdf"
        pdf_path.write_bytes(build_pdf(res, S.client))
        history.save_analysis(res, S.client, str(img_path), str(pdf_path))


def run_analysis(img: np.ndarray):
    with st.spinner("Analyzing skin..."):
        res = analyzer.analyze(img, use_sam=S.use_sam)
    store_result(res)
    return res


# -------------------------------------------------------------------- sidebar
ui.brand()
page = st.sidebar.radio("nav", PAGES, key="page", label_visibility="collapsed",
                        format_func=lambda p: f"{ICONS[p]}   {p}")
st.sidebar.markdown("---")
st.sidebar.caption(f"Models loaded: **{analyzer.models_ready}/{analyzer.models_total}**")
st.sidebar.text_input("Client name", key="client")


def need_result() -> bool:
    if S.result is None:
        ui.empty_state("No analysis yet")
        return False
    if not S.result["face_found"]:
        ui.empty_state("No face / skin found in the last image",
                       "Try a clearer, well-lit photo where the face fills most of the frame.")
        return False
    return True


# ------------------------------------------------------------------ Dashboard
def page_dashboard():
    ts = (S.generated_at or datetime.now()).strftime("%d %b %Y, %I:%M %p")
    head, btn = st.columns([3, 1])
    with head:
        ui.page_header("Analysis Report", f"Generated on {ts}")
    if not need_result():
        return
    res = S.result
    with btn:
        st.download_button("⬇ Download Report", build_pdf(res, S.client), file_name="sknn_report.pdf",
                           mime="application/pdf", type="primary", width="stretch")

    left, right = st.columns([1, 1.05])
    with left:
        with st.container(border=True):
            ui.card_title("Skin Analysis Overview", "Left: original · Right: zones + MobileSAM segmentation")
            x1, y1, x2, y2 = res["face_box"]
            st.image(rgb(res["overview"][y1:y2, x1:x2]), width="stretch")
            ui.legend()
    with right:
        with st.container(border=True):
            ui.card_title("Skin Health Scores", "Scores are generated using AI models + image measurements")
            ui.score_grid(res["scores"])
            hist = [h["overall"] for h in reversed(history.list_analyses(12)) if h["overall"] is not None]
            ui.summary_bar(res["skin_age"], res["overall"], hist)

    c1, c2 = st.columns([1, 1.05])
    with c1:
        with st.container(border=True):
            ui.card_title("Key Concerns Detected")
            ui.concerns_list(res["concerns"])
    with c2:
        with st.container(border=True):
            ui.card_title("Skin Profile", "Type, tone and measured skin properties")
            ui.profile_grid(res["profile"])

    c3, c4 = st.columns([1.3, 1])
    with c3:
        with st.container(border=True):
            ui.card_title("Zone-wise Analysis", "Where each concern is located on the face")
            ui.zone_table(res["zones"])
    with c4:
        with st.container(border=True):
            ui.card_title("AI Insights")
            ui.insights(res["insights"])

    c5, c6 = st.columns([1.3, 1])
    with c5:
        with st.container(border=True):
            ui.card_title("Personalized Recommendations", "AI recommended skincare routine and products")
            steps = res["recommendations"]["steps"]
            emojis = {"Cleanse": "🧴", "Treat": "💧", "Moisturize": "🫙", "Protect": "☀️"}
            for tab, name in zip(st.tabs(list(steps)), steps):
                with tab:
                    ui.product_card(steps[name], emojis[name])
    with c6:
        with st.container(border=True):
            ui.card_title("Detections", f"{len(res['detections'])} regions · boxes segmented by MobileSAM")
            ui.detection_summary(res["detections"])
            if res.get("skin_type_probs"):
                st.caption("Skin type probabilities")
                st.bar_chart(pd.Series(res["skin_type_probs"], name="p"), height=140)

    extra = {**res.get("conditions", {}), **res.get("signals", {})}
    if extra:
        with st.container(border=True):
            ui.card_title("Model Predictions", "Facial condition / skin signal probabilities")
            st.bar_chart(pd.Series(extra, name="probability"), height=200)
    ui.disclaimer()


# --------------------------------------------------------------- Live Detection
@st.fragment(run_every=1.0)
def live_scores():
    proc = S.get("live_proc")
    res = proc.latest() if proc is not None else None
    if res and res["face_found"]:
        ui.score_grid(res["scores"])
        st.caption(f"Skin age {res['skin_age']}  |  Overall {res['overall']}/100  |  Type {res['skin_type']}")
        ui.insights(res["insights"][:3])
    elif proc is not None:
        st.info("Looking for a face... keep your face in the frame with good light.")
    else:
        st.info("Start the camera to see live scores.")


def process_video(path: str, every_sec: float, max_frames: int):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    stride = max(1, int(round(fps * every_sec)))
    holder, prog, status = st.empty(), st.progress(0.0), st.empty()
    results, times, idx = [], [], 0
    while len(results) < max_frames:
        if not cap.grab():
            break
        if idx % stride == 0:
            ok, frame = cap.retrieve()
            if ok:
                res = analyzer.analyze(frame, use_sam=S.use_sam)
                shown = res["overview"] if res["face_found"] else res["image"]
                holder.image(rgb(shown), caption=f"t = {idx / fps:.1f}s", width="stretch")
                if res["face_found"]:
                    results.append(res)
                    times.append(round(idx / fps, 1))
                status.caption(f"Analyzed {len(results)} frames with a face")
        idx += 1
        prog.progress(min(1.0, idx / total))
    cap.release()
    prog.empty()
    return results, times


def page_live():
    ui.page_header("Live Face Detection", "Real-time webcam analysis or video upload - boxes + MobileSAM segmentation")
    tab_cam, tab_vid = st.tabs(["📷 Webcam (live)", "🎞️ Upload video"])

    with tab_cam:
        try:
            from streamlit_webrtc import RTCConfiguration, webrtc_streamer
            from src.live import LiveProcessor
        except Exception as e:
            st.error(f"streamlit-webrtc is not installed: {e}")
        else:
            LiveProcessor.analyzer = analyzer
            col_v, col_s = st.columns([1.4, 1])
            with col_v:
                with st.container(border=True):
                    seg = st.toggle("Show MobileSAM segmentation", value=S.use_sam, key="live_seg")
                    ctx = webrtc_streamer(
                        key="sknn-live", video_processor_factory=LiveProcessor,
                        rtc_configuration=RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}),
                        media_stream_constraints={"video": {"width": 960, "height": 720}, "audio": False},
                        async_processing=True)
                    S.live_proc = ctx.video_processor if ctx.state.playing else None
                    if S.live_proc is not None:
                        S.live_proc.show_segmentation = seg
                    if st.button("📸 Capture & open in Dashboard", type="primary", disabled=S.live_proc is None):
                        frame = S.live_proc.last_frame
                        if frame is not None:
                            run_analysis(frame.copy())
                            goto("Dashboard")
            with col_s:
                with st.container(border=True):
                    ui.card_title("Live Scores", "Updates every second while the camera is running")
                    live_scores()

    with tab_vid:
        with st.container(border=True):
            ui.card_title("Analyze a video", "Frames are sampled, analyzed with all models, and averaged into one report")
            f = st.file_uploader("Video file", type=["mp4", "mov", "avi", "mkv", "webm"], key="vid_up")
            c1, c2 = st.columns(2)
            every = c1.slider("Analyze one frame every (seconds)", 0.25, 3.0, 1.0, 0.25)
            maxf = c2.slider("Max frames to analyze", 5, 60, 20)
            if f and st.button("▶ Analyze video", type="primary"):
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(f.name).suffix) as tmp:
                    tmp.write(f.getvalue())
                results, times = process_video(tmp.name, every, maxf)
                Path(tmp.name).unlink(missing_ok=True)
                if not results:
                    S.video_result = None
                    st.warning("No face found in the sampled frames. Use a video where the face is clearly visible.")
                else:
                    S.video_result = {"result": analyzer.aggregate(results), "times": times,
                                      "overall": [r["overall"] for r in results]}
            vr = S.video_result
            if vr:
                st.success(f"Averaged {vr['result']['frames_used']} frames → overall {vr['result']['overall']}/100, "
                           f"skin age {vr['result']['skin_age']}")
                st.line_chart(pd.Series(vr["overall"], index=vr["times"], name="overall score"), height=160)
                ui.score_grid(vr["result"]["scores"])
                if st.button("Open averaged result in Dashboard", type="primary"):
                    store_result(vr["result"])
                    goto("Dashboard")


# -------------------------------------------------------------------- Analysis
def page_analysis():
    ui.page_header("Skin Analysis", "Upload an image or take a photo - all models run together")
    tab_up, tab_cam = st.tabs(["Upload image", "Take photo"])
    img = None
    with tab_up:
        f = st.file_uploader("Face image", type=["jpg", "jpeg", "png", "webp"])
        if f:
            img = decode_upload(f)
            st.image(rgb(img), width=320, caption="Selected image")
    with tab_cam:
        c = st.camera_input("Camera")
        if c:
            img = decode_upload(c)

    if img is not None and st.button("Analyze", type="primary"):
        run_analysis(img)

    if S.result is None:
        return
    res = S.result
    if not res["face_found"]:
        st.warning("No face / skin found. Use a well-lit photo where the face fills most of the frame.")
        return

    a, b, c = st.columns(3)
    a.image(rgb(res["image"]), caption="Original", width="stretch")
    b.image(rgb(res["annotated"]), caption="Detections (bounding boxes)", width="stretch")
    c.image(rgb(res["segmented"]), caption="MobileSAM segmentation (at each box)", width="stretch")

    with st.container(border=True):
        ui.card_title("Skin Health Scores")
        ui.score_grid(res["scores"])
        ui.summary_bar(res["skin_age"], res["overall"])

    d1, d2 = st.columns(2)
    with d1:
        with st.container(border=True):
            ui.card_title("Skin Profile")
            ui.profile_grid(res["profile"])
    with d2:
        with st.container(border=True):
            ui.card_title("Zone-wise Analysis")
            ui.zone_table(res["zones"])

    e1, e2 = st.columns(2)
    with e1:
        with st.container(border=True):
            ui.card_title("Detections", f"{len(res['detections'])} regions found")
            if res["detections"]:
                st.dataframe(pd.DataFrame([{
                    "Category": d["category"], "Model": d["source"], "Label": d["label"],
                    "Confidence": round(d["conf"], 2), "Mask px": d.get("mask_area", 0)} for d in res["detections"]]),
                    width="stretch", hide_index=True)
            else:
                st.caption("No regions detected.")
    with e2:
        with st.container(border=True):
            ui.card_title("Model Predictions", f"Skin type: {res['skin_type']}")
            extra = {**res["conditions"], **res["signals"]}
            if extra:
                st.bar_chart(pd.Series(extra, name="probability"))
            else:
                st.caption("No classifier output available (see Settings for model status).")
    if st.button("Open full dashboard", type="primary"):
        goto("Dashboard")
    ui.disclaimer()


# -------------------------------------------------------------- Recommendations
def page_recommendations():
    ui.page_header("Recommendations", "Personalized AM / PM skincare guidance")
    if not need_result():
        return
    rec = S.result["recommendations"]
    st.caption(f"Skin type: **{S.result['skin_type']}**  |  Focus areas: **{', '.join(rec['concerns']) or 'maintenance'}**")
    a, b = st.columns(2)
    with a:
        with st.container(border=True):
            ui.routine_list("☀️ Morning (AM)", rec["am"])
    with b:
        with st.container(border=True):
            ui.routine_list("🌙 Evening (PM)", rec["pm"])
    with st.container(border=True):
        ui.card_title("Suggested Products")
        emojis = {"Cleanse": "🧴", "Treat": "💧", "Moisturize": "🫙", "Protect": "☀️"}
        for col, (name, step) in zip(st.columns(4), rec["steps"].items()):
            with col:
                st.markdown(f"**{name}**")
                ui.product_card(step, emojis[name])
    with st.container(border=True):
        ui.card_title("Tips")
        for t in rec["tips"]:
            st.markdown(f"- {t}")
    ui.disclaimer()


# --------------------------------------------------------------------- Reports
def page_reports():
    ui.page_header("Analysis Reports", "Download PDF reports")
    if S.result and S.result["face_found"]:
        with st.container(border=True):
            ui.card_title("Current analysis")
            st.download_button("⬇ Download PDF report", build_pdf(S.result, S.client),
                               file_name=f"sknn_report_{datetime.now():%Y%m%d_%H%M}.pdf",
                               mime="application/pdf", type="primary")
    items = [h for h in history.list_analyses() if h.get("report_path") and Path(h["report_path"]).exists()]
    with st.container(border=True):
        ui.card_title("Saved reports", f"{len(items)} reports")
        for h in items:
            c1, c2, c3 = st.columns([2, 2, 1])
            c1.write(f"**{h['client']}**  -  {h['created_at']}")
            c2.write(f"Score {h['overall']}/100  |  Age {h['skin_age']}")
            c3.download_button("PDF", Path(h["report_path"]).read_bytes(), file_name=Path(h["report_path"]).name,
                               mime="application/pdf", key=f"rep{h['id']}")


# --------------------------------------------------------------------- History
def page_history():
    ui.page_header("Analysis History", "Previous analyses")
    rows = history.list_analyses()
    if not rows:
        st.info("No saved analyses yet.")
        return
    with st.container(border=True):
        ui.card_title("Score trend")
        st.line_chart(pd.DataFrame({"Overall": [r["overall"] for r in reversed(rows)],
                                    "Skin age": [r["skin_age"] for r in reversed(rows)]},
                                   index=[r["created_at"] for r in reversed(rows)]))
    with st.container(border=True):
        ui.card_title("All analyses", f"{len(rows)} records")
        for r in rows:
            c0, c1, c2, c3, c4 = st.columns([0.8, 2, 2, 2, 0.8])
            if r.get("image_path") and Path(r["image_path"]).exists():
                c0.image(r["image_path"], width=60)
            c1.write(f"**{r['client']}**\n\n{r['created_at']}")
            c2.write(f"Overall **{r['overall']}**/100\n\nSkin age {r['skin_age']}  |  {r['skin_type']}")
            c3.write(", ".join(c["name"] for c in r["concerns"]) or "No concerns")
            if c4.button("🗑", key=f"del{r['id']}"):
                history.delete_analysis(r["id"])
                st.rerun()


# -------------------------------------------------------------------- Settings
def page_settings():
    ui.page_header("Settings", "Model status and options")
    with st.container(border=True):
        ui.card_title("Models", "Put your files in the /models folder, then press Reload models")
        st.table(pd.DataFrame([{"Model": k, "Status": v} for k, v in analyzer.status.items()]))
        if st.button("🔄 Reload models"):
            st.cache_resource.clear()
            st.rerun()
    with st.container(border=True):
        ui.card_title("Segmentation")
        S.use_sam = st.toggle("Use MobileSAM to segment every bounding box", value=S.use_sam)
        st.caption("If off (or mobile_sam.pt missing), an ellipse inside each box is used instead.")

    with st.container(border=True):
        ui.card_title("Class names", "Must match the order used when you trained each model")
        ov = labels.load_overrides()
        changed = {}
        if analyzer.facial is not None:
            st.write(f"**finetuned_best.h5** outputs **{analyzer.facial.n_out}** classes")
            v = st.text_input("H5 class names (comma separated)", ", ".join(analyzer.facial.classes), key="ln_facial")
            changed["facial"] = [x.strip() for x in v.split(",") if x.strip()]
        if analyzer.signals is not None and analyzer.signals.mode == "classify":
            st.write(f"**skin_signals_best.pt** outputs **{analyzer.signals.n_out}** classes")
            v = st.text_input("skin_signals class names (comma separated)",
                              ", ".join(analyzer.signals.names.values()), key="ln_signals")
            changed["signals"] = [x.strip() for x in v.split(",") if x.strip()]
        elif analyzer.signals is not None:
            st.write("skin_signals (YOLO) classes:", list(analyzer.signals.names.values()))
        if analyzer.vit is not None:
            st.write("skin_type_vit labels:", list(analyzer.vit.labels.values()))
        if analyzer.parser is not None:
            st.write("face_parsing labels:", list(analyzer.parser.id2label.values()))
        if changed and st.button("Save class names"):
            ov.update(changed)
            labels.save_overrides(ov)
            st.cache_resource.clear()
            st.rerun()
        st.caption("Names like acne, dark_spots, wrinkles, dry, oily, pores, redness are mapped to dashboard "
                   "categories automatically.")


{"Dashboard": page_dashboard, "Live Detection": page_live, "Analysis": page_analysis,
 "Recommendations": page_recommendations, "Reports": page_reports, "History": page_history,
 "Settings": page_settings}[page]()
