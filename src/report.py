"""PDF report generation (reportlab)."""
from __future__ import annotations

import io
from datetime import datetime

import cv2
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

import config
from src.analysis import score_label


def _png(bgr, max_side=600):
    h, w = bgr.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        bgr = cv2.resize(bgr, None, fx=s, fy=s)
    return cv2.imencode(".png", bgr)[1].tobytes()


def _table(rows, widths, header=True):
    t = Table(rows, colWidths=widths)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#E2E8F0")), ("PADDING", (0, 0), (-1, -1), 4),
          ("FONTSIZE", (0, 0), (-1, -1), 9),
          ("ROWBACKGROUNDS", (0, 1 if header else 0), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")])]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2563EB")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
               ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(st))
    return t


def build_pdf(result: dict, client: str = "Guest", image_bgr=None) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                            bottomMargin=16 * mm, title="SKNN Skin Analysis Report")
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=colors.HexColor("#0F172A"), fontSize=22, alignment=0)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=colors.HexColor("#2563EB"), spaceBefore=10)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=10, leading=14)
    small = ParagraphStyle("s", parent=body, fontSize=8, textColor=colors.HexColor("#64748B"))

    els = [Paragraph(f"{config.APP_NAME} - {config.APP_TAGLINE}", h1),
           Paragraph(f"Analysis Report &nbsp;|&nbsp; Client: <b>{client}</b> &nbsp;|&nbsp; "
                     f"Generated {datetime.now().strftime('%d %b %Y, %I:%M %p')}", body), Spacer(1, 6)]

    summary = Table([[f"Skin Age\n{result.get('skin_age', '-')} years", f"Overall Score\n{result.get('overall', '-')}/100",
                      f"Skin Type\n{result.get('skin_type', '-')}"]], colWidths=[57 * mm] * 3, rowHeights=[18 * mm])
    summary.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EFF6FF")), ("FONTNAME", (0, 0), (-1, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 12), ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#BFDBFE")), ("INNERGRID", (0, 0), (-1, -1), 0.6, colors.HexColor("#BFDBFE"))]))
    els += [summary, Spacer(1, 8)]

    imgs = []
    fb = result.get("face_box")
    for key in ("annotated", "overview"):
        arr = result.get(key)
        if arr is not None and fb:
            x1, y1, x2, y2 = fb
            c = arr[y1:y2, x1:x2]
            if c.size:
                imgs.append(Image(io.BytesIO(_png(c, 500)), width=80 * mm, height=80 * mm, kind="proportional"))
    if imgs:
        els.append(Table([imgs], colWidths=[85 * mm] * len(imgs)))
        els.append(Paragraph("Left: detected regions (bounding boxes). Right: original | MobileSAM segmentation and zone map.", small))

    if result.get("insights"):
        els.append(Paragraph("Summary", h2))
        for t in result["insights"]:
            els.append(Paragraph(f"- {t}", body))

    els.append(Paragraph("Skin Health Scores", h2))
    rows = [["Category", "Score", "Status"]] + [[c, f"{result['scores'][c]}/100", score_label(result["scores"][c])]
                                                for c in config.CATEGORIES]
    els.append(_table(rows, [70 * mm, 40 * mm, 60 * mm]))

    if result.get("profile"):
        els.append(Paragraph("Skin Profile", h2))
        items = list(result["profile"].items())
        rows = [[k, v] for k, v in items]
        els.append(_table(rows, [70 * mm, 100 * mm], header=False))

    if result.get("zones"):
        els.append(Paragraph("Zone-wise Analysis", h2))
        rows = [["Zone", "Acne", "Redness %", "Dark spots %", "Pores %", "Lines %", "Level"]]
        for z in result["zones"]:
            rows.append([z["zone"], z["acne"], z["redness"], z["spots"], z["pores"], z["lines"], z["level"]])
        els.append(_table(rows, [32 * mm, 18 * mm, 24 * mm, 28 * mm, 20 * mm, 20 * mm, 22 * mm]))

    els.append(Paragraph("Key Concerns Detected", h2))
    if result["concerns"]:
        for c in result["concerns"]:
            els.append(Paragraph(f"<b>{c['name']}</b> ({c['severity']}): {c['text']}", body))
    else:
        els.append(Paragraph("No significant concerns detected.", body))

    rec = result.get("recommendations") or {}
    els.append(Paragraph("Recommended Routine", h2))
    for title, key in (("Morning (AM)", "am"), ("Evening (PM)", "pm")):
        els.append(Paragraph(f"<b>{title}</b>", body))
        for i, step in enumerate(rec.get(key, []), 1):
            els.append(Paragraph(f"{i}. {step}", body))
        els.append(Spacer(1, 4))
    els.append(Paragraph("Suggested Products", h2))
    for step, p in (rec.get("steps") or {}).items():
        els.append(Paragraph(f"<b>{step}:</b> {p['name']} - {p['description']}", body))
    if rec.get("tips"):
        els.append(Paragraph("Tips", h2))
        for tip in rec["tips"]:
            els.append(Paragraph(f"- {tip}", body))

    els += [Spacer(1, 10), Paragraph(f"Note: {config.DISCLAIMER}", small)]
    doc.build(els)
    return buf.getvalue()
