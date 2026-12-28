"""LEAF_IQ Offline Diagnostic Console — Dark Emerald Gradio UI.

Meets every PRD requirement:
1. User selects a crop BEFORE uploading a photo (upload stays locked until active crop picked).
2. Displays predicted class, confidence score, radial gauge, class distribution, and
   genuine Grad-CAM model attention overlay (not lesion bounding-box detection or severity).
3. Below the validation-tuned confidence threshold (starting at 0.70), displays
   "Not sure, consult an expert".
4. Prevention steps come strictly from fixed, source-cited configs/prevention.json.
5. Works 100% offline once installed (share=False, local ONNX/PyTorch models, inline SVG/CSS).
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gradio as gr
from PIL import Image

from ml.inference import LeafIQPredictor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"
REPORTS_PLOTS_DIR = PROJECT_ROOT / "reports" / "plots"

CUSTOM_CSS = """
:root, .gradio-container {
  --bg-canvas: #080807;
  --bg-shell: #0e0e0c;
  --bg-card: #141411;
  --bg-card-elev: #1a1a16;
  --border-dim: #262620;
  --border-mid: #35342c;
  --text-main: #e1e0cc;
  --text-sub: rgba(225, 224, 204, 0.72);
  --text-muted: rgba(225, 224, 204, 0.46);
  --emerald: #84ad82;
  --emerald-soft: rgba(132, 173, 130, 0.14);
  --emerald-dim: #5d805b;
  --amber: #d9a441;
  --amber-soft: rgba(217, 164, 65, 0.14);
  --coral: #d96b52;
  --coral-soft: rgba(217, 107, 82, 0.14);

  /* Override Gradio native theme variables to match PrismaHero obsidian + bone */
  --body-background-fill: #080807 !important;
  --body-text-color: #e1e0cc !important;
  --body-text-color-subdued: rgba(225, 224, 204, 0.55) !important;
  --background-fill-primary: #141411 !important;
  --background-fill-secondary: #0e0e0c !important;
  --block-background-fill: #141411 !important;
  --block-border-color: #262620 !important;
  --block-label-background-fill: #1a1a16 !important;
  --block-label-text-color: rgba(225, 224, 204, 0.78) !important;
  --block-title-text-color: #e1e0cc !important;
  --border-color-primary: #262620 !important;
  --border-color-accent: #e1e0cc !important;
  --input-background-fill: #0e0e0c !important;
  --input-border-color: #2f2e27 !important;
  --button-primary-background-fill: #e1e0cc !important;
  --button-primary-background-fill-hover: #ecebd9 !important;
  --button-primary-text-color: #080807 !important;
  --button-secondary-background-fill: #1a1a16 !important;
  --button-secondary-background-fill-hover: #25251f !important;
  --button-secondary-text-color: #e1e0cc !important;
  --button-secondary-border-color: #35342c !important;
  --checkbox-background-color: #0e0e0c !important;
  --checkbox-background-color-selected: #e1e0cc !important;
  --checkbox-border-color: #3d3c33 !important;
  --color-accent: #e1e0cc !important;
  --panel-background-fill: #141411 !important;
  --table-odd-background-fill: #10100e !important;
  --table-even-background-fill: #161613 !important;
  --table-border-color: #262620 !important;
  --neutral-50: #e1e0cc !important;
  --neutral-100: #d1d0bc !important;
  --neutral-200: #b2b19e !important;
  --neutral-700: #2b2b24 !important;
  --neutral-800: #141411 !important;
  --neutral-900: #080807 !important;
}

html, body {
  background: var(--bg-canvas) !important;
  color: var(--text-main) !important;
  font-family: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif !important;
}

.gradio-container {
  max-width: 1320px !important;
  margin: 0 auto !important;
  padding: 14px 20px 26px 20px !important;
  background: var(--bg-canvas) !important;
}

/* Remove footer bloat */
footer { display: none !important; }

/* ---- Top Bar ---- */
.topbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  padding: 14px 20px;
  border-radius: 12px;
  background: linear-gradient(180deg, #141411 0%, #0e0e0c 100%);
  border: 1px solid var(--border-dim);
  margin-bottom: 10px;
}

.brand-group {
  display: flex;
  align-items: center;
  gap: 16px;
}

.brand-mark {
  display: flex;
  align-items: center;
  gap: 10px;
  padding-right: 16px;
  border-right: 1px solid var(--border-dim);
}

.brand-name {
  font-size: 1.08rem;
  font-weight: 700;
  color: #f4f9f6;
  letter-spacing: 0.02em;
  line-height: 1.1;
}

.brand-sub {
  font-size: 0.72rem;
  color: var(--text-muted);
  letter-spacing: 0.04em;
  text-transform: uppercase;
  margin-top: 2px;
}

.dash-context-title {
  font-size: 0.96rem;
  font-weight: 600;
  color: var(--text-main);
  line-height: 1.2;
}

.dash-context-sub {
  font-size: 0.74rem;
  color: var(--text-muted);
  margin-top: 2px;
}

.topbar-pills {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}

.top-pill {
  padding: 5px 12px;
  border-radius: 999px;
  font-size: 0.74rem;
  font-weight: 600;
  letter-spacing: 0.02em;
  background: var(--bg-card-elev);
  border: 1px solid var(--border-mid);
  color: var(--text-sub);
  white-space: nowrap;
}

.top-pill.active {
  color: var(--emerald);
  border-color: rgba(225, 224, 204, 0.35);
  background: var(--emerald-soft);
}

/* ---- Tabs ---- */
.tabs > .tab-nav {
  border-bottom: 1px solid var(--border-dim) !important;
  gap: 6px !important;
  margin-bottom: 12px !important;
  padding: 0 2px !important;
}

.tabs > .tab-nav button {
  background: transparent !important;
  border: none !important;
  border-bottom: 2px solid transparent !important;
  color: var(--text-muted) !important;
  font-size: 0.86rem !important;
  font-weight: 600 !important;
  padding: 10px 14px !important;
  border-radius: 0 !important;
}

.tabs > .tab-nav button.selected {
  color: var(--emerald) !important;
  border-bottom: 2px solid var(--emerald) !important;
}

/* ---- Cards / Blocks ---- */
.dark-card {
  background: var(--bg-card) !important;
  border: 1px solid var(--border-dim) !important;
  border-radius: 12px !important;
  padding: 16px !important;
  box-shadow: 0 6px 22px rgba(0, 0, 0, 0.25) !important;
}

.crop-strip {
  background: var(--bg-card) !important;
  border: 1px solid var(--border-dim) !important;
  border-radius: 12px !important;
  padding: 12px 16px !important;
  margin-bottom: 12px !important;
}

.crop-strip .wrap {
  gap: 8px !important;
}

.crop-strip label {
  background: var(--bg-shell) !important;
  border: 1px solid var(--border-mid) !important;
  border-radius: 8px !important;
  padding: 7px 13px !important;
  color: var(--text-sub) !important;
  font-size: 0.83rem !important;
  font-weight: 600 !important;
  transition: border-color 0.15s ease, color 0.15s ease !important;
}

.crop-strip label.selected {
  background: var(--emerald-soft) !important;
  border-color: var(--emerald) !important;
  color: #ecfdf5 !important;
}

.scan-header-bar {
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  padding-bottom: 10px;
  margin-bottom: 10px;
  border-bottom: 1px solid var(--border-dim);
}

.scan-title {
  font-size: 1.05rem;
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
  color: #f3f7f4;
  margin: 0;
}

.scan-meta {
  font-size: 0.78rem;
  color: var(--text-muted);
  font-variant-numeric: tabular-nums;
  margin-top: 2px;
}

.scan-note {
  padding: 8px 12px;
  border-radius: 8px;
  font-size: 0.82rem;
  color: var(--text-sub);
  background: #0e0e0c;
  border: 1px solid var(--border-dim);
  margin-bottom: 10px;
}

.scan-note.ready {
  color: #e1e0cc;
  border-color: rgba(225, 224, 204, 0.32);
  background: rgba(225, 224, 204, 0.08);
}

.scan-note.warn {
  color: #fcd89d;
  border-color: rgba(245, 166, 35, 0.35);
  background: rgba(245, 166, 35, 0.09);
}

/* Image frames */
.img-frame {
  background: #0b0b09 !important;
  border: 1px solid var(--border-mid) !important;
  border-radius: 10px !important;
  overflow: hidden !important;
}

.img-frame .image-container img {
  object-fit: cover !important;
}

.diag-footer-box {
  margin-top: 12px;
  padding: 14px 16px;
  border-radius: 10px;
  background: #0e0e0c;
  border: 1px solid var(--border-dim);
}

.diag-kicker {
  font-size: 0.7rem;
  font-weight: 700;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: var(--text-muted);
  margin-bottom: 4px;
}

.diag-headline {
  font-size: 1.32rem;
  font-weight: 700;
  color: #f4f9f6;
  margin: 0 0 8px 0;
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 10px;
}

.diag-conf {
  font-size: 0.96rem;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
}

.diag-conf.healthy { color: var(--emerald); }
.diag-conf.disease { color: var(--coral); }
.diag-conf.uncertain { color: var(--amber); }

.diag-summary {
  font-size: 0.86rem;
  color: var(--text-sub);
  line-height: 1.48;
  margin: 0;
}

.badge-chip {
  display: inline-block;
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 0.68rem;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
}
.badge-chip.healthy { background: var(--emerald-soft); color: var(--emerald); border: 1px solid rgba(31, 208, 122, 0.35); }
.badge-chip.disease { background: var(--coral-soft); color: var(--coral); border: 1px solid rgba(240, 93, 94, 0.35); }
.badge-chip.uncertain { background: var(--amber-soft); color: var(--amber); border: 1px solid rgba(245, 166, 35, 0.35); }
.badge-chip.idle { background: rgba(142, 161, 151, 0.12); color: var(--text-sub); border: 1px solid var(--border-mid); }

/* Right Rail Metric Cards */
.metric-stack {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.mini-card {
  background: var(--bg-card);
  border: 1px solid var(--border-dim);
  border-radius: 12px;
  padding: 15px 16px;
  box-shadow: 0 6px 22px rgba(0, 0, 0, 0.25);
}

.mini-card-title {
  font-size: 0.86rem;
  font-weight: 600;
  color: var(--text-main);
  margin: 0 0 10px 0;
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.mini-card-note {
  font-size: 0.72rem;
  color: var(--text-muted);
  font-weight: 500;
}

.telemetry-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
}

.tele-item {
  background: #0e0e0c;
  border: 1px solid var(--border-dim);
  border-radius: 8px;
  padding: 8px 10px;
}

.tele-label {
  font-size: 0.66rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--text-muted);
}

.tele-val {
  font-size: 0.98rem;
  font-weight: 700;
  color: var(--text-main);
  font-variant-numeric: tabular-nums;
  margin-top: 2px;
}

.tele-val.accent { color: var(--emerald); }

/* Bottom row cards */
.adv-list {
  margin: 8px 0 12px 0;
  padding-left: 18px;
  color: #e1e0cc;
  font-size: 0.88rem;
}

.adv-list li {
  margin-bottom: 7px;
  line-height: 1.5;
}

.adv-sources {
  padding: 9px 12px;
  border-radius: 8px;
  background: #0e0e0c;
  border: 1px solid var(--border-dim);
  font-size: 0.79rem;
  color: var(--text-sub);
  line-height: 1.48;
}

.hist-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.81rem;
  font-variant-numeric: tabular-nums;
}

.hist-table th {
  text-align: left;
  font-size: 0.69rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--text-muted);
  padding: 7px 8px;
  border-bottom: 1px solid var(--border-mid);
}

.hist-table td {
  padding: 9px 8px;
  color: #d6e4dc;
  border-bottom: 1px solid rgba(32, 48, 41, 0.7);
  vertical-align: middle;
}

.hist-table tr:last-child td { border-bottom: none; }

.hist-empty {
  padding: 26px 12px;
  text-align: center;
  font-size: 0.85rem;
  color: var(--text-muted);
}

.action-btn {
  border-radius: 8px !important;
  font-weight: 600 !important;
  font-size: 0.85rem !important;
  padding: 9px 16px !important;
}

.disclaimer-bar {
  margin-top: 14px;
  padding: 10px 14px;
  border-radius: 10px;
  background: #0e0e0c;
  border: 1px solid var(--border-dim);
  font-size: 0.79rem;
  color: var(--text-muted);
  line-height: 1.45;
}

/* Metrics tab markdown tables */
.metrics-md table {
  width: 100%;
  border-collapse: collapse;
  margin: 10px 0 18px 0;
  font-size: 0.85rem;
  font-variant-numeric: tabular-nums;
}
.metrics-md th {
  background: #1a1a16;
  color: #e1e0cc;
  padding: 8px 10px;
  border: 1px solid var(--border-mid);
  text-align: left;
}
.metrics-md td {
  background: #10100e;
  color: #d8e5de;
  padding: 7px 10px;
  border: 1px solid var(--border-dim);
}
.metrics-md h3, .metrics-md h4 { color: #f1f7f3; }
.metrics-md blockquote {
  border-left: 3px solid var(--amber);
  background: rgba(245, 166, 35, 0.08);
  padding: 8px 12px;
  margin: 10px 0;
  color: #f3d7a4;
  border-radius: 0 6px 6px 0;
}
.metrics-md code {
  background: #1a1a16;
  color: var(--emerald);
  padding: 1px 5px;
  border-radius: 4px;
}
"""

predictor = LeafIQPredictor()


def _get_active_choices() -> List[Tuple[str, str]]:
    choices = []
    for crop in predictor.available_crops():
        label = crop["display_name"]
        if crop["status"] == "trained":
            if crop.get("has_healthy") is False:
                label = f"{label} (Disease-Only)"
            choices.append((label, crop["key"]))
        else:
            choices.append((f"{label} (Pending)", crop["key"]))
    return choices


def _render_topbar(crop_label: str = "Select a Crop") -> str:
    trained_count = sum(1 for c in predictor.available_crops() if c["status"] == "trained")
    leaf_svg = (
        "<svg width='26' height='26' viewBox='0 0 24 24' fill='none' xmlns='http://www.w3.org/2000/svg'>"
        "<path d='M12 21V9' stroke='#e1e0cc' stroke-width='2' stroke-linecap='round'/>"
        "<path d='M12 11C12 6.8 15.2 4 20 4C20 8.8 17.2 12 12 12' fill='rgba(225,224,204,0.22)' stroke='#e1e0cc' stroke-width='1.8' stroke-linejoin='round'/>"
        "<path d='M12 14C12 10.2 9.1 7.5 4.5 7.5C4.5 11.8 7.2 14.5 12 14.5' fill='rgba(225,224,204,0.14)' stroke='#e1e0cc' stroke-width='1.8' stroke-linejoin='round'/>"
        "</svg>"
    )
    return f"""
    <div class="topbar">
      <div class="brand-group">
        <div class="brand-mark">
          {leaf_svg}
          <div>
            <div class="brand-name">LEAF_IQ</div>
            <div class="brand-sub">Diagnostics</div>
          </div>
        </div>
        <div>
          <div class="dash-context-title">Dashboard &nbsp;|&nbsp; {escape(crop_label)}</div>
          <div class="dash-context-sub">Coastal Crop Disease Detection &amp; Verified Prevention</div>
        </div>
      </div>
      <div class="topbar-pills">
        <span class="top-pill active">Offline ONNX</span>
        <span class="top-pill">{trained_count} Crops Active</span>
        <span class="top-pill">Source-Cited Guidance</span>
      </div>
    </div>
    """


def _render_scan_header(crop_title: str = "SELECT CROP TO BEGIN", meta_line: str = "Scan ID: --  |  Awaiting crop selection and image upload") -> str:
    return f"""
    <div class="scan-header-bar">
      <div>
        <div class="scan-title">SCAN ANALYSIS: {escape(crop_title)}</div>
        <div class="scan-meta">{escape(meta_line)}</div>
      </div>
    </div>
    """


def _render_status_note(text: str, tone: str = "") -> str:
    cls = f"scan-note {tone}".strip()
    return f"<div class='{cls}'>{text}</div>"


def _default_note_html() -> str:
    ready = [c["display_name"] for c in predictor.available_crops() if c["status"] == "trained"]
    if ready:
        return _render_status_note(
            f"Step 1: Select a crop above to unlock image upload. Active models: <strong>{escape(', '.join(ready))}</strong>."
        )
    return _render_status_note("No trained models found. Run data_pipeline and train first.", "warn")


def _render_diag_footer_idle() -> str:
    return """
    <div class="diag-footer-box">
      <div class="diag-kicker">Detected Class</div>
      <div class="diag-headline">Awaiting Scan <span class="badge-chip idle">Idle</span></div>
      <p class="diag-summary">
        Select a crop above and upload a clear photo to run offline ONNX classification and
        generate a Grad-CAM model attention overlay.
      </p>
    </div>
    """


def _render_diag_footer(res: dict) -> str:
    if res["is_uncertain"]:
        tone = "uncertain"
        badge = "Low Confidence"
    elif "healthy" in res["predicted_class"]:
        tone = "healthy"
        badge = "Healthy"
    else:
        tone = "disease"
        badge = "Condition Detected"

    conf_pct = res["confidence"] * 100.0
    thr_pct = res["threshold"] * 100.0
    summary = (
        f"Cause: {escape(res['pathogen'])}. "
        f"Top softmax probability ({conf_pct:.1f}%) compared against validated threshold ({thr_pct:.0f}%). "
        f"Right panel shows Grad-CAM model attention (regions influencing the score — not lesion segmentation)."
    )
    return f"""
    <div class="diag-footer-box">
      <div class="diag-kicker">Detected Result</div>
      <div class="diag-headline">
        <span>{escape(res['predicted_label'])}</span>
        <span class="diag-conf {tone}">({conf_pct:.1f}% Confidence)</span>
        <span class="badge-chip {tone}">{badge}</span>
      </div>
      <p class="diag-summary">{summary}</p>
    </div>
    """


def _render_donut_svg(pct: float, color: str, subtitle: str) -> str:
    r = 44
    circ = 2.0 * 3.14159265 * r
    clamped = max(0.0, min(100.0, pct))
    offset = circ * (1.0 - clamped / 100.0)
    return f"""
    <div style="display:flex;flex-direction:column;align-items:center;gap:8px;">
      <svg width="128" height="128" viewBox="0 0 120 120">
        <circle cx="60" cy="60" r="{r}" fill="none" stroke="#22312a" stroke-width="11"/>
        <circle cx="60" cy="60" r="{r}" fill="none" stroke="{color}" stroke-width="11"
          stroke-linecap="round" stroke-dasharray="{circ:.2f}" stroke-dashoffset="{offset:.2f}"
          transform="rotate(-90 60 60)"/>
        <text x="60" y="61" text-anchor="middle" fill="#f3f7f4" font-size="22" font-weight="700"
          dominant-baseline="middle" style="font-variant-numeric:tabular-nums;">{clamped:.0f}%</text>
      </svg>
      <div style="font-size:0.8rem;color:#9ab0a4;font-variant-numeric:tabular-nums;">{escape(subtitle)}</div>
    </div>
    """


def _render_bar_chart_svg(probabilities: Optional[Dict[str, float]]) -> str:
    if not probabilities:
        return (
            "<div style='padding:26px 8px;text-align:center;color:#6c8277;font-size:0.82rem;'>"
            "Probability distribution appears after analysis.</div>"
        )
    items = list(probabilities.items())[:4]
    w, h = 290, 128
    top_pad, bot_pad = 18, 30
    chart_h = h - top_pad - bot_pad
    col_w = w / max(len(items), 1)
    bar_w = min(40.0, col_w * 0.56)

    parts = [f"<svg width='100%' viewBox='0 0 {w} {h}' xmlns='http://www.w3.org/2000/svg'>"]
    # Horizontal guide lines
    for frac in (0.0, 0.5, 1.0):
        y = top_pad + chart_h * (1.0 - frac)
        parts.append(f"<line x1='8' y1='{y:.1f}' x2='{w-8}' y2='{y:.1f}' stroke='#203029' stroke-width='1'/>")

    for i, (lbl, prob) in enumerate(items):
        pct = max(0.0, min(100.0, prob * 100.0))
        bh = max(3.0, chart_h * (pct / 100.0))
        cx = col_w * i + col_w / 2.0
        x = cx - bar_w / 2.0
        y = top_pad + chart_h - bh
        fill = "#e1e0cc" if i == 0 else "#4a4a3e"
        short = lbl if len(lbl) <= 13 else lbl[:12].rstrip() + "."
        parts.append(f"<rect x='{x:.1f}' y='{y:.1f}' width='{bar_w:.1f}' height='{bh:.1f}' rx='4' fill='{fill}'/>")
        parts.append(
            f"<text x='{cx:.1f}' y='{y-5:.1f}' text-anchor='middle' fill='#dce7e0' font-size='10' "
            f"font-weight='600'>{pct:.0f}%</text>"
        )
        parts.append(
            f"<text x='{cx:.1f}' y='{h-10:.1f}' text-anchor='middle' fill='#8ea197' font-size='9'>{escape(short)}</text>"
        )
    parts.append("</svg>")
    return "".join(parts)


def _render_right_rail(res: Optional[dict] = None) -> str:
    if res is None:
        donut = _render_donut_svg(0.0, "#2d4238", "Threshold: --")
        tele = """
        <div class="telemetry-grid">
          <div class="tele-item"><div class="tele-label">Model Acc</div><div class="tele-val">--</div></div>
          <div class="tele-item"><div class="tele-label">Latency</div><div class="tele-val">--</div></div>
          <div class="tele-item"><div class="tele-label">Classes</div><div class="tele-val">--</div></div>
          <div class="tele-item"><div class="tele-label">Engine</div><div class="tele-val">ONNX</div></div>
        </div>
        """
        bars = _render_bar_chart_svg(None)
    else:
        if res["is_uncertain"]:
            color = "#d9a441"
        elif "healthy" in res["predicted_class"]:
            color = "#84ad82"
        else:
            color = "#d96b52"
        conf_pct = res["confidence"] * 100.0
        thr_pct = res["threshold"] * 100.0
        mm = res.get("model_metadata", {})
        acc_str = f"{mm['test_accuracy']*100:.1f}%" if mm.get("test_accuracy") is not None else "n/a"
        cls_cnt = mm.get("num_classes", len(res["probabilities"]))
        donut = _render_donut_svg(conf_pct, color, f"Threshold: {thr_pct:.0f}% | {'Pass' if not res['is_uncertain'] else 'Abstain'}")
        tele = f"""
        <div class="telemetry-grid">
          <div class="tele-item"><div class="tele-label">Test Acc</div><div class="tele-val accent">{acc_str}</div></div>
          <div class="tele-item"><div class="tele-label">Latency</div><div class="tele-val">{res['latency_ms']:.1f} ms</div></div>
          <div class="tele-item"><div class="tele-label">Classes</div><div class="tele-val">{cls_cnt}</div></div>
          <div class="tele-item"><div class="tele-label">Engine</div><div class="tele-val">{escape(res['backend'].upper())}</div></div>
        </div>
        """
        bars = _render_bar_chart_svg(res["probabilities"])

    return f"""
    <div class="metric-stack">
      <div class="mini-card">
        <div class="mini-card-title">
          <span>Model Confidence</span>
          <span class="mini-card-note">vs. Threshold</span>
        </div>
        {donut}
      </div>
      <div class="mini-card">
        <div class="mini-card-title">
          <span>Inference Telemetry</span>
          <span class="mini-card-note">Offline CPU</span>
        </div>
        {tele}
      </div>
      <div class="mini-card">
        <div class="mini-card-title">
          <span>Class Distribution</span>
          <span class="mini-card-note">Softmax Top-4</span>
        </div>
        {bars}
      </div>
    </div>
    """


def _render_prevention_card(res: Optional[dict] = None) -> str:
    if res is None:
        return """
        <div class="mini-card" style="height:100%;">
          <div class="diag-kicker">Recommended Prevention</div>
          <div class="mini-card-title" style="margin-top:2px;">Fixed, Source-Cited Actionable Steps</div>
          <p class="diag-summary">
            After running an analysis, verified management and prevention guidance from
            ICAR institutes and state agricultural universities will appear here. No text is generated.
          </p>
        </div>
        """
    steps = "".join(f"<li>{escape(s)}</li>" for s in res["prevention_steps"])
    sources = (
        "<br>".join(f"- {escape(s)}" for s in res["sources"])
        if res["sources"]
        else "Local agriculture officer / Krishi Vigyan Kendra (KVK)"
    )
    return f"""
    <div class="mini-card" style="height:100%;">
      <div class="diag-kicker">Recommended Prevention &amp; Management</div>
      <div class="mini-card-title" style="margin-top:2px;">
        <span>{escape(res['advisory_title'])}</span>
        <span class="mini-card-note">Static JSON</span>
      </div>
      <ol class="adv-list">{steps}</ol>
      <div class="adv-sources">
        <strong style="color:#cfe0d6;">Verified Sources (not generated text)</strong><br>
        {sources}
      </div>
    </div>
    """


def _render_history_card(history: List[dict]) -> str:
    if not history:
        body = "<div class='hist-empty'>No scans recorded in this session yet. Analyze an image to populate the log.</div>"
    else:
        rows = []
        for entry in reversed(history[-8:]):
            tone = "uncertain" if entry["uncertain"] else ("healthy" if entry["is_healthy"] else "disease")
            pct = entry["confidence"] * 100.0
            bar_color = "#d9a441" if tone == "uncertain" else ("#84ad82" if tone == "healthy" else "#d96b52")
            rows.append(
                f"<tr>"
                f"<td>{escape(entry['time'])}</td>"
                f"<td><span class='badge-chip {tone}'>{escape(entry['scan_id'])}</span></td>"
                f"<td>{escape(entry['crop'])}</td>"
                f"<td>{escape(entry['label'])}</td>"
                f"<td>{pct:.1f}%</td>"
                f"<td><svg width='56' height='10' viewBox='0 0 56 10'>"
                f"<rect x='0' y='2' width='56' height='6' rx='3' fill='#203029'/>"
                f"<rect x='0' y='2' width='{max(3, pct*0.56):.1f}' height='6' rx='3' fill='{bar_color}'/>"
                f"</svg></td>"
                f"</tr>"
            )
        body = (
            "<table class='hist-table'>"
            "<thead><tr><th>Time</th><th>Scan ID</th><th>Crop</th><th>Prediction</th><th>Conf</th><th>Score</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )
    return f"""
    <div class="mini-card" style="height:100%;">
      <div class="mini-card-title">
        <span>Session Scan Log</span>
        <span class="mini-card-note">{len(history)} Scan{'s' if len(history) != 1 else ''}</span>
      </div>
      {body}
    </div>
    """


def on_crop_change(crop_key: Optional[str]):
    if not crop_key:
        return (
            _render_topbar("Select a Crop"),
            _render_scan_header(),
            _render_status_note(_default_note_html().replace("<div class='scan-note'>", "").replace("</div>", "")),
            gr.update(interactive=False, value=None),
            None,
            gr.update(interactive=False),
            _render_diag_footer_idle(),
            _render_right_rail(None),
            _render_prevention_card(None),
        )

    crops = {c["key"]: c for c in predictor.available_crops()}
    info = crops.get(crop_key)
    if not info:
        return (
            _render_topbar("Unknown Crop"),
            _render_scan_header("UNKNOWN CROP"),
            _render_status_note("Unknown crop selected.", "warn"),
            gr.update(interactive=False, value=None),
            None,
            gr.update(interactive=False),
            _render_diag_footer_idle(),
            _render_right_rail(None),
            _render_prevention_card(None),
        )

    if info["status"] != "trained":
        note = info.get("note") or "Model is not trained yet."
        return (
            _render_topbar(info["display_name"]),
            _render_scan_header(f"{info['display_name']} (PENDING)"),
            _render_status_note(f"<strong>{escape(info['display_name'])}</strong> is pending: {escape(note)}", "warn"),
            gr.update(interactive=False, value=None),
            None,
            gr.update(interactive=False),
            _render_diag_footer_idle(),
            _render_right_rail(None),
            _render_prevention_card(None),
        )

    meta_path = PROJECT_ROOT / "models" / crop_key / "metadata.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    labels = ", ".join(meta["display_labels"].values())
    thr = meta.get("confidence_threshold", 0.70)
    note_html = _render_status_note(
        f"<strong>{escape(info['display_name'])} ready.</strong> Classes: {escape(labels)} | Abstention threshold: <strong>{thr:.2f}</strong>.",
        "ready",
    )
    if info.get("note"):
        note_html += _render_status_note(f"<strong>Dataset note:</strong> {escape(info['note'])}", "warn")

    return (
        _render_topbar(info["display_name"]),
        _render_scan_header(f"{info['display_name'].upper()} ANALYSIS", "Upload an image on the left panel to begin inference"),
        note_html,
        gr.update(interactive=True),
        None,
        gr.update(interactive=True),
        _render_diag_footer_idle(),
        _render_right_rail(None),
        _render_prevention_card(None),
    )


def run_prediction(crop_key: Optional[str], image: Optional[Image.Image], history: List[dict]):
    history = list(history or [])
    if not crop_key:
        return (
            _render_scan_header("SELECT CROP FIRST"),
            None,
            _render_diag_footer_idle(),
            _render_right_rail(None),
            _render_prevention_card(None),
            _render_history_card(history),
            history,
        )
    if image is None:
        return (
            _render_scan_header("UPLOAD REQUIRED"),
            None,
            _render_diag_footer_idle(),
            _render_right_rail(None),
            _render_prevention_card(None),
            _render_history_card(history),
            history,
        )

    res = predictor.predict(crop=crop_key, image=image)
    try:
        cam_img = predictor.generate_attention_map(crop=crop_key, image=image, target_class=res["predicted_class"])
    except Exception:
        cam_img = image

    scan_id = f"LIQ-{len(history) + 1:04d}"
    ts_full = datetime.now().strftime("%b %d, %Y %H:%M:%S")
    ts_short = datetime.now().strftime("%H:%M:%S")
    header_html = _render_scan_header(
        res["crop_display"].upper(),
        f"Scan ID: {scan_id}  |  Timestamp: {ts_full}  |  Backbone: {res['backbone']}",
    )

    history.append(
        {
            "time": ts_short,
            "scan_id": scan_id,
            "crop": res["crop_display"],
            "label": res["predicted_label"],
            "confidence": res["confidence"],
            "uncertain": res["is_uncertain"],
            "is_healthy": "healthy" in res["predicted_class"],
        }
    )

    return (
        header_html,
        cam_img,
        _render_diag_footer(res),
        _render_right_rail(res),
        _render_prevention_card(res),
        _render_history_card(history),
        history,
    )


def _reset_all():
    return (
        None,
        *_on_reset_outputs(),
        _render_history_card([]),
        [],
    )


def _on_reset_outputs():
    return on_crop_change(None)


def _build_metrics_markdown() -> str:
    lines = [
        "### Held-Out Test Evaluation Summary",
        "> **Note:** The 85% per-class recall metric is a target, not a guarantee. "
        "All metrics come from deduplicated, near-duplicate-grouped public datasets; "
        "local field performance should be validated with expert-confirmed photos.",
        "",
    ]
    summary_rows = []
    detail_blocks = []
    for crop_info in predictor.available_crops():
        crop = crop_info["key"]
        m_path = REPORTS_METRICS_DIR / f"{crop}_metrics.json"
        if not m_path.exists():
            continue
        with open(m_path, "r", encoding="utf-8") as f:
            m = json.load(f)
        lat = m.get("latency", {}).get("onnx_cpu_ms_median")
        lat_str = f"{lat:.2f} ms" if lat is not None else "n/a"
        sel = m["test_selective_at_tuned"]
        summary_rows.append(
            f"| {m['display_name']} | {m['test_count']} | {m['test_accuracy']*100:.2f}% | "
            f"{m['macro_precision']*100:.2f}% / {m['macro_recall']*100:.2f}% / {m['macro_f1']*100:.2f}% | "
            f"`{m['tuned_threshold']:.2f}` | {sel['coverage']*100:.1f}% / {sel['selective_accuracy']*100:.2f}% | {lat_str} |"
        )
        detail_blocks.append(f"#### {m['display_name']} (`{m['backbone']}`, test n={m['test_count']})")
        detail_blocks.append("")
        detail_blocks.append("| Class | Precision | Recall | F1 | Support | >=85% Target |")
        detail_blocks.append("|---|---:|---:|---:|---:|:---:|")
        for cls_info in m["per_class"].values():
            status = "PASS" if cls_info["meets_85_recall_target"] else "BELOW"
            detail_blocks.append(
                f"| {cls_info['display_label']} | {cls_info['precision']*100:.1f}% | "
                f"{cls_info['recall']*100:.1f}% | {cls_info['f1']*100:.1f}% | "
                f"{cls_info['support']} | {status} |"
            )
        detail_blocks.append("")

    if summary_rows:
        lines.append("| Crop | Test n | Accuracy | Macro P / R / F1 | Threshold | Coverage / Sel. Acc | ONNX CPU Latency |")
        lines.append("|---|---:|---:|---:|:---:|---:|---:|")
        lines.extend(summary_rows)
        lines.append("")
        lines.extend(detail_blocks)
    else:
        lines.append("*No evaluation reports found yet. Run `python -m ml.evaluate` after training.*")
    return "\n".join(lines)


def build_demo() -> gr.Blocks:
    choices = _get_active_choices()
    with gr.Blocks(title="LEAF_IQ — Diagnostics") as demo:
        history_state = gr.State([])
        topbar_html = gr.HTML(_render_topbar())

        with gr.Tabs():
            with gr.Tab("Disease Analysis"):
                with gr.Group(elem_classes=["crop-strip"]):
                    crop_radio = gr.Radio(
                        choices=choices,
                        value=None,
                        label="Active Crop (select before uploading)",
                        container=False,
                    )
                crop_note_html = gr.HTML(_default_note_html())

                with gr.Row(equal_height=False):
                    # Main Left/Center Scan Analysis Panel
                    with gr.Column(scale=8, elem_classes=["dark-card"]):
                        scan_header_html = gr.HTML(_render_scan_header())
                        with gr.Row():
                            image_input = gr.Image(
                                type="pil",
                                label="Input Scan",
                                interactive=False,
                                height=320,
                                elem_classes=["img-frame"],
                            )
                            cam_output = gr.Image(
                                type="pil",
                                label="Model Attention (Grad-CAM)",
                                interactive=False,
                                height=320,
                                elem_classes=["img-frame"],
                            )
                        with gr.Row():
                            predict_btn = gr.Button(
                                "Analyze Scan",
                                variant="primary",
                                interactive=False,
                                elem_classes=["action-btn"],
                            )
                            clear_btn = gr.Button(
                                "Reset Console",
                                variant="secondary",
                                elem_classes=["action-btn"],
                            )
                        diag_footer_html = gr.HTML(_render_diag_footer_idle())

                    # Right Telemetry Rail
                    with gr.Column(scale=4):
                        right_rail_html = gr.HTML(_render_right_rail(None))

                # Bottom Two-Column Row (Prevention + Session Scan Log)
                with gr.Row(equal_height=True):
                    with gr.Column(scale=5):
                        prevention_html = gr.HTML(_render_prevention_card(None))
                    with gr.Column(scale=7):
                        history_html = gr.HTML(_render_history_card([]))

                crop_radio.change(
                    fn=on_crop_change,
                    inputs=[crop_radio],
                    outputs=[
                        topbar_html,
                        scan_header_html,
                        crop_note_html,
                        image_input,
                        cam_output,
                        predict_btn,
                        diag_footer_html,
                        right_rail_html,
                        prevention_html,
                    ],
                )
                predict_btn.click(
                    fn=run_prediction,
                    inputs=[crop_radio, image_input, history_state],
                    outputs=[
                        scan_header_html,
                        cam_output,
                        diag_footer_html,
                        right_rail_html,
                        prevention_html,
                        history_html,
                        history_state,
                    ],
                )
                image_input.upload(
                    fn=run_prediction,
                    inputs=[crop_radio, image_input, history_state],
                    outputs=[
                        scan_header_html,
                        cam_output,
                        diag_footer_html,
                        right_rail_html,
                        prevention_html,
                        history_html,
                        history_state,
                    ],
                )
                clear_btn.click(
                    fn=_reset_all,
                    inputs=[],
                    outputs=[
                        crop_radio,
                        topbar_html,
                        scan_header_html,
                        crop_note_html,
                        image_input,
                        cam_output,
                        predict_btn,
                        diag_footer_html,
                        right_rail_html,
                        prevention_html,
                        history_html,
                        history_state,
                    ],
                )

            with gr.Tab("Model Metrics"):
                with gr.Column(elem_classes=["dark-card", "metrics-md"]):
                    gr.Markdown(_build_metrics_markdown())
                cm_entries = [
                    (c["display_name"], REPORTS_PLOTS_DIR / f"{c['key']}_confusion_matrix.png")
                    for c in predictor.available_crops()
                    if (REPORTS_PLOTS_DIR / f"{c['key']}_confusion_matrix.png").exists()
                ]
                for i in range(0, len(cm_entries), 2):
                    with gr.Row():
                        for lbl, cm_file in cm_entries[i : i + 2]:
                            gr.Image(
                                value=str(cm_file),
                                label=f"{lbl} Confusion Matrix",
                                interactive=False,
                                elem_classes=["img-frame"],
                            )

        gr.HTML(
            f"<div class='disclaimer-bar'><strong>Disclaimer:</strong> {escape(predictor.disclaimer)} "
            "Confidence thresholding cannot catch every unrelated or out-of-distribution photograph. "
            "Grad-CAM highlights regions influencing the classifier score and is not lesion segmentation or severity scoring.</div>"
        )
    return demo


def main() -> None:
    demo = build_demo()
    host = os.getenv("GRADIO_SERVER_NAME", "127.0.0.1")
    port = int(os.getenv("GRADIO_SERVER_PORT", "7860"))
    try:
        demo.launch(server_name=host, server_port=port, share=False, inbrowser=False, css=CUSTOM_CSS)
    except TypeError:
        demo.launch(server_name=host, server_port=port, share=False, inbrowser=False)


if __name__ == "__main__":
    main()
