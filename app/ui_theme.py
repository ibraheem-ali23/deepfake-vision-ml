"""Look and feel of the dashboard: theme tokens, page CSS, chart styling and the
HTML building blocks (header, verdict dossier, gauge, frame inspector, filmstrip,
KPI cards, tables).

Two palettes share one stylesheet: every rule reads CSS variables, and
``page_css`` fills them from the active palette. Colour carries meaning only for
the verdict: vermilion / amber mark FAKE and suspicious frames, teal marks REAL
and verified metrics; everything else is neutral ink.
"""

from __future__ import annotations

import base64
import html
import math

import altair as alt
import cv2
import numpy as np
import pandas as pd

PALETTES = {
    "dark": {"bg": "#0B0D11", "panel": "#13171F", "inset": "#1A202B", "line": "#262E3D",
             "text": "#F1F4F8", "muted": "#8D99AE", "mat": "#F4F3EF"},
    "light": {"bg": "#F6F5F1", "panel": "#FFFFFF", "inset": "#EFEDE7", "line": "#E2DFD7",
              "text": "#14181F", "muted": "#5C6470", "mat": "#FFFFFF"},
}
FAKE, AMBER, REAL = "#E5484D", "#E5A00D", "#12A594"

SERIF = "'Source Serif', Georgia, 'Times New Roman', serif"
SANS = "'Source Sans', 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "'Source Code Pro', Consolas, 'Courier New', monospace"
# SVGs shown as <img> cannot use the page's web fonts
SVG_MONO = "Consolas, 'Cascadia Mono', 'Courier New', monospace"
CHART_MONO = "Source Code Pro, Consolas, monospace"


def palette(dark: bool) -> dict[str, str]:
    return PALETTES["dark" if dark else "light"]


def verdict_color(verdict: str) -> str:
    return FAKE if verdict == "FAKE" else REAL


def esc(text) -> str:
    return html.escape(str(text))


# ---------------------------------------------------------------------------
# Page stylesheet
# ---------------------------------------------------------------------------
def page_css(p: dict[str, str]) -> str:
    variables = "".join(f"--fss-{k}:{v};" for k, v in p.items())
    return f"""<style>
:root {{{variables} --fss-fake:{FAKE}; --fss-amber:{AMBER}; --fss-real:{REAL};
        --fss-serif:{SERIF}; --fss-sans:{SANS}; --fss-mono:{MONO};}}

/* canvas, header bar and sidebar */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
  background: var(--fss-bg) !important; color: var(--fss-text);}}
.stApp {{font-family: var(--fss-sans);}}
[data-testid="stHeader"] {{background: var(--fss-bg) !important; border-bottom: 1px solid var(--fss-line);}}
[data-testid="stAppDeployButton"], [data-testid="stDecoration"] {{display: none !important;}}
[data-testid="stToolbar"] button, [data-testid="stToolbar"] svg {{color: var(--fss-muted) !important;}}
[data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child {{background: var(--fss-panel) !important;}}
[data-testid="stSidebar"] {{border-right: 1px solid var(--fss-line) !important;}}
[data-testid="stSidebarCollapseButton"] button, [data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapsedControl"] button {{color: var(--fss-muted) !important;}}
[data-testid="stMainBlockContainer"] {{max-width: 1400px; padding-top: 5.2rem; padding-bottom: 4rem;}}

/* typography */
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p, [data-testid="stText"] {{color: var(--fss-text);}}
h1, h2, h3, h4 {{font-family: var(--fss-serif) !important; color: var(--fss-text) !important;
  font-weight: 600 !important; letter-spacing: -0.015em;}}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{color: var(--fss-muted) !important;}}
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label {{font-family: var(--fss-mono) !important;
  font-size: 0.66rem !important; letter-spacing: 0.14em; text-transform: uppercase; color: var(--fss-muted) !important;}}
code {{font-family: var(--fss-mono) !important; background: var(--fss-inset) !important; color: var(--fss-text) !important;}}
hr {{border-color: var(--fss-line) !important;}}

/* inputs, selects and their menus */
[data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="base-input"] {{
  background: var(--fss-inset) !important; border-color: var(--fss-line) !important; border-radius: 2px !important;}}
[data-baseweb="select"] *, [data-baseweb="input"] input {{color: var(--fss-text) !important;}}
[data-baseweb="select"] svg {{fill: var(--fss-muted) !important;}}
[data-testid="stSelectbox"] [role="group"] {{background: var(--fss-inset) !important; border: 1px solid var(--fss-line) !important;
  border-radius: 2px !important;}}
[data-testid="stSelectbox"] input {{color: var(--fss-text) !important; -webkit-text-fill-color: var(--fss-text);}}
[data-testid="stSelectbox"] button svg {{color: var(--fss-muted) !important;}}
.react-aria-Popover, [role="listbox"] {{background: var(--fss-panel) !important; border-color: var(--fss-line) !important;}}
[data-baseweb="popover"] > div, [data-baseweb="menu"], ul[role="listbox"] {{
  background: var(--fss-panel) !important; border-color: var(--fss-line) !important; border-radius: 2px !important;}}
ul[role="listbox"] li, [role="option"] {{color: var(--fss-text) !important; background: transparent !important;}}
ul[role="listbox"] li:hover, [role="option"]:hover, [role="option"][aria-selected="true"] {{background: var(--fss-inset) !important;}}

/* radio buttons and toggles */
[data-testid="stRadio"] label p, [data-testid="stCheckbox"] label p {{color: var(--fss-text) !important; font-size: 0.9rem;}}
[data-testid="stRadioOption"] > div > div:first-child {{background: transparent !important; border: 1px solid var(--fss-muted) !important;}}
[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child {{background: var(--fss-text) !important;
  border-color: var(--fss-text) !important;}}
[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child > div {{background: var(--fss-panel) !important;}}
[data-testid="stCheckbox"] label > span + div {{background: var(--fss-line) !important; box-shadow: none !important;}}
[data-testid="stCheckbox"] label > span + div > div {{background: var(--fss-muted) !important; box-shadow: none !important;}}
[data-testid="stCheckbox"][data-selected="true"] label > span + div {{background: var(--fss-text) !important;}}
[data-testid="stCheckbox"][data-selected="true"] label > span + div > div {{background: var(--fss-panel) !important;}}

/* buttons */
[data-testid="stBaseButton-primary"] {{background: var(--fss-text) !important; border: 1px solid var(--fss-text) !important;
  border-radius: 2px !important; min-height: 2.6rem;}}
[data-testid="stBaseButton-primary"] p {{color: var(--fss-bg) !important; font-family: var(--fss-mono); font-size: 0.74rem;
  letter-spacing: 0.16em; text-transform: uppercase; font-weight: 600;}}
[data-testid="stBaseButton-primary"]:hover {{opacity: 0.88;}}
[data-testid="stBaseButton-primary"]:disabled {{opacity: 0.3;}}
[data-testid="stBaseButton-secondary"] {{background: transparent !important; border: 1px solid var(--fss-line) !important;
  border-radius: 2px !important;}}
[data-testid="stBaseButton-secondary"] p {{color: var(--fss-text) !important; font-size: 0.86rem;}}
[data-testid="stBaseButton-secondary"]:hover {{border-color: var(--fss-muted) !important;}}
[data-testid="stButtonGroup"] button[role="radio"] {{background: var(--fss-inset) !important; border: 1px solid var(--fss-line) !important;
  border-radius: 0 !important; min-height: 2rem;}}
[data-testid="stButtonGroup"] button[role="radio"][aria-checked="true"] {{background: var(--fss-text) !important;
  border-color: var(--fss-text) !important;}}
[data-testid="stButtonGroup"] button[role="radio"] p {{font-family: var(--fss-mono); font-size: 0.7rem; letter-spacing: 0.1em;
  text-transform: uppercase; color: var(--fss-muted) !important;}}
[data-testid="stButtonGroup"] button[role="radio"][aria-checked="true"] p {{color: var(--fss-bg) !important;}}

/* file uploader */
[data-testid="stFileUploaderDropzone"] {{background: var(--fss-inset) !important; border: 1px dashed var(--fss-line) !important;
  border-radius: 2px !important;}}
[data-testid="stFileUploaderDropzone"] span, [data-testid="stFileUploaderDropzone"] small,
[data-testid="stFileUploaderDropzone"] svg {{color: var(--fss-muted) !important;}}
[data-testid="stFileChip"] {{background: var(--fss-panel) !important; border: 1px solid var(--fss-line) !important;
  border-radius: 2px !important;}}
[data-testid="stFileChip"] *, [data-testid="stFileChipName"] {{color: var(--fss-text) !important;}}
[data-testid="stFileChip"] svg {{color: var(--fss-muted) !important;}}

/* tabs */
[data-testid="stTabs"] [role="tablist"] {{border-bottom: 1px solid var(--fss-line); gap: 1.8rem;}}
[data-testid="stTab"] {{background: transparent !important; padding-left: 0 !important; padding-right: 0 !important;}}
[data-testid="stTab"] p {{font-family: var(--fss-mono) !important; font-size: 0.72rem !important; letter-spacing: 0.16em;
  text-transform: uppercase; color: var(--fss-muted) !important;}}
[data-testid="stTab"][aria-selected="true"] p {{color: var(--fss-text) !important;}}
[data-testid="stTab"] .react-aria-SelectionIndicator {{background: var(--fss-text) !important; height: 1px !important;}}

/* expander, slider, progress, alerts */
[data-testid="stExpander"] details {{background: var(--fss-panel) !important; border: 1px solid var(--fss-line) !important;
  border-radius: 2px !important;}}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary * {{color: var(--fss-text) !important;}}
[data-testid="stSlider"] [role="slider"] {{background: var(--fss-text) !important; border-radius: 1px !important;
  box-shadow: none !important; width: 0.7rem !important; height: 1.1rem !important;}}
[data-testid="stSliderThumbValue"], [data-testid="stSliderTickBar"] * {{font-family: var(--fss-mono) !important;
  color: var(--fss-muted) !important; font-size: 0.7rem !important;}}
[data-testid="stSlider"] [data-testid="stSliderThumbValue"] {{color: var(--fss-text) !important;}}
[data-testid="stProgress"] p {{font-family: var(--fss-mono); font-size: 0.72rem; color: var(--fss-muted) !important;}}
[data-testid="stAlertContainer"] {{background: var(--fss-inset) !important; border: 1px solid var(--fss-line) !important;
  border-left: 2px solid var(--fss-muted) !important; border-radius: 2px !important;}}
[data-testid="stAlertContainer"] p, [data-testid="stAlertContainer"] svg {{color: var(--fss-text) !important;}}
[data-testid="stAlertContentWarning"] {{border-left-color: var(--fss-amber) !important;}}
[data-testid="stVideo"] {{border: 1px solid var(--fss-line); background: #000;}}
#vg-tooltip-element {{background: var(--fss-panel) !important; color: var(--fss-text) !important; border: 1px solid var(--fss-line) !important;
  border-radius: 2px !important; box-shadow: none !important; font-family: var(--fss-mono) !important; font-size: 11px !important;}}
#vg-tooltip-element td.key {{color: var(--fss-muted) !important;}}
[data-testid="stVegaLiteChart"] summary, .vega-embed .vega-actions {{display: none !important;}}

/* framed panels and figures (st.container(key="panel_*" / "fig_*")) */
[class*="st-key-panel_"], [class*="st-key-fig_"] {{background: var(--fss-panel); border: 1px solid var(--fss-line);
  border-radius: 2px; padding: 14px 18px 18px;}}
[class*="st-key-fig_"] [data-testid="stImage"] img {{background: var(--fss-mat); border: 1px solid var(--fss-line); padding: 8px;}}
[class*="st-key-fig_"] [data-testid="stImageCaption"] {{display: none;}}

/* ---- custom components ---- */
.fss-k {{font-family: var(--fss-mono); font-size: 0.64rem; letter-spacing: 0.16em; text-transform: uppercase; color: var(--fss-muted);}}
.fss-mono {{font-family: var(--fss-mono); font-variant-numeric: tabular-nums;}}
.fss-label {{font-family: var(--fss-mono); font-size: 0.64rem; letter-spacing: 0.18em; text-transform: uppercase;
  color: var(--fss-muted); border-top: 1px solid var(--fss-line); padding-top: 0.9rem; margin: 0.6rem 0 0.2rem;}}
.fss-label b {{color: var(--fss-text); font-weight: 500; margin-right: 0.5rem;}}
.fss-section {{display: flex; align-items: baseline; gap: 0.9rem; margin: 1.6rem 0 0.7rem; border-bottom: 1px solid var(--fss-line);
  padding-bottom: 0.45rem;}}
.fss-section .n {{font-family: var(--fss-mono); font-size: 0.7rem; color: var(--fss-muted); letter-spacing: 0.12em;}}
.fss-section h3 {{margin: 0 !important; padding: 0 !important; font-size: 1.3rem !important;}}
.fss-section .aside {{margin-left: auto; font-family: var(--fss-mono); font-size: 0.68rem; color: var(--fss-muted);
  letter-spacing: 0.08em; text-transform: uppercase;}}
.fss-panel-head {{display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 0.6rem;}}

.fss-corners {{position: relative;}}
.fss-corners::before, .fss-corners::after {{content: ""; position: absolute; width: 10px; height: 10px; pointer-events: none;}}
.fss-corners::before {{top: -1px; left: -1px; border-top: 1px solid var(--fss-text); border-left: 1px solid var(--fss-text);}}
.fss-corners::after {{bottom: -1px; right: -1px; border-bottom: 1px solid var(--fss-text); border-right: 1px solid var(--fss-text);}}

.fss-header {{background: var(--fss-panel); border: 1px solid var(--fss-line); padding: 18px 22px 0; margin-bottom: 0.6rem;}}
.fss-header .eyebrow {{font-family: var(--fss-mono); font-size: 0.64rem; letter-spacing: 0.2em; color: var(--fss-muted);
  text-transform: uppercase;}}
.fss-header .title {{font-family: var(--fss-serif); font-size: 1.95rem; line-height: 1.15; color: var(--fss-text);
  font-weight: 600; letter-spacing: -0.02em; margin: 4px 0 2px;}}
.fss-header .subtitle {{color: var(--fss-muted); font-size: 0.92rem;}}
.fss-pills {{display: flex; flex-wrap: wrap; gap: 6px; margin: 14px -22px 0; padding: 10px 22px;
  border-top: 1px solid var(--fss-line);}}
.fss-pill {{display: inline-flex; gap: 8px; align-items: center; border: 1px solid var(--fss-line); background: var(--fss-inset);
  padding: 5px 9px; font-family: var(--fss-mono); font-size: 0.68rem; letter-spacing: 0.06em;}}
.fss-pill .k {{color: var(--fss-muted); text-transform: uppercase; letter-spacing: 0.12em;}}
.fss-pill .v {{color: var(--fss-text);}}
.fss-pill .dot {{width: 6px; height: 6px; border-radius: 50%; background: var(--fss-muted);}}
.fss-pill.warn .dot {{background: var(--fss-amber);}}

.fss-preview {{background: var(--fss-panel); border: 1px solid var(--fss-line); padding: 10px;}}
.fss-preview img {{width: 100%; display: block; border: 1px solid var(--fss-line);}}
.fss-preview .meta {{display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-top: 10px;}}
.fss-preview .meta .v {{font-family: var(--fss-mono); color: var(--fss-text); font-size: 0.86rem; font-variant-numeric: tabular-nums;}}
.fss-preview .name {{font-family: var(--fss-mono); font-size: 0.72rem; color: var(--fss-muted); margin-top: 8px; overflow-wrap: anywhere;}}

.fss-dossier {{display: grid; grid-template-columns: minmax(230px, 1.1fr) minmax(220px, 0.9fr) minmax(300px, 1.3fr);
  background: var(--fss-panel); border: 1px solid var(--fss-line); border-left: 4px solid var(--accent); margin-top: 0.4rem;}}
.fss-dossier > div {{padding: 18px 22px;}}
.fss-dossier > div + div {{border-left: 1px solid var(--fss-line);}}
.fss-verdict {{font-family: var(--fss-serif); font-size: 3.3rem; font-weight: 700; line-height: 1; color: var(--accent);
  letter-spacing: 0.02em; margin: 10px 0 8px;}}
.fss-dossier .sub {{color: var(--fss-text); font-size: 0.92rem;}}
.fss-dossier .sub span {{color: var(--fss-muted);}}
.fss-chip {{display: inline-block; font-family: var(--fss-mono); font-size: 0.64rem; letter-spacing: 0.12em; text-transform: uppercase;
  padding: 3px 7px; margin: 12px 6px 0 0; border: 1px solid var(--fss-amber); color: var(--fss-amber);}}
.fss-gauge {{display: flex; align-items: center; justify-content: center;}}
.fss-gauge img {{width: 100%; max-width: 290px;}}
.fss-telemetry {{display: grid; grid-template-columns: 1fr 1fr; gap: 0; align-content: center;}}
.fss-telemetry .cell {{padding: 9px 0 9px; border-bottom: 1px solid var(--fss-line);}}
.fss-telemetry .cell:nth-child(odd) {{padding-right: 14px;}}
.fss-telemetry .cell:nth-last-child(-n+2) {{border-bottom: none;}}
.fss-telemetry .v {{font-family: var(--fss-mono); font-size: 1.02rem; color: var(--fss-text); margin-top: 3px;
  font-variant-numeric: tabular-nums;}}
.fss-telemetry .v small {{color: var(--fss-muted); font-size: 0.72rem;}}
.fss-notes {{font-family: var(--fss-mono); font-size: 0.72rem; color: var(--fss-muted); margin-top: 8px;}}
.fss-notes div::before {{content: "\\2014  ";}}

.fss-inspector {{display: grid; grid-template-columns: repeat(var(--n), minmax(0, 1fr)) minmax(250px, 1.15fr); gap: 14px;}}
.fss-frame {{background: var(--fss-inset); border: 1px solid var(--fss-line); padding: 8px; margin: 0;}}
.fss-frame .head {{display: flex; justify-content: space-between; margin-bottom: 7px;}}
.fss-frame img {{width: 100%; display: block; aspect-ratio: 1 / 1; object-fit: cover;}}
.fss-readout {{background: var(--fss-inset); border: 1px solid var(--fss-line); padding: 6px 14px;}}
.fss-readout .row {{display: flex; justify-content: space-between; gap: 12px; padding: 7px 0; border-bottom: 1px solid var(--fss-line);}}
.fss-readout .row:last-child {{border-bottom: none;}}
.fss-readout .v {{font-family: var(--fss-mono); font-size: 0.84rem; color: var(--fss-text); text-align: right;
  font-variant-numeric: tabular-nums;}}

.fss-strip {{background: var(--fss-inset); border: 1px solid var(--fss-line); padding: 0 10px; overflow-x: auto;}}
.fss-sprockets {{height: 14px; background-image: radial-gradient(circle at center, var(--fss-line) 0 2.2px, transparent 2.6px);
  background-size: 16px 14px; background-repeat: repeat-x; background-position: center;}}
.fss-strip-grid {{display: grid; gap: 4px; min-width: 720px; padding: 4px 0;}}
.fss-strip-grid .lab {{font-family: var(--fss-mono); font-size: 0.6rem; letter-spacing: 0.14em; color: var(--fss-muted);
  text-transform: uppercase; display: flex; align-items: center;}}
.fss-strip-grid .num {{font-family: var(--fss-mono); font-size: 0.64rem; color: var(--fss-muted); text-align: center;}}
.fss-strip-grid .num i {{display: block; height: 3px; margin-top: 3px;}}
.fss-strip-grid .num.sel {{color: var(--fss-text);}}
.fss-strip-grid img {{width: 100%; display: block; aspect-ratio: 1 / 1; object-fit: cover; border: 1px solid transparent;}}
.fss-strip-grid img.sel {{border-color: var(--fss-text); outline: 1px solid var(--fss-text);}}

.fss-kpis {{display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 0.4rem 0 0.6rem;}}
.fss-kpi {{background: var(--fss-panel); border: 1px solid var(--fss-line); border-top: 2px solid var(--fss-real); padding: 14px 16px;}}
.fss-kpi .v {{font-family: var(--fss-mono); font-size: 1.9rem; color: var(--fss-text); line-height: 1.1; margin-top: 10px;
  font-variant-numeric: tabular-nums;}}
.fss-kpi .v small {{font-size: 0.8rem; color: var(--fss-muted); margin-left: 6px;}}
.fss-kpi .who {{color: var(--fss-text); font-size: 0.88rem; margin-top: 2px;}}
.fss-kpi .vs {{font-family: var(--fss-mono); font-size: 0.7rem; color: var(--fss-muted); margin-top: 10px; padding-top: 8px;
  border-top: 1px solid var(--fss-line);}}

.fss-table-wrap {{overflow-x: auto; border: 1px solid var(--fss-line); background: var(--fss-panel); margin-bottom: 0.9rem;}}
.fss-table {{border-collapse: collapse; width: 100%; font-size: 0.82rem;}}
.fss-table th {{font-family: var(--fss-mono); font-weight: 500; font-size: 0.6rem; letter-spacing: 0.12em; text-transform: uppercase;
  color: var(--fss-muted); text-align: right; padding: 10px 12px; border-bottom: 1px solid var(--fss-line); white-space: nowrap;
  background: var(--fss-inset);}}
.fss-table td {{padding: 9px 12px; border-bottom: 1px solid var(--fss-line); color: var(--fss-text); text-align: right;
  font-family: var(--fss-mono); font-variant-numeric: tabular-nums; white-space: nowrap;}}
.fss-table tr:last-child td {{border-bottom: none;}}
.fss-table th.txt, .fss-table td.txt {{text-align: left; font-family: var(--fss-sans);}}
.fss-table td.best {{color: var(--fss-real); font-weight: 600;}}
.fss-figcap {{display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px;}}
.fss-figcap .t {{color: var(--fss-text); font-size: 0.9rem;}}
.fss-note {{font-size: 0.82rem; color: var(--fss-muted); line-height: 1.5;}}
</style>"""


# ---------------------------------------------------------------------------
# Charts (Altair / Vega-Lite)
# ---------------------------------------------------------------------------
def style_chart(chart: alt.Chart, p: dict[str, str]) -> alt.Chart:
    """Transparent background, hairline grid and monospace axes in the active palette."""
    return (chart.configure(background="transparent", font=CHART_MONO)
            .configure_view(stroke=None)
            .configure_axis(labelColor=p["muted"], titleColor=p["muted"], gridColor=p["line"], domainColor=p["line"],
                            tickColor=p["line"], labelFont=CHART_MONO, titleFont=CHART_MONO, labelFontSize=10,
                            titleFontSize=10, titleFontWeight="normal", titlePadding=10)
            .configure_legend(labelColor=p["muted"], titleColor=p["muted"], labelFont=CHART_MONO, titleFont=CHART_MONO,
                              orient="top", labelFontSize=10, titleFontSize=10, symbolType="square"))


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------
def img_uri(img_bgr: np.ndarray, width: int | None = None, quality: int = 85) -> str:
    """JPEG data URI of a BGR image, optionally resized to ``width`` pixels."""
    if width and img_bgr.shape[1] != width:
        h = max(1, round(img_bgr.shape[0] * width / img_bgr.shape[1]))
        img_bgr = cv2.resize(img_bgr, (width, h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def timestamp(seconds: float) -> str:
    m, s = divmod(max(seconds, 0.0), 60)
    return f"{int(m):02d}:{s:05.2f}"


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def sidebar_label(number: str, text: str) -> str:
    return f'<div class="fss-label"><b>{esc(number)}</b>/&nbsp; {esc(text)}</div>'


def section(number: str, title: str, aside: str = "") -> str:
    aside_html = f'<span class="aside">{esc(aside)}</span>' if aside else ""
    return f'<div class="fss-section"><span class="n">{esc(number)}</span><h3>{esc(title)}</h3>{aside_html}</div>'


def panel_head(label: str, right: str = "") -> str:
    return f'<div class="fss-panel-head"><span class="fss-k">{esc(label)}</span><span class="fss-k">{esc(right)}</span></div>'


def header(title: str, subtitle: str, pills: list[tuple[str, str, bool]]) -> str:
    """Studio header; ``pills`` are (key, value, warn) status readouts."""
    pill_html = "".join(f'<span class="fss-pill{" warn" if warn else ""}"><span class="dot"></span>'
                        f'<span class="k">{esc(k)}</span><span class="v">{esc(v)}</span></span>' for k, v, warn in pills)
    return (f'<div class="fss-header fss-corners"><div><div class="eyebrow">Forensic screening studio &nbsp;/&nbsp; '
            f'video authenticity</div><div class="title">{esc(title)}</div><div class="subtitle">{esc(subtitle)}</div></div>'
            f'<div class="fss-pills">{pill_html}</div></div>')


def preview(thumb_uri: str, name: str, facts: list[tuple[str, str]]) -> str:
    cells = "".join(f'<div><div class="fss-k">{esc(k)}</div><div class="v">{esc(v)}</div></div>' for k, v in facts)
    img = f'<img src="{thumb_uri}" alt="Middle frame of {esc(name)}">' if thumb_uri else ""
    return f'<div class="fss-preview fss-corners">{img}<div class="meta">{cells}</div><div class="name">{esc(name)}</div></div>'


def gauge_svg(prob_fake: float, threshold: float, verdict: str, confidence: float, p: dict[str, str]) -> str:
    """Semicircle instrument for P(fake): scale ticks, threshold marker and a needle."""
    cx, cy, rad = 120, 106, 84
    color = verdict_color(verdict)

    def pt(frac: float, r: float) -> tuple[float, float]:
        a = math.pi * (1 - frac)
        return cx + r * math.cos(a), cy - r * math.sin(a)

    def arc(f0: float, f1: float) -> str:
        (x0, y0), (x1, y1) = pt(f0, rad), pt(f1, rad)
        return f"M {x0:.2f} {y0:.2f} A {rad} {rad} 0 0 1 {x1:.2f} {y1:.2f}"

    prob = min(max(prob_fake, 0.0005), 0.9995)
    ticks = []
    for i in range(21):
        f = i / 20
        major = i % 10 == 0
        (x0, y0), (x1, y1) = pt(f, rad + 7), pt(f, rad + (15 if major else 11))
        ticks.append(f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{p["muted"]}" '
                     f'stroke-width="{1.2 if major else 0.7}"/>')
    (tx0, ty0), (tx1, ty1) = pt(threshold, rad - 9), pt(threshold, rad + 4)
    (nx, ny) = pt(prob, rad - 14)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 158" width="480" height="316" font-family="{SVG_MONO}">
  {''.join(ticks)}
  <path d="{arc(0, 1)}" stroke="{p['line']}" stroke-width="6" fill="none"/>
  <path d="{arc(0, prob)}" stroke="{color}" stroke-width="6" fill="none"/>
  <line x1="{tx0:.1f}" y1="{ty0:.1f}" x2="{tx1:.1f}" y2="{ty1:.1f}" stroke="{p['text']}" stroke-width="1.4" stroke-dasharray="2 1.5"/>
  <line x1="{cx}" y1="{cy}" x2="{nx:.1f}" y2="{ny:.1f}" stroke="{p['text']}" stroke-width="1.6"/>
  <circle cx="{cx}" cy="{cy}" r="3.4" fill="{p['panel']}" stroke="{p['text']}" stroke-width="1.4"/>
  <text x="{cx - rad - 11}" y="{cy + 14}" text-anchor="middle" font-size="8" letter-spacing="1.2" fill="{REAL}">REAL</text>
  <text x="{cx + rad + 11}" y="{cy + 14}" text-anchor="middle" font-size="8" letter-spacing="1.2" fill="{FAKE}">FAKE</text>
  <text x="{cx}" y="{cy + 32}" text-anchor="middle" font-size="22" fill="{p['text']}">{100 * confidence:.1f}%</text>
  <text x="{cx}" y="{cy + 45}" text-anchor="middle" font-size="7.5" letter-spacing="1.4" fill="{p['muted']}">CONFIDENCE IN {verdict}</text>
</svg>"""
    uri = "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<img src="{uri}" alt="P(fake) {100 * prob_fake:.1f} percent; verdict {verdict} with {100 * confidence:.1f} percent confidence">'


def dossier(verdict: str, model_line: tuple[str, str], chips: list[str], gauge: str,
            telemetry: list[tuple[str, str, str]], notes: list[str]) -> str:
    """Verdict strip: badge and model line, gauge, and a 2-column telemetry grid of (key, value, small)."""
    chip_html = "".join(f'<span class="fss-chip">{esc(c)}</span>' for c in chips)
    cells = "".join(f'<div class="cell"><div class="fss-k">{esc(k)}</div><div class="v">{esc(v)}'
                    f'{f" <small>{esc(s)}</small>" if s else ""}</div></div>' for k, v, s in telemetry)
    note_html = "".join(f"<div>{esc(n)}</div>" for n in notes)
    classifier, detector = model_line
    return (f'<div class="fss-dossier" style="--accent:{verdict_color(verdict)}">'
            f'<div><div class="fss-k">Verdict</div><div class="fss-verdict">{esc(verdict)}</div>'
            f'<div class="sub">{esc(classifier)} <span>on faces from</span> {esc(detector)}</div>{chip_html}'
            f'<div class="fss-notes">{note_html}</div></div>'
            f'<div class="fss-gauge">{gauge}</div>'
            f'<div class="fss-telemetry">{cells}</div></div>')


def inspector(views: list[tuple[str, str]], frame_label: str, readouts: list[tuple[str, str, str | None]]) -> str:
    """Framed views of one frame next to a monospace readout of (key, value, colour or None)."""
    frames = "".join(f'<figure class="fss-frame fss-corners"><div class="head"><span class="fss-k">{esc(t)}</span>'
                     f'<span class="fss-k">{esc(frame_label)}</span></div><img src="{u}" alt="{esc(t)}"></figure>'
                     for t, u in views)
    rows = "".join(f'<div class="row"><span class="fss-k">{esc(k)}</span>'
                   f'<span class="v" style="color:{c or "var(--fss-text)"}">{esc(v)}</span></div>' for k, v, c in readouts)
    return f'<div class="fss-inspector" style="--n:{len(views)}">{frames}<div class="fss-readout">{rows}</div></div>'


def filmstrip(rows: list[tuple[str, list[str]]], order: list[int], ticks: dict[int, tuple[str, float]], selected: int) -> str:
    """Contact sheet: one strip per view, frames in ``order``; ``ticks`` maps frame -> (colour, strength 0..1)."""
    n = len(order)
    grid = ['<div class="lab"></div>']
    for k in order:
        color, strength = ticks.get(k, ("transparent", 0.0))
        grid.append(f'<div class="num{" sel" if k == selected else ""}">{k:02d}'
                    f'<i style="background:{color};opacity:{0.15 + 0.85 * strength:.2f}"></i></div>')
    for label, uris in rows:
        grid.append(f'<div class="lab">{esc(label)}</div>')
        grid += [f'<img src="{uris[k]}" class="{"sel" if k == selected else ""}" alt="{esc(label)} frame {k}">' for k in order]
    return (f'<div class="fss-strip"><div class="fss-sprockets"></div>'
            f'<div class="fss-strip-grid" style="grid-template-columns: 52px repeat({n}, minmax(0, 1fr))">{"".join(grid)}</div>'
            f'<div class="fss-sprockets"></div></div>')


def kpi_cards(cards: list[dict]) -> str:
    """Cards of dict(label, value, unit, who, vs)."""
    out = []
    for c in cards:
        unit = f"<small>{esc(c['unit'])}</small>" if c.get("unit") else ""
        out.append(f'<div class="fss-kpi"><div class="fss-k">{esc(c["label"])}</div><div class="v">{esc(c["value"])}{unit}</div>'
                   f'<div class="who">{esc(c.get("who", ""))}</div><div class="vs">{esc(c.get("vs", ""))}</div></div>')
    return f'<div class="fss-kpis">{"".join(out)}</div>'


def cell_text(value: str) -> str:
    """A report value as written, with long floats cut to 4 decimals."""
    try:
        number = float(value)
    except ValueError:
        return value
    decimals = value.split(".")[1] if "." in value else ""
    return f"{number:.4f}" if len(decimals) > 4 and decimals.isdigit() else value


def table(df: pd.DataFrame, better: dict[str, str], text_cols: tuple[str, ...] = ()) -> str:
    """HTML table of a report CSV read as strings; the best value of each column in ``better``
    ("max" / "min") is marked."""
    best = {}
    for col, how in better.items():
        values = pd.to_numeric(df[col], errors="coerce") if col in df else None
        if values is not None and values.notna().any() and len(df) > 1:
            best[col] = values.max() if how == "max" else values.min()
    head = "".join(f'<th class="{"txt" if c in text_cols else ""}">{esc(c)}</th>' for c in df.columns)
    body = []
    for _, row in df.iterrows():
        cells = []
        for c in df.columns:
            v = str(row[c])
            cls = "txt" if c in text_cols else ""
            if c in best and pd.to_numeric(v, errors="coerce") == best[c]:
                cls += " best"
            cells.append(f'<td class="{cls.strip()}">{esc(cell_text(v))}</td>')
        body.append(f"<tr>{''.join(cells)}</tr>")
    return f'<div class="fss-table-wrap"><table class="fss-table"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def figure_caption(number: str, title: str) -> str:
    return f'<div class="fss-figcap"><span class="t">{esc(title)}</span><span class="fss-k">Fig. {esc(number)}</span></div>'
