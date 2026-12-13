"""Streamlit dashboard for the deepfake video detector.

Run from the project root::

    streamlit run app/streamlit_app.py

Tab "Video analysis": upload a video or pick a sample, choose the face detector
and temporal model in the sidebar, and get the verdict, a confidence gauge, a
per-frame timeline, Grad-CAM and ELA views and the annotated video.
Tab "Model Benchmarks": detector comparison and ablation results from reports/.
"""

from __future__ import annotations

import base64
import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import altair as alt  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.models.architectures import MODEL_LABELS, MODEL_NAMES  # noqa: E402
from src.pipeline.inference import (  # noqa: E402
    BOX_SOURCE_LABELS,
    DETECTORS,
    AnalysisResult,
    DeepfakeAnalyzer,
    list_sample_videos,
)
from src.utils.config import get_paths, load_config  # noqa: E402

FAKE, REAL = "#f47230", "#257de0"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
VIDEO_TYPES = ["mp4", "avi", "mov", "mkv", "webm"]

st.set_page_config(page_title="Deepfake Video Analysis", layout="wide", initial_sidebar_state="expanded")
st.html(
    """<style>
    .block-container {padding-top: 2.2rem; max-width: 1280px;}
    h1, h2, h3 {font-weight: 600; letter-spacing: -0.01em;}
    .verdict-card {border: 1px solid #e6e6e6; border-left: 6px solid var(--c); border-radius: 6px; padding: 18px 22px;}
    .verdict-card .label {font-size: 0.8rem; color: #666666; text-transform: uppercase; letter-spacing: 0.06em;}
    .verdict-card .verdict {font-size: 2.6rem; font-weight: 700; color: var(--c); line-height: 1.15;}
    .verdict-card .sub {color: #444444; font-size: 0.92rem; margin-top: 4px;}
    .chip {display: inline-block; font-size: 0.75rem; padding: 2px 8px; border-radius: 10px; margin-top: 10px;
           background: #f2f2f2; color: #444444;}
    .fact {font-size: 0.8rem; color: #666666; margin-bottom: 0;}
    .fact-v {font-size: 1.05rem; color: #191919; margin-bottom: 10px;}
    </style>"""
)


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_analyzer(smoke: bool) -> DeepfakeAnalyzer:
    return DeepfakeAnalyzer(load_config(smoke_test=smoke), smoke_test=smoke)


@st.cache_data(show_spinner=False)
def sample_videos(smoke: bool) -> list[dict]:
    return list_sample_videos(load_config(smoke_test=smoke))


@st.cache_data(show_spinner=False)
def video_info(path: str) -> dict:
    cap = cv2.VideoCapture(path)
    info = {"fps": cap.get(cv2.CAP_PROP_FPS) or 0.0, "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    if info["frames"] > 2:
        cap.set(cv2.CAP_PROP_POS_FRAMES, info["frames"] // 2)
    ok, frame = cap.read()
    cap.release()
    info["thumb"] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None
    return info


def rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def save_upload(upload) -> Path:
    data = upload.getvalue()
    digest = hashlib.sha1(data).hexdigest()[:12]
    safe = re.sub(r"[^A-Za-z0-9_.\-]+", "_", Path(upload.name).name)
    out = get_paths(load_config()).root / "runs" / "inference" / "uploads" / f"{digest}_{safe}"
    if not out.is_file():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    return out


# ---------------------------------------------------------------------------
# Visual components
# ---------------------------------------------------------------------------
def styled(chart: alt.Chart) -> alt.Chart:
    return (chart.configure_view(stroke=None)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domainColor="#cccccc",
                            tickColor="#cccccc", labelFontSize=11, titleFontSize=11, titleFontWeight="normal")
            .configure_legend(labelColor=MUTED, titleColor=MUTED, orient="top", labelFontSize=11, titleFontSize=11))


def verdict_card(r: AnalysisResult) -> str:
    c = FAKE if r.verdict == "FAKE" else REAL
    chips = ""
    if r.low_confidence:
        chips += '<span class="chip">Low confidence</span> '
    if r.smoke_checkpoints:
        chips += '<span class="chip">Smoke-test models</span>'
    return (f'<div class="verdict-card" style="--c:{c}"><div class="label">Verdict</div>'
            f'<div class="verdict">{r.verdict}</div>'
            f'<div class="sub">{MODEL_LABELS[r.classifier]} on faces from {DETECTORS[r.detector]}</div>{chips}</div>')


def gauge_svg(prob_fake: float, threshold: float, verdict: str, confidence: float) -> str:
    """Semicircle gauge of P(fake); the tick marks the decision threshold."""
    cx, cy, rad, w = 120, 112, 92, 16

    def pt(frac: float, r: float = rad):
        a = np.pi * (1 - frac)
        return cx + r * np.cos(a), cy - r * np.sin(a)

    def arc(f0: float, f1: float) -> str:
        (x0, y0), (x1, y1) = pt(f0), pt(f1)
        return f"M {x0:.2f} {y0:.2f} A {rad} {rad} 0 0 1 {x1:.2f} {y1:.2f}"

    color = FAKE if verdict == "FAKE" else REAL
    p = float(np.clip(prob_fake, 0.0005, 0.9995))
    (tx0, ty0), (tx1, ty1) = pt(threshold, rad - w / 2 - 6), pt(threshold, rad + w / 2 + 6)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 150" width="480" height="300"
  font-family="'Source Sans Pro', 'Segoe UI', Helvetica, Arial, sans-serif">
  <path d="{arc(0, 1)}" stroke="{GRID}" stroke-width="{w}" fill="none" stroke-linecap="butt"/>
  <path d="{arc(0, p)}" stroke="{color}" stroke-width="{w}" fill="none" stroke-linecap="butt"/>
  <line x1="{tx0:.1f}" y1="{ty0:.1f}" x2="{tx1:.1f}" y2="{ty1:.1f}" stroke="{TEXT}" stroke-width="2"/>
  <text x="{cx}" y="{cy - 18}" text-anchor="middle" font-size="30" font-weight="700" fill="{TEXT}">{100 * confidence:.1f}%</text>
  <text x="{cx}" y="{cy + 2}" text-anchor="middle" font-size="11" fill="{MUTED}">confidence in {verdict}</text>
  <text x="{cx - rad}" y="{cy + 22}" text-anchor="middle" font-size="10" fill="{MUTED}">REAL</text>
  <text x="{cx + rad}" y="{cy + 22}" text-anchor="middle" font-size="10" fill="{MUTED}">FAKE</text>
  <text x="{cx}" y="{cy + 34}" text-anchor="middle" font-size="10" fill="{MUTED}">P(fake) = {100 * prob_fake:.1f}%  |  threshold {100 * threshold:.0f}%</text>
</svg>"""
    # st.html sanitises inline SVG, so the gauge is embedded as an image
    uri = "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return (f'<div style="text-align:center"><img src="{uri}" style="width:100%;max-width:300px" '
            f'alt="P(fake) {100 * prob_fake:.1f} percent, verdict {verdict}"></div>')


def fact(label: str, value: str) -> str:
    return f'<p class="fact">{label}</p><p class="fact-v">{value}</p>'


TIMELINE_METRICS = {
    "influence": ("Influence on verdict", "Logit change (positive = towards FAKE)"),
    "frame_fake_prob": ("Per-frame P(fake)", "P(fake)"),
    "attention": ("Temporal attention", "Attention weight"),
    "cam_energy": ("Grad-CAM energy", "Mean activation (relative)"),
    "ela_mean": ("ELA level", "Mean error level"),
}


def timeline_chart(df: pd.DataFrame, metric: str, selected: int, threshold: float) -> alt.Chart:
    d = df.copy()
    d["selected"] = d["index"] == selected
    d["box_source_label"] = d["box_source"].map(BOX_SOURCE_LABELS).fillna(d["box_source"])
    title = TIMELINE_METRICS[metric][1]
    tooltip = [alt.Tooltip("index:Q", title="Sample"), alt.Tooltip("frame_index:Q", title="Video frame"),
               alt.Tooltip("time_s:Q", title="Time (s)", format=".2f"),
               alt.Tooltip(f"{metric}:Q", title=TIMELINE_METRICS[metric][0], format=".4f"),
               alt.Tooltip("box_source_label:N", title="Face box")]
    if d["top_region"].notna().any():
        tooltip.append(alt.Tooltip("top_region:N", title="Grad-CAM focus"))
    x = alt.X("index:O", title="Sampled frame", axis=alt.Axis(labelAngle=0))
    opacity = alt.condition(alt.datum.selected, alt.value(1.0), alt.value(0.55))
    if metric == "influence":
        d["direction"] = np.where(d["influence"] >= 0, "towards FAKE", "towards REAL")
        color = alt.Color("direction:N", title=None,
                          scale=alt.Scale(domain=["towards FAKE", "towards REAL"], range=[FAKE, REAL]))
    else:
        color = alt.value(REAL)
    bars = alt.Chart(d).mark_bar(cornerRadiusEnd=2, size=22).encode(
        x=x, y=alt.Y(f"{metric}:Q", title=title), color=color, opacity=opacity, tooltip=tooltip)
    layers = [bars]
    rule_y = 0.0 if metric == "influence" else (threshold if metric == "frame_fake_prob" else None)
    if rule_y is not None:
        layers.append(alt.Chart(pd.DataFrame({"y": [rule_y]})).mark_rule(color="#9e9e9e", strokeDash=[4, 3])
                      .encode(y="y:Q"))
    return styled(alt.layer(*layers).properties(height=240))


def region_chart(regions: dict) -> alt.Chart:
    d = pd.DataFrame([{"region": k, **v} for k, v in regions.items()])
    d["share_pct"] = 100 * d["share"]
    d["area_pct"] = 100 * d["area"]
    return styled(alt.Chart(d).mark_bar(color=REAL, cornerRadiusEnd=2, size=16).encode(
        y=alt.Y("region:N", sort="-x", title=None),
        x=alt.X("share_pct:Q", title="Share of Grad-CAM activation (%)"),
        tooltip=[alt.Tooltip("region:N", title="Region"), alt.Tooltip("share_pct:Q", title="Share (%)", format=".1f"),
                 alt.Tooltip("area_pct:Q", title="Area of crop (%)", format=".1f"),
                 alt.Tooltip("relative_intensity:Q", title="Relative intensity", format=".2f")],
    ).properties(height=230))


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
full = get_analyzer(False).available()
smoke = get_analyzer(True).available()
has_full = any(full["detectors"].values()) and any(full["classifiers"].values())
has_smoke = any(smoke["detectors"].values()) and any(smoke["classifiers"].values())

with st.sidebar:
    st.markdown("### Configuration")
    modes = [m for m, ok in (("Trained models", has_full), ("Smoke-test models", has_smoke)) if ok]
    if not modes:
        st.error("No checkpoints found. Train the detectors and classifiers first (see README).")
        st.stop()
    mode = st.radio("Checkpoints", modes, help="Smoke-test models come from the 2-epoch synthetic-data runs.")
    use_smoke = mode == "Smoke-test models"
    analyzer = get_analyzer(use_smoke)
    avail = analyzer.available()

    det_opts = [k for k in DETECTORS if avail["detectors"][k]]
    cls_opts = [k for k in MODEL_NAMES if avail["classifiers"][k]]
    inf = analyzer.cfg.get("inference", {})
    det_default = det_opts.index(inf.get("default_detector")) if inf.get("default_detector") in det_opts else 0
    cls_default = cls_opts.index(inf.get("default_classifier")) if inf.get("default_classifier") in cls_opts else 0
    detector = st.selectbox("Face detector", det_opts, index=det_default, format_func=DETECTORS.get)
    classifier = st.selectbox("Temporal model", cls_opts, index=cls_default, format_func=MODEL_LABELS.get)
    st.markdown("### Views")
    enable_gradcam = st.toggle("Grad-CAM", value=True, help="Where the CNN looked when making the decision.")
    enable_ela = st.toggle("Error level analysis", value=True, help="JPEG re-compression differences per crop.")
    make_video = st.toggle("Annotated video", value=True)
    missing = [DETECTORS[k] for k in DETECTORS if k not in det_opts] + [MODEL_LABELS[k] for k in MODEL_NAMES if k not in cls_opts]
    if missing:
        st.caption("Not trained yet: " + ", ".join(missing))
    st.caption(f"Device: {analyzer.device}")

st.title("Deepfake Video Analysis")
st.caption("Face detection, a temporal CNN classifier, and Grad-CAM / ELA forensics on sampled video frames.")
if use_smoke:
    st.warning("Smoke-test models are selected. They were trained for two epochs on synthetic videos, so the "
               "verdicts demonstrate the pipeline but carry no real meaning.")

tab_analysis, tab_bench = st.tabs(["Video analysis", "Model Benchmarks"])

# ---------------------------------------------------------------------------
# Tab 1 - analysis
# ---------------------------------------------------------------------------
with tab_analysis:
    src_col, info_col = st.columns([3, 2], gap="large")
    with src_col:
        source = st.segmented_control("Source", ["Upload a video", "Sample video"], default="Sample video",
                                      required=True)
        video_path: Path | None = None
        if source == "Upload a video":
            upload = st.file_uploader("Video file", type=VIDEO_TYPES)
            if upload is not None:
                video_path = save_upload(upload)
        else:
            samples = sample_videos(use_smoke)
            if not samples:
                st.info("No sample videos found under the data folder.")
            else:
                order = {"test": 0, "val": 1, "train": 2}
                samples = sorted(samples, key=lambda v: (order.get(v["split"], 3), v["video_id"]))
                pick = st.selectbox("Sample video", range(len(samples)),
                                    format_func=lambda i: f"{samples[i]['stem']}  ({samples[i]['label']}, {samples[i]['split']} split)")
                video_path = Path(samples[pick]["path"])
                if samples[pick]["split"] != "test":
                    st.caption("This video was used for training or validation; held-out test videos are listed first.")
        run = st.button("Analyze video", type="primary", disabled=video_path is None)
    with info_col:
        if video_path is not None:
            vi = video_info(str(video_path))
            if vi["thumb"] is not None:
                st.image(vi["thumb"], width="stretch")
            dur = vi["frames"] / vi["fps"] if vi["fps"] else 0
            st.caption(f"{video_path.name}  |  {vi['w']}x{vi['h']}  |  {vi['fps']:.1f} fps  |  {dur:.1f} s")

    if run and video_path is not None:
        bar = st.progress(0.0, text="Starting")
        try:
            res = analyzer.analyze(video_path, detector, classifier, enable_gradcam, enable_ela, make_video,
                                   progress=lambda f, m: bar.progress(min(max(f, 0.0), 1.0), text=m))
            st.session_state["result"] = res
            st.session_state["frame"] = 0
        except Exception as exc:  # shown to the user instead of a stack trace
            st.session_state.pop("result", None)
            st.error(f"Analysis failed: {exc}")
        finally:
            bar.empty()

    res: AnalysisResult | None = st.session_state.get("result")
    if res is not None:
        st.divider()
        if Path(res.video_path) != video_path or (res.detector, res.classifier) != (detector, classifier):
            st.caption(f"Showing the last analysis: {Path(res.video_path).name} with {MODEL_LABELS[res.classifier]} "
                       f"and {DETECTORS[res.detector]}. Press Analyze to update.")
        c1, c2, c3 = st.columns([1.25, 1, 1], gap="large", vertical_alignment="center")
        c1.html(verdict_card(res))
        c2.html(gauge_svg(res.prob_fake, res.threshold, res.verdict, res.confidence))
        srcs = ", ".join(f"{n} {BOX_SOURCE_LABELS.get(k, k)}" for k, n in res.face_sources.items())
        c3.html(fact("Frames analysed", f"{res.num_frames} of {res.total_frames} ({res.duration_s:.1f} s at {res.fps:.0f} fps)")
                + fact("Face boxes", srcs)
                + fact("Processing time", f"{sum(res.timings_s.values()):.1f} s on {analyzer.device}"))
        for note in res.notes:
            if not note.startswith("Smoke-test"):
                st.caption(note)

        df = res.timeline()
        st.subheader("Frame timeline")
        metrics = [m for m in TIMELINE_METRICS if m in df and df[m].notna().any()]
        metric = st.segmented_control("Score", metrics, default=metrics[0], required=True,
                                      format_func=lambda m: TIMELINE_METRICS[m][0], label_visibility="collapsed")
        sel = st.session_state.get("frame", 0)
        st.altair_chart(timeline_chart(df, metric, sel, res.threshold), width="stretch", theme=None)
        sel = st.select_slider("Inspect frame", options=list(range(res.num_frames)), key="frame",
                               format_func=lambda k: f"{k}  (t = {df.loc[k, 'time_s']:.2f} s)")

        row = df.loc[sel]
        views = [("Face crop", rgb(res.crops[sel]))]
        if res.gradcam is not None:
            views.append(("Grad-CAM", rgb(res.gradcam[sel])))
        if res.ela is not None:
            views.append(("Error level analysis", rgb(res.ela[sel])))
        cols = st.columns([1] * len(views) + [1.2], gap="medium")
        for col, (title, img) in zip(cols, views):
            col.image(img, caption=title, width="stretch")
        details = fact("Video frame", f"{int(row['frame_index'])}  (t = {row['time_s']:.2f} s)")
        details += fact("Face box", BOX_SOURCE_LABELS.get(row["box_source"], row["box_source"]))
        details += fact("Influence on verdict", f"{row['influence']:+.4f} ({'towards FAKE' if row['influence'] >= 0 else 'towards REAL'})")
        if pd.notna(row.get("attention")):
            details += fact("Temporal attention", f"{row['attention']:.3f}")
        if pd.notna(row.get("frame_fake_prob")):
            details += fact("Frame P(fake)", f"{row['frame_fake_prob']:.3f}")
        if pd.notna(row.get("top_region")):
            details += fact("Grad-CAM focus", str(row["top_region"]))
        cols[-1].html(details)

        if res.gradcam is not None or res.ela is not None:
            st.subheader("Visual forensics gallery")
            order_by = st.segmented_control("Order", ["Time", "Influence on verdict"], default="Time", required=True,
                                            label_visibility="collapsed")
            idx = list(range(res.num_frames))
            if order_by != "Time":
                idx = sorted(idx, key=lambda k: -abs(df.loc[k, "influence"]))
            per_row = 8
            for start in range(0, len(idx), per_row):
                chunk = idx[start:start + per_row]
                rows = [("Face", res.crops)] + ([("Grad-CAM", res.gradcam)] if res.gradcam is not None else []) \
                    + ([("ELA", res.ela)] if res.ela is not None else [])
                for name, imgs in rows:
                    gcols = st.columns(per_row, gap="small")
                    for gc, k in zip(gcols, chunk):
                        gc.image(rgb(imgs[k]), caption=f"{name} {k}" if name == "Face" else None, width="stretch")

        if res.regions:
            r1, r2 = st.columns([3, 2], gap="large")
            with r1:
                st.subheader("Where the model looked")
                st.altair_chart(region_chart(res.regions), width="stretch", theme=None)
            with r2:
                st.markdown("&nbsp;")
                st.caption("Grad-CAM activation summed over all sampled frames and split by facial region. "
                           "Regions come from a fixed template of the aligned face crop (eyes, nose, mouth, "
                           "jawline, the face boundary where blending seams sit, and the background); they are "
                           "approximate and do not use facial landmarks.")

        st.subheader("Annotated video")
        v1, v2 = st.columns([3, 1], gap="large")
        if res.annotated_video and Path(res.annotated_video).is_file():
            vid = Path(res.annotated_video)
            mime = "video/webm" if vid.suffix == ".webm" else "video/mp4"
            v1.video(vid.read_bytes(), format=mime)
            v2.download_button("Download annotated video", vid.read_bytes(), file_name=f"{Path(res.video_path).stem}_annotated{vid.suffix}",
                               mime=mime, width="stretch")
        else:
            v1.caption("Annotated video was not rendered (enable it in the sidebar).")
        out = Path(res.output_dir)
        v2.download_button("Download frame scores (CSV)", (out / "frames.csv").read_bytes(), file_name="frames.csv",
                           mime="text/csv", width="stretch")
        v2.download_button("Download full result (JSON)", (out / "result.json").read_bytes(), file_name="result.json",
                           mime="application/json", width="stretch")
        v2.caption(f"Saved to {out.relative_to(analyzer.paths.root).as_posix() if out.is_relative_to(analyzer.paths.root) else out}")

# ---------------------------------------------------------------------------
# Tab 2 - benchmarks
# ---------------------------------------------------------------------------
with tab_bench:
    paths = get_paths(load_config())
    sets = {"Trained models": (paths.metrics, paths.figures, ""), "Smoke-test models": (paths.metrics / "smoke", paths.figures / "smoke", " --smoke-test")}
    present = [k for k, (m, _f, _s) in sets.items() if any(m.glob("*.csv"))]
    if not present:
        st.info("No benchmark reports yet. Run `python -m src.detection.compare_detectors` and "
                "`python -m src.training.evaluate_ablation` to generate them.")
    else:
        which = st.segmented_control("Results", present, default=present[0], required=True, label_visibility="collapsed")
        mdir, fdir, flag = sets[which]
        if which == "Smoke-test models":
            st.caption("Smoke-test results: 1-2 epochs on 12 synthetic videos. They show that every stage runs; "
                       "the numbers do not reflect model quality.")

        def show_image(name: str, caption: str | None = None, cmd: str | None = None, col=None) -> None:
            target = col or st
            p = fdir / name
            if p.is_file():
                target.image(str(p), caption=caption, width="stretch")
            elif cmd:
                target.caption(f"{name} not found - run `{cmd}{flag}`.")

        st.subheader("Face detection: YOLOv8 vs Faster R-CNN")
        det_csv = mdir / "detector_comparison.csv"
        if det_csv.is_file():
            st.dataframe(pd.read_csv(det_csv), hide_index=True, width="stretch")
        else:
            st.caption(f"detector_comparison.csv not found - run `python -m src.detection.compare_detectors{flag}`.")
        show_image("yolo_vs_faster_rcnn.png", cmd="python -m src.detection.compare_detectors")
        if (fdir / "detector_samples.png").is_file():
            with st.expander("Sample test predictions"):
                show_image("detector_samples.png")

        st.subheader("Temporal ablation: CNN vs CNN + Bi-LSTM vs CNN + Bi-GRU")
        abl_csv = mdir / "ablation_summary.csv"
        if abl_csv.is_file():
            st.dataframe(pd.read_csv(abl_csv), hide_index=True, width="stretch")
        else:
            st.caption(f"ablation_summary.csv not found - run `python -m src.training.evaluate_ablation{flag}`.")
        show_image("training_curves.png", "Training and validation curves", "python -m src.training.evaluate_ablation")
        a, b = st.columns(2, gap="large")
        show_image("roc_curves.png", "ROC curves on the test set", col=a)
        show_image("confusion_matrices.png", "Confusion matrices on the test set", col=b)

        extra = sorted(fdir.glob("gradcam_*.png"))
        if extra or (fdir / "forensics_ela_srm.png").is_file():
            st.subheader("Explainability and forensics")
            for p in extra:
                name = p.stem.replace("gradcam_", "")
                st.image(str(p), caption=f"Grad-CAM on test videos - {MODEL_LABELS.get(name, name)}", width="stretch")
            show_image("forensics_ela_srm.png", "Error level analysis and SRM residuals")
