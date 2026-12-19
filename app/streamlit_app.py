"""Streamlit dashboard for the deepfake video detector.

Run from the project root::

    streamlit run app/streamlit_app.py

Tab "Video analysis": upload a video or pick a sample, choose the face detector
and temporal model in the sidebar, and get the verdict, a confidence gauge, a
per-frame timeline, Grad-CAM and ELA views and the annotated video.
Tab "Model Benchmarks": detector comparison and ablation results from reports/.

Presentation (palettes, CSS, chart styling, HTML blocks) lives in ``ui_theme.py``.
"""

from __future__ import annotations

import hashlib
import json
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

from app import ui_theme as ui  # noqa: E402
from src.models.architectures import MODEL_LABELS, MODEL_NAMES  # noqa: E402
from src.pipeline.inference import (  # noqa: E402
    BOX_SOURCE_LABELS,
    DETECTORS,
    AnalysisResult,
    DeepfakeAnalyzer,
    list_sample_videos,
)
from src.utils.config import get_paths, load_config  # noqa: E402

VIDEO_TYPES = ["mp4", "avi", "mov", "mkv", "webm"]
PREFERRED_CLASSIFIER = "cnn_bigru"  # best accuracy / F1 on the Celeb-DF v2 test split
SHORT_BOX_SOURCE = {"detector": "detector", "interpolated": "interpolated", "face_detector": "classical",
                    "center_prior": "centre prior"}

st.set_page_config(page_title="Deepfake Video Analysis", layout="wide", initial_sidebar_state="expanded")
dark = st.session_state.get("dark_mode", True)
P = ui.palette(dark)
st.html(ui.page_css(P))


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
    info["thumb"] = ui.img_uri(frame, width=min(frame.shape[1], 720), quality=82) if ok else ""
    return info


def save_upload(upload) -> Path:
    data = upload.getvalue()
    digest = hashlib.sha1(data).hexdigest()[:12]
    safe = re.sub(r"[^A-Za-z0-9_.\-]+", "_", Path(upload.name).name)
    out = get_paths(load_config()).root / "runs" / "inference" / "uploads" / f"{digest}_{safe}"
    if not out.is_file():
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    return out


def device_label(device: str) -> str:
    return "CUDA" if str(device).startswith("cuda") else str(device).upper()


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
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
    outline = alt.condition(alt.datum.selected, alt.value(P["text"]), alt.value("transparent"))
    # colour only where it means FAKE / REAL; other scores stay neutral
    if metric == "influence":
        d["direction"] = np.where(d["influence"] >= 0, "towards FAKE", "towards REAL")
        color = alt.Color("direction:N", title=None,
                          scale=alt.Scale(domain=["towards FAKE", "towards REAL"], range=[ui.FAKE, ui.REAL]))
    elif metric == "frame_fake_prob":
        d["side"] = np.where(d["frame_fake_prob"] >= threshold, "above threshold", "below threshold")
        color = alt.Color("side:N", title=None,
                          scale=alt.Scale(domain=["above threshold", "below threshold"], range=[ui.FAKE, ui.REAL]))
    else:
        color = alt.value(P["muted"])
    bars = alt.Chart(d).mark_bar(size=22, strokeWidth=1.5).encode(x=x, y=alt.Y(f"{metric}:Q", title=title), color=color,
                                                                stroke=outline, tooltip=tooltip)
    layers = [bars]
    rule_y = 0.0 if metric == "influence" else (threshold if metric == "frame_fake_prob" else None)
    if rule_y is not None:
        layers.append(alt.Chart(pd.DataFrame({"y": [rule_y]})).mark_rule(color=P["muted"], strokeDash=[3, 3])
                      .encode(y="y:Q"))
    return ui.style_chart(alt.layer(*layers).properties(height=230), P)


def region_chart(regions: dict, color: str) -> alt.Chart:
    d = pd.DataFrame([{"region": k, **v} for k, v in regions.items()])
    d["share_pct"] = 100 * d["share"]
    d["area_pct"] = 100 * d["area"]
    return ui.style_chart(alt.Chart(d).mark_bar(color=color, size=14).encode(
        y=alt.Y("region:N", sort="-x", title=None),
        x=alt.X("share_pct:Q", title="Share of Grad-CAM activation (%)"),
        tooltip=[alt.Tooltip("region:N", title="Region"), alt.Tooltip("share_pct:Q", title="Share (%)", format=".1f"),
                 alt.Tooltip("area_pct:Q", title="Area of crop (%)", format=".1f"),
                 alt.Tooltip("relative_intensity:Q", title="Relative intensity", format=".2f")],
    ).properties(height=230), P)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
full = get_analyzer(False).available()
smoke = get_analyzer(True).available()
has_full = any(full["detectors"].values()) and any(full["classifiers"].values())
has_smoke = any(smoke["detectors"].values()) and any(smoke["classifiers"].values())

with st.sidebar:
    st.html(ui.sidebar_label("01", "Model pipeline"))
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
    preferred = PREFERRED_CLASSIFIER if PREFERRED_CLASSIFIER in cls_opts else inf.get("default_classifier")
    cls_default = cls_opts.index(preferred) if preferred in cls_opts else 0
    detector = st.selectbox("Face detector", det_opts, index=det_default, format_func=DETECTORS.get)
    classifier = st.selectbox("Temporal model", cls_opts, index=cls_default, format_func=MODEL_LABELS.get)

    st.html(ui.sidebar_label("02", "Forensic overlays"))
    enable_gradcam = st.toggle("Grad-CAM", value=True, help="Where the CNN looked when making the decision.")
    enable_ela = st.toggle("Error level analysis", value=True, help="JPEG re-compression differences per crop.")
    make_video = st.toggle("Annotated video", value=True)

    st.html(ui.sidebar_label("03", "Appearance"))
    st.toggle("Dark mode", value=True, key="dark_mode", help="Forensic Darkroom (dark) or Archival Lab Paper (light).")

    missing = [DETECTORS[k] for k in DETECTORS if k not in det_opts] + [MODEL_LABELS[k] for k in MODEL_NAMES if k not in cls_opts]
    if missing:
        st.caption("Not trained yet: " + ", ".join(missing))

st.html(ui.header(
    "Spatiotemporal Deepfake Detection",
    "Face detection, a temporal CNN classifier and Grad-CAM / ELA forensics on sampled video frames.",
    [("Detector", DETECTORS[detector], False), ("Temporal", MODEL_LABELS[classifier], False),
     ("Weights", "Smoke test" if use_smoke else "Trained", use_smoke), ("Device", device_label(analyzer.device), False)],
))
if use_smoke:
    st.warning("Smoke-test models are selected. They were trained for two epochs on synthetic videos, so the "
               "verdicts demonstrate the pipeline but carry no real meaning.")

tab_analysis, tab_bench = st.tabs(["Video analysis", "Model Benchmarks"])

# ---------------------------------------------------------------------------
# Tab 1 - analysis
# ---------------------------------------------------------------------------
with tab_analysis:
    st.html(ui.section("01", "Evidence intake", "upload or held-out sample"))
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
        run = st.button("Analyze video", type="primary", disabled=video_path is None, width="stretch")
    with info_col:
        if video_path is not None:
            vi = video_info(str(video_path))
            dur = vi["frames"] / vi["fps"] if vi["fps"] else 0
            st.html(ui.preview(vi["thumb"], video_path.name, [
                ("Resolution", f"{vi['w']}x{vi['h']}"), ("FPS", f"{vi['fps']:.1f}"),
                ("Duration", ui.timestamp(dur)), ("Frames", f"{vi['frames']}")]))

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
        accent = ui.verdict_color(res.verdict)
        st.html(ui.section("02", "Verdict", Path(res.video_path).name))
        if Path(res.video_path) != video_path or (res.detector, res.classifier) != (detector, classifier):
            st.caption(f"Showing the last analysis: {Path(res.video_path).name} with {MODEL_LABELS[res.classifier]} "
                       f"and {DETECTORS[res.detector]}. Press Analyze to update.")
        chips = (["Low confidence"] if res.low_confidence else []) + (["Smoke-test models"] if res.smoke_checkpoints else [])
        n_det = res.face_sources.get("detector", 0)
        others = " · ".join(f"{n} {SHORT_BOX_SOURCE.get(k, k)}" for k, n in res.face_sources.items() if k != "detector")
        st.html(ui.dossier(
            res.verdict, (MODEL_LABELS[res.classifier], DETECTORS[res.detector]), chips,
            ui.gauge_svg(res.prob_fake, res.threshold, res.verdict, res.confidence, P),
            [("P(fake)", f"{res.prob_fake:.4f}", ""), ("Decision threshold", f"{res.threshold:.2f}", ""),
             ("Frames analysed", f"{res.num_frames}", f"of {res.total_frames}"),
             ("Detected boxes", f"{n_det}/{res.num_frames}", others),
             ("Elapsed", f"{sum(res.timings_s.values()):.1f} s", device_label(analyzer.device)),
             ("Clip", ui.timestamp(res.duration_s), f"{res.fps:.0f} fps")],
            [n for n in res.notes if not n.startswith("Smoke-test")],
        ))

        df = res.timeline()
        st.html(ui.section("03", "Frame timeline", f"{res.num_frames} sampled frames"))
        with st.container(key="panel_timeline"):
            metrics = [m for m in TIMELINE_METRICS if m in df and df[m].notna().any()]
            metric = st.segmented_control("Score", metrics, default=metrics[0], required=True,
                                          format_func=lambda m: TIMELINE_METRICS[m][0], label_visibility="collapsed")
            sel = st.session_state.get("frame", 0)
            st.altair_chart(timeline_chart(df, metric, sel, res.threshold), width="stretch", theme=None)
            sel = st.select_slider("Inspect frame", options=list(range(res.num_frames)), key="frame",
                                   format_func=lambda k: f"{k:02d}  ·  {ui.timestamp(df.loc[k, 'time_s'])}")

        row = df.loc[sel]
        st.html(ui.section("04", "Frame inspector", f"frame {sel:02d} · {ui.timestamp(row['time_s'])}"))
        views = [("Face crop", ui.img_uri(res.crops[sel]))]
        if res.gradcam is not None:
            views.append(("Grad-CAM", ui.img_uri(res.gradcam[sel])))
        if res.ela is not None:
            views.append(("Error level", ui.img_uri(res.ela[sel])))
        influence = float(row["influence"])
        readouts = [("Frame #", f"{sel:02d} / {res.num_frames:02d}", None),
                    ("Video frame", f"{int(row['frame_index'])}", None),
                    ("Timestamp", ui.timestamp(row["time_s"]), None),
                    ("Logit Δ", f"{influence:+.4f} {'FAKE' if influence >= 0 else 'REAL'}", ui.FAKE if influence >= 0 else ui.REAL)]
        if pd.notna(row.get("attention")):
            readouts.append(("Attention", f"{row['attention']:.4f}", None))
        if pd.notna(row.get("frame_fake_prob")):
            fp = float(row["frame_fake_prob"])
            readouts.append(("Frame P(fake)", f"{fp:.4f}", ui.FAKE if fp >= res.threshold else ui.REAL))
        if pd.notna(row.get("top_region")):
            readouts.append(("Focus region", str(row["top_region"]), None))
        readouts.append(("Face box", BOX_SOURCE_LABELS.get(row["box_source"], row["box_source"]), None))
        st.html(ui.inspector(views, f"#{sel:02d}", readouts))

        st.html(ui.section("05", "Contact sheet", "bar above each frame: influence on the verdict"))
        order_by = st.segmented_control("Order", ["Time", "Influence on verdict"], default="Time", required=True,
                                        label_visibility="collapsed")
        idx = list(range(res.num_frames))
        if order_by != "Time":
            idx = sorted(idx, key=lambda k: -abs(df.loc[k, "influence"]))
        peak = max(float(df["influence"].abs().max()), 1e-9)
        ticks = {k: (ui.FAKE if df.loc[k, "influence"] >= 0 else ui.REAL, abs(float(df.loc[k, "influence"])) / peak)
                 for k in idx}
        strips = [("Face", [ui.img_uri(c, width=128, quality=80) for c in res.crops])]
        if res.gradcam is not None:
            strips.append(("Grad-CAM", [ui.img_uri(c, width=128, quality=80) for c in res.gradcam]))
        if res.ela is not None:
            strips.append(("ELA", [ui.img_uri(c, width=128, quality=80) for c in res.ela]))
        st.html(ui.filmstrip(strips, idx, ticks, sel))

        if res.regions:
            st.html(ui.section("06", "Where the model looked", f"Grad-CAM explaining {res.verdict}"))
            with st.container(key="panel_regions"):
                r1, r2 = st.columns([3, 2], gap="large")
                r1.altair_chart(region_chart(res.regions, accent), width="stretch", theme=None)
                r2.html('<p class="fss-note">Grad-CAM activation summed over all sampled frames and split by facial '
                        'region. Regions come from a fixed template of the aligned face crop (eyes, nose, mouth, '
                        'jawline, the face boundary where blending seams sit, and the background); they are '
                        'approximate and do not use facial landmarks.</p>')

        st.html(ui.section("07", "Annotated video and exports"))
        with st.container(key="panel_video"):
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
DETECTOR_BETTER = {"mAP@0.5": "max", "mAP@0.5:0.95": "max", "Precision": "max", "Recall": "max", "F1": "max",
                   "Mean IoU": "max", "FPS": "max", "Latency (ms)": "min", "Params (M)": "min",
                   "Size (MB, fp32)": "min", "Checkpoint (MB)": "min"}
ABLATION_BETTER = {"Accuracy": "max", "Precision": "max", "Recall": "max", "F1": "max", "ROC-AUC": "max",
                   "PR-AUC": "max", "Balanced acc.": "max", "Best val (val_auc)": "max", "Params (M)": "min",
                   "Inference (ms/video)": "min"}


def benchmark_kpis(det: pd.DataFrame | None, abl: pd.DataFrame | None, forensics: dict | None) -> list[dict]:
    """Headline numbers for the KPI cards, read from the report files."""
    cards = []
    if det is not None and len(det) >= 2:
        for col, label in (("mAP@0.5", "Detection · mAP@0.5"), ("Mean IoU", "Localisation · mean IoU")):
            ranked = det.sort_values(col, ascending=False)
            top, other = ranked.iloc[0], ranked.iloc[1]
            cards.append({"label": label, "value": f"{top[col]:.3f}", "who": top["Model"],
                          "vs": f"vs {other[col]:.3f} {other['Model']} · Δ {top[col] - other[col]:+.3f}"})
    if abl is not None and len(abl):
        top = abl.sort_values("Accuracy", ascending=False).iloc[0]
        best_auc = abl.sort_values("ROC-AUC", ascending=False).iloc[0]
        vs = f"ROC-AUC {top['ROC-AUC']:.3f}"
        if best_auc["Model"] != top["Model"]:
            vs += f" · top AUC {best_auc['ROC-AUC']:.3f} {best_auc['Model']}"
        cards.append({"label": "Temporal · best accuracy", "value": f"{top['Accuracy']:.3f}", "who": top["Model"], "vs": vs})
    if forensics and {"real", "fake"} <= set(forensics.get("per_class_mean", {})):
        m = forensics["per_class_mean"]
        srm = m["fake"]["srm_rms"] / m["real"]["srm_rms"] - 1
        ela = m["fake"]["ela_mean"] / m["real"]["ela_mean"] - 1
        cards.append({"label": "Forensics · fake vs real", "value": f"{100 * srm:+.0f}%", "unit": "SRM",
                      "who": "Noise residual separation", "vs": f"vs ELA {100 * ela:+.0f}% · mean over test crops"})
    return cards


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
        det_csv, abl_csv, for_json = mdir / "detector_comparison.csv", mdir / "ablation_summary.csv", mdir / "forensics_summary.json"
        det_df = pd.read_csv(det_csv) if det_csv.is_file() else None
        abl_df = pd.read_csv(abl_csv) if abl_csv.is_file() else None
        forensics = json.loads(for_json.read_text(encoding="utf-8")) if for_json.is_file() else None
        cards = benchmark_kpis(det_df, abl_df, forensics)
        if cards:
            st.html(ui.kpi_cards(cards))

        fig_no = iter(range(1, 100))

        def show_figure(name: str, title: str, cmd: str | None = None, col=None) -> None:
            target = col or st
            p = fdir / name
            if p.is_file():
                with target.container(key=f"fig_{Path(name).stem}"):
                    st.html(ui.figure_caption(f"{next(fig_no):02d}", title))
                    st.image(str(p), width="stretch")
            elif cmd:
                target.caption(f"{name} not found - run `{cmd}{flag}`.")

        st.html(ui.section("A", "Face detection", "YOLOv8n vs Faster R-CNN · test split"))
        if det_df is not None:
            st.html(ui.table(pd.read_csv(det_csv, dtype=str, keep_default_na=False), DETECTOR_BETTER, text_cols=("Model", "Architecture", "Device")))
        else:
            st.caption(f"detector_comparison.csv not found - run `python -m src.detection.compare_detectors{flag}`.")
        show_figure("yolo_vs_faster_rcnn.png", "Quality, speed and size", cmd="python -m src.detection.compare_detectors")
        if (fdir / "detector_samples.png").is_file():
            with st.expander("Sample test predictions"):
                show_figure("detector_samples.png", "Ground truth (dashed) and predictions on test frames")

        st.html(ui.section("B", "Temporal ablation", "CNN vs CNN + Bi-LSTM vs CNN + Bi-GRU"))
        if abl_df is not None:
            st.html(ui.table(pd.read_csv(abl_csv, dtype=str, keep_default_na=False), ABLATION_BETTER, text_cols=("Model", "Backbone")))
        else:
            st.caption(f"ablation_summary.csv not found - run `python -m src.training.evaluate_ablation{flag}`.")
        show_figure("training_curves.png", "Training and validation curves", "python -m src.training.evaluate_ablation")
        a, b = st.columns(2, gap="medium")
        show_figure("roc_curves.png", "ROC curves on the test set", col=a)
        show_figure("confusion_matrices.png", "Confusion matrices on the test set", col=b)

        extra = sorted(fdir.glob("gradcam_*.png"))
        if extra or (fdir / "forensics_ela_srm.png").is_file():
            st.html(ui.section("C", "Explainability and forensics", "held-out test videos"))
            for p in extra:
                name = p.stem.replace("gradcam_", "")
                show_figure(p.name, f"Grad-CAM on test videos · {MODEL_LABELS.get(name, name)}")
            show_figure("forensics_ela_srm.png", "Error level analysis and SRM residuals")
