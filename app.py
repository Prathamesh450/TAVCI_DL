"""Streamlit demo: Enhancement-Aware Image Captioning.

Run with:  streamlit run app.py
Set EAIC_BACKEND=stub to start in demo mode without downloading any model.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from config import (CANDIDATE_LABELS, CANDIDATE_ORDER, IMAGES_DIR, AppConfig, EnhancementParams,
                    SelectorConfig)
from src.caption_generator import ModelLoadError, detect_device, get_captioner
from src.image_enhancement import ImageLoadError, array_to_pil, load_image
from src.pipeline import CaptioningPipeline, PipelineResult
from src.reliability_analyzer import ClipScorer, ClipTextEmbedder, LexicalEmbedder

st.set_page_config(page_title="Enhancement-Aware Image Captioning", page_icon="🖼️", layout="wide")

REAL, STUB = "BLIP + CLIP (pretrained models)", "Demo mode (stub, no models)"
SUPPORTED_UPLOAD_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
DEFAULT_BACKEND = STUB if os.environ.get("EAIC_BACKEND", "").lower() == "stub" else REAL
DEFAULTS = AppConfig()


# --------------------------------------------------------------------------- #
# Cached resources
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def load_components(backend: str, device: str, use_secondary: bool):
    """Create (and, for real models, load) captioner / CLIP / embedder once per session."""
    if backend == STUB:
        from src.stubs import StubCaptioner, StubImageTextScorer
        return StubCaptioner(), StubImageTextScorer(), LexicalEmbedder(), None
    captioner = get_captioner("blip", device=device)
    captioner.load()
    clip = ClipScorer(device=device)
    clip.load()
    secondary = None
    if use_secondary:
        try:
            secondary = get_captioner("vit-gpt2", device=device)
            secondary.load()
        except ModelLoadError:
            secondary = None  # optional: the app continues without it
    return captioner, clip, ClipTextEmbedder(clip), secondary


def sample_image_bytes() -> bytes:
    """A Flickr8k image if the dataset is present, otherwise a synthetic noisy scene."""
    found = sorted(IMAGES_DIR.glob("*.jpg"))
    if found:
        return found[0].read_bytes()
    import cv2
    rng = np.random.default_rng(0)
    img = np.full((360, 480, 3), (50, 60, 80), np.uint8)
    cv2.rectangle(img, (60, 80), (260, 280), (190, 90, 60), -1)
    cv2.circle(img, (360, 180), 70, (60, 170, 210), -1)
    img = np.clip(img + rng.normal(0, 14, img.shape), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# Sidebar controls
# --------------------------------------------------------------------------- #
def sidebar() -> tuple[str, EnhancementParams, SelectorConfig, bool]:
    st.sidebar.title("Settings")
    backend = st.sidebar.radio("Backend", [REAL, STUB], index=[REAL, STUB].index(DEFAULT_BACKEND),
                               help="Demo mode uses deterministic test doubles so the interface can be "
                                    "explored offline. Its captions are NOT produced by a trained model.")
    st.sidebar.caption(f"Compute device: **{detect_device()}**")
    d = DEFAULTS.enhancement
    with st.sidebar.expander("Enhancement parameters", expanded=False):
        st.markdown("**Denoising**")
        dn = st.selectbox("Method", ["nlm", "gaussian"], index=0, key="dn")
        if dn == "nlm":
            nlm_h = st.slider("NLM strength h", 1.0, 20.0, d.nlm_h, 0.5)
            g_k, g_s = d.gaussian_ksize, d.gaussian_sigma
        else:
            g_k = st.slider("Gaussian kernel", 3, 15, d.gaussian_ksize, 2)
            g_s = st.slider("Gaussian sigma", 0.3, 4.0, d.gaussian_sigma, 0.1)
            nlm_h = d.nlm_h
        st.markdown("**Sharpening**")
        sh = st.selectbox("Method ", ["unsharp", "laplacian"], index=0, key="sh")
        u_amt = st.slider("Unsharp amount", 0.1, 3.0, d.unsharp_amount, 0.1)
        u_sig = st.slider("Unsharp sigma", 0.5, 4.0, d.unsharp_sigma, 0.1)
        lap = st.slider("Laplacian strength", 0.05, 1.5, d.laplacian_strength, 0.05)
        st.markdown("**Brightness / contrast**")
        alpha = st.slider("alpha (contrast)", 0.5, 2.0, d.alpha, 0.05)
        beta = st.slider("beta (brightness)", -60.0, 60.0, d.beta, 1.0)
        st.markdown("**Gamma**")
        gamma = st.slider("gamma (<1 brightens)", 0.3, 2.5, d.gamma, 0.05)
    params = EnhancementParams(denoise_method=dn, gaussian_ksize=g_k, gaussian_sigma=g_s,
                               nlm_h=nlm_h, nlm_h_color=nlm_h, sharpen_method=sh,
                               unsharp_sigma=u_sig, unsharp_amount=u_amt, laplacian_strength=lap,
                               alpha=alpha, beta=beta, gamma=gamma)

    s = DEFAULTS.selector
    with st.sidebar.expander("Selection weights & thresholds", expanded=False):
        st.caption("Weights are re-normalised. Changing these re-scores instantly (no model re-run).")
        w_clip = st.slider("w: CLIP alignment", 0.0, 1.0, s.w_clip, 0.05)
        w_agr = st.slider("w: caption agreement", 0.0, 1.0, s.w_agreement, 0.05)
        w_stab = st.slider("w: stability", 0.0, 1.0, s.w_stability, 0.05)
        w_q = st.slider("w: image-quality change", 0.0, 1.0, s.w_quality, 0.05)
        margin = st.slider("Switch margin", 0.0, 0.3, s.switch_margin, 0.005)
        hs = st.slider("Harm: sensitivity above", 0.05, 1.0, s.harm_sensitivity, 0.05)
        hd = st.slider("Harm: alignment drop above", 0.0, 0.2, s.harm_clip_drop, 0.005)
        min_a = st.slider("Uncertain below alignment", 0.0, 1.0, s.min_alignment, 0.05)
        min_g = st.slider("Uncertain below agreement", 0.0, 1.0, s.min_agreement, 0.05)
    use_secondary = st.sidebar.checkbox("Use secondary model (ViT-GPT2) on uncertain cases", value=False,
                                        help="Optional; downloads a second ~1 GB model.")
    if sum([w_clip, w_agr, w_stab, w_q]) <= 0:
        st.sidebar.error("At least one weight must be positive.")
        w_clip = s.w_clip
    sel = replace(s, w_clip=w_clip, w_agreement=w_agr, w_stability=w_stab, w_quality=w_q,
                  switch_margin=margin, harm_sensitivity=hs, harm_clip_drop=hd,
                  min_alignment=min_a, min_agreement=min_g, use_secondary_on_uncertain=use_secondary)
    return backend, params, sel, use_secondary


# --------------------------------------------------------------------------- #
# Display helpers
# --------------------------------------------------------------------------- #
def diff_markdown(sig) -> str:
    if sig.key == "original":
        return "reference"
    parts = [f":green[+{w}]" for w in sig.added_words] + [f":red[-{w}]" for w in sig.removed_words]
    return " ".join(parts) if parts else "no content-word change"


def reliability_table(res: PipelineResult) -> pd.DataFrame:
    rows = []
    for k, sg in res.signals.items():
        sb = res.selection.scores[k]
        q = sg.quality
        rows.append({
            "Candidate": CANDIDATE_LABELS.get(k, k),
            "CLIP cosine (orig. image)": None if sg.clip_cosine is None else round(sg.clip_cosine, 4),
            "Alignment A": None if sb.alignment is None else round(sb.alignment, 3),
            "Agreement": round(sg.agreement, 3),
            "Sensitivity": round(sg.sensitivity, 3),
            "Severity": round(sg.severity, 3),
            "Est. reliability R": round(sb.total, 3),
            "Potentially harmful": "yes" if k in res.selection.harmful else ("-" if k == "original" else "no"),
        })
    return pd.DataFrame(rows)


def quality_table(res: PipelineResult) -> pd.DataFrame:
    rows = []
    for k, q in res.candidates.quality.items():
        rows.append({"Candidate": CANDIDATE_LABELS.get(k, k), "Mean brightness": round(q.mean_brightness, 1),
                     "Contrast (std)": round(q.contrast, 1), "Sharpness (Laplacian var.)": round(q.sharpness, 1),
                     "Noise sigma (est.)": round(q.noise_sigma, 2),
                     "Clipped pixels %": round(100 * q.clipped_fraction, 2)})
    return pd.DataFrame(rows)


def pairwise_heatmap(res: PipelineResult, pipe: CaptioningPipeline):
    keys = list(res.signals.keys())
    texts = [res.signals[k].caption for k in keys]
    sim = pipe.analyzer.pairwise_similarity(texts)
    labels = [CANDIDATE_LABELS.get(k, k) for k in keys]
    fig = px.imshow(sim, x=labels, y=labels, zmin=0, zmax=1, text_auto=".2f",
                    color_continuous_scale="Blues", aspect="auto")
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10), title="Caption similarity matrix")
    return fig


# --------------------------------------------------------------------------- #
# Main page
# --------------------------------------------------------------------------- #
def main() -> None:
    st.title("Enhancement-Aware Image Captioning")
    st.caption("Does image enhancement always help captioning? Compare captions of the original and "
               "enhanced images, estimate caption reliability, and adaptively select a caption.")
    backend, params, sel_cfg, use_secondary = sidebar()
    if backend == STUB:
        st.warning("**Demo mode:** captions come from a deterministic pixel-statistics stub, not from BLIP. "
                   "Use it to explore the interface only; it says nothing about caption quality.")

    # ---- 1. Upload ---------------------------------------------------------- #
    st.header("1. Image upload")
    up = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "bmp", "webp"],
                          max_upload_size=50,
                          help="Images are processed locally. Maximum encoded file size: 50 MiB; maximum decoded size: 40 megapixels.")
    if st.button("Use a sample image"):
        st.session_state.pop("result", None)
        st.session_state.pop("pipe", None)
        st.session_state.pop("run_key", None)
        st.session_state["image_bytes"] = sample_image_bytes()
        st.session_state["image_name"] = "sample"
        st.session_state["image_source"] = "sample"
    if up is not None:
        suffix = Path(up.name).suffix.lower()
        if suffix not in SUPPORTED_UPLOAD_SUFFIXES:
            st.session_state.pop("result", None)
            st.session_state.pop("pipe", None)
            st.session_state.pop("run_key", None)
            st.session_state.pop("image_bytes", None)
            st.session_state.pop("image_name", None)
            st.error(f"Unsupported image format '{suffix or '(no extension)'}'. Supported: JPG, JPEG, PNG, BMP, WEBP.")
            return
        uploaded_bytes = up.getvalue()
        upload_signature = hashlib.sha1(uploaded_bytes).hexdigest() + ":" + up.name
        is_new_upload = upload_signature != st.session_state.get("image_upload_signature")
        if is_new_upload:
            st.session_state["image_upload_signature"] = upload_signature
            st.session_state["image_source"] = "upload"
        if is_new_upload and uploaded_bytes != st.session_state.get("image_bytes"):
            st.session_state.pop("result", None)
            st.session_state.pop("pipe", None)
            st.session_state.pop("run_key", None)
            st.session_state["image_bytes"] = uploaded_bytes
        if st.session_state.get("image_source") == "upload":
            st.session_state["image_name"] = up.name
    data = st.session_state.get("image_bytes")
    if not data:
        st.info("Upload an image or click *Use a sample image* to begin.")
        return
    try:
        original = load_image(data)
    except ImageLoadError as exc:
        st.error(f"Could not read this image: {exc}")
        return
    c1, c2 = st.columns([1, 1])
    c1.image(original, caption="Original (unchanged)", width="stretch")
    c2.markdown(f"**File:** {st.session_state.get('image_name', '-')}  \n"
                f"**Size:** {original.width} x {original.height} px  \n"
                f"**Size on disk:** {len(data) / 1024:.1f} KB  \n"
                f"**Max side used for analysis:** {DEFAULTS.caption.max_image_side}px (working copy only)")

    # ---- run ------------------------------------------------------------------ #
    device = detect_device()
    run_key = hashlib.sha1(data + json.dumps(asdict(params), sort_keys=True).encode()
                           + f"{backend}{use_secondary}".encode()).hexdigest()
    if st.button("Run analysis", type="primary") or st.session_state.get("run_key") == run_key:
        if st.session_state.get("run_key") != run_key:
            try:
                with st.spinner("Loading models (first run downloads weights) ..."):
                    cap, scorer, emb, secondary = load_components(backend, device, use_secondary)
                pipe = CaptioningPipeline(cap, scorer, emb, secondary, AppConfig(selector=sel_cfg, enhancement=params))
                with st.spinner("Enhancing, captioning and analysing ..."):
                    st.session_state["result"] = pipe.run(data, params, sel_cfg)
                st.session_state["pipe"] = pipe
                st.session_state["run_key"] = run_key
            except ModelLoadError as exc:
                st.error("Model loading failed.")
                st.code(str(exc))
                st.info("Switch the backend to *Demo mode* in the sidebar to explore the interface offline.")
                return
            except Exception as exc:  # keep the UI alive on unexpected errors
                st.error(f"Processing failed: {type(exc).__name__}: {exc}")
                return
    elif "result" not in st.session_state or st.session_state.get("run_key") != run_key:
        st.info("Press **Run analysis** to process the image with the current settings.")
        return

    res: PipelineResult = st.session_state["result"]
    pipe: CaptioningPipeline = st.session_state["pipe"]
    # Re-score instantly when only selection weights/thresholds change.
    res.selection = pipe.reselect(res.signals, sel_cfg)
    sel = res.selection

    # ---- 2. Enhancement -------------------------------------------------------- #
    st.header("2. Image enhancement")
    cols = st.columns(len(CANDIDATE_ORDER))
    for col, k in zip(cols, CANDIDATE_ORDER):
        enh = res.candidates.enhancement.get(k)
        label = CANDIDATE_LABELS[k] + (f" ({enh.method})" if enh else "")
        col.image(array_to_pil(res.candidates.images[k]), caption=label, width="stretch")
    st.caption("Enhancements are applied to a working copy; the original is never modified. "
               "Adjust parameters in the sidebar and press *Run analysis* again.")

    # ---- 3. Captions ------------------------------------------------------------ #
    st.header("3. Caption generation")
    for k in CANDIDATE_ORDER + (["secondary"] if "secondary" in res.signals else []):
        sg = res.signals[k]
        a, b = st.columns([1, 2])
        a.markdown(f"**{CANDIDATE_LABELS[k]}**")
        b.markdown(f"“{sg.caption}”  \n<small>{diff_markdown(sg)}</small>", unsafe_allow_html=True)
    if res.secondary_error:
        st.warning(f"Secondary model unavailable: {res.secondary_error[:200]}")

    # ---- 4. Reliability ------------------------------------------------------------- #
    st.header("4. Reliability analysis")
    st.caption("Estimated reliability is a heuristic combination of evidence — it is **not** a probability "
               "that the caption is correct. CLIP similarity is always measured against the *original* image.")
    st.dataframe(reliability_table(res), hide_index=True, width="stretch")
    with st.expander("Image-quality indicators (supporting evidence only)"):
        st.dataframe(quality_table(res), hide_index=True, width="stretch")
    weak = {k: s.added_word_support for k, s in res.signals.items() if s.added_word_support}
    if weak:
        with st.expander("Words added by enhancements and their CLIP support (heuristic)"):
            for k, d in weak.items():
                ref = res.signals[k].reference_support_mean
                st.markdown(f"**{CANDIDATE_LABELS[k]}** — reference mean {ref:.3f}: " +
                            ", ".join(f"`{w}` {v:.3f}" for w, v in d.items()) if ref is not None else
                            f"**{CANDIDATE_LABELS[k]}** — no CLIP evidence available")

    # ---- 5. Selection ---------------------------------------------------------------- #
    st.header("5. Adaptive caption selection")
    st.success(f"**{sel.selected_caption}**")
    st.markdown(f"Source: **{CANDIDATE_LABELS.get(sel.selected_key, sel.selected_key)}** · "
                f"Decision: `{sel.status}` · Estimated reliability "
                f"**{sel.scores[sel.selected_key].total:.3f}**")
    if sel.harmful:
        for k, reasons in sel.harmful.items():
            st.warning(f"**Potentially harmful enhancement — {CANDIDATE_LABELS.get(k, k)}:** " + "; ".join(reasons))
    if sel.uncertain:
        st.warning("**Uncertain case:** " + "; ".join(sel.uncertainty_reasons))
    with st.expander("Why was this caption selected / the others rejected?", expanded=True):
        for line in sel.explanation:
            st.markdown(f"- {line}")

    # ---- 6. Dashboard ----------------------------------------------------------------- #
    st.header("6. Comparison dashboard")
    keys = list(res.signals.keys())
    labels = [CANDIDATE_LABELS.get(k, k) for k in keys]
    d1, d2 = st.columns(2)
    parts = pd.DataFrame({
        "Candidate": labels * 4,
        "Component": sum([[n] * len(keys) for n in ("alignment", "agreement", "stability", "quality")], []),
        "Contribution": [sel.scores[k].parts[n] for n in ("alignment", "agreement", "stability", "quality")
                         for k in keys]})
    fig1 = px.bar(parts, x="Candidate", y="Contribution", color="Component",
                  title="Estimated reliability score (stacked contributions)")
    fig1.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10))
    d1.plotly_chart(fig1, width="stretch")
    clip_vals = [res.signals[k].clip_cosine for k in keys]
    if all(v is not None for v in clip_vals):
        fig2 = px.bar(x=labels, y=clip_vals, labels={"x": "Candidate", "y": "CLIP cosine"},
                      title="CLIP image-text similarity (original image as reference)")
        fig2.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10))
        d2.plotly_chart(fig2, width="stretch")
    d3, d4 = st.columns(2)
    enh_ms = [res.signals[k].enhancement_time_ms for k in keys]
    cap_ms = [res.signals[k].caption_time_ms for k in keys]
    fig3 = go.Figure([go.Bar(name="Enhancement", x=labels, y=enh_ms), go.Bar(name="Captioning", x=labels, y=cap_ms)])
    fig3.update_layout(barmode="stack", title="Processing time per candidate (ms)", height=380,
                       margin=dict(l=10, r=10, t=40, b=10))
    d3.plotly_chart(fig3, width="stretch")
    d4.plotly_chart(pairwise_heatmap(res, pipe), width="stretch")
    sens = [res.signals[k].sensitivity for k in keys if k != "original"]
    fig5 = px.bar(x=[CANDIDATE_LABELS.get(k, k) for k in keys if k != "original"], y=sens,
                  labels={"x": "Enhancement", "y": "Sensitivity (0 = same caption)"},
                  title="Enhancement sensitivity: how much each enhancement changed the caption")
    fig5.update_yaxes(range=[0, 1])
    fig5.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig5, width="stretch")
    st.caption(f"Total pipeline time: {res.timings_ms['total_ms'] / 1000:.2f} s "
               f"(reliability analysis {res.timings_ms['reliability_analysis_ms']:.0f} ms)")
    st.download_button("Download full analysis (JSON)", json.dumps(res.to_dict(), indent=2, default=str),
                       file_name="caption_analysis.json", mime="application/json")


main()
