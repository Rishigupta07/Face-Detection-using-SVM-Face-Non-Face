import streamlit as st
from PIL import Image, UnidentifiedImageError
from src.predict import center_crop_square, predict_image

st.set_page_config(
    page_title="Face Detection using SVM",
    page_icon="◈",
    layout="wide",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 4.2rem; padding-bottom: 2.5rem; max-width: 1120px; }
        .hero-title {
            font-size: clamp(2.1rem, 4vw, 3.25rem);
            font-weight: 800;
            line-height: 1.12;
            letter-spacing: -0.03em;
            margin: 0.6rem 0 0.65rem 0;
        }
        .hero-sub {
            font-size: 1rem;
            color: #cbd5e1;
            max-width: 64ch;
            margin: 0;
        }
        .info-card {
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            background: rgba(15, 23, 42, 0.45);
            margin-bottom: 0.85rem;
        }
        .card-label {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: #94a3b8;
            margin-bottom: 0.35rem;
        }
        .card-value {
            font-size: 1.45rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .pill-face {
            display: inline-block;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
            background: rgba(34, 197, 94, 0.16);
            color: #4ade80;
            border: 1px solid rgba(74, 222, 128, 0.35);
        }
        .pill-nonface {
            display: inline-block;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
            background: rgba(248, 113, 113, 0.14);
            color: #fca5a5;
            border: 1px solid rgba(248, 113, 113, 0.35);
        }
        .meta-line {
            font-size: 0.86rem;
            color: #94a3b8;
            margin-top: 0.35rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <h1 class="hero-title">
        Face Detection using SVM
        <span style="font-size:0.44em;font-weight:500;color:#94a3b8;">(Face vs. Non-Face)</span>
    </h1>
    <p class="hero-sub">
        Binary image classifier using CLIP embeddings and an RBF SVM to separate face and non-face frames.
    </p>
    """,
    unsafe_allow_html=True,
)

st.divider()

with st.sidebar:
    st.markdown("### Controls")
    threshold = st.slider(
        "Decision threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Minimum face probability required for a FACE label.",
    )
    crop_camera = st.checkbox(
        "Crop camera center",
        value=True,
        help="Center-crops webcam frames to reduce background noise.",
    )
    crop_ratio = st.slider(
        "Camera crop ratio",
        min_value=0.45,
        max_value=0.95,
        value=0.70,
        step=0.05,
        disabled=not crop_camera,
    )

    st.markdown("### Model Card")
    st.markdown(
        """
        <div class="info-card">
            <div class="card-label">Artifact</div>
            <div class="card-value" style="font-size:1rem;">artifacts/svm_model.joblib</div>
            <div class="meta-line">Validation: 99.8% (n = 600)</div>
        </div>
        <div class="info-card">
            <div class="card-label">Inference Chain</div>
            <div class="meta-line" style="margin-top:0;">
1. Grayscale -> Resize -> RGB<br>
2. CLIP Embedding<br>
3. RBF SVM Probability
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

left, right = st.columns([1.15, 0.85], gap="large")

with left:
    tab_upload, tab_camera = st.tabs(["Upload File", "Live Camera"])
    source = None
    is_camera = False

    with tab_upload:
        uploaded = st.file_uploader(
            "Drop an image here",
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
        )
        if uploaded is not None:
            source = uploaded

    with tab_camera:
        cam = st.camera_input("Capture frame", label_visibility="collapsed")
        if cam is not None:
            source = cam
            is_camera = True

    image = None
    if source is not None:
        try:
            image = Image.open(source)
        except UnidentifiedImageError:
            st.error("Unsupported or corrupted image file.")
            st.stop()

        display_image = (
            center_crop_square(image, ratio=crop_ratio)
            if (is_camera and crop_camera)
            else image
        )
        st.image(display_image, use_container_width=True)
        w, h = display_image.size
        mode_tag = "Center-cropped camera frame" if (is_camera and crop_camera) else "Original frame"
        st.markdown(
            f'<div class="meta-line">{mode_tag} · Format: {image.format or "RAW"} · Mode: {display_image.mode} · Resolution: {w} x {h} px</div>',
            unsafe_allow_html=True,
        )

with right:
    st.markdown("### Diagnostics")

    if image is None:
        st.markdown(
            """
            <div class="info-card">
                <div class="card-label">Status</div>
                <div class="card-value" style="font-size:1.1rem;">Waiting for input</div>
                <div class="meta-line">Upload an image or capture a frame on the left.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        run_clicked = st.button("Classify Image", type="primary", use_container_width=True)
        if run_clicked:
            try:
                active_crop_ratio = crop_ratio if (is_camera and crop_camera) else None
                with st.spinner("Running prediction..."):
                    label, prob = predict_image(
                        image,
                        threshold=threshold,
                        center_crop_ratio=active_crop_ratio,
                    )
            except FileNotFoundError:
                st.error("Missing artifacts/svm_model.joblib.")
                st.stop()
            except Exception as exc:
                st.error(f"Prediction error: {exc}")
                st.stop()

            st.session_state["last_result"] = (label, float(prob), float(threshold))

        result = st.session_state.get("last_result")
        if result is not None:
            label, prob, used_thresh = result
            pill_cls = "pill-face" if label == "FACE" else "pill-nonface"
            margin = prob - used_thresh

            st.markdown(
                f"""
                <div class="info-card">
                    <div class="card-label">Verdict</div>
                    <span class="{pill_cls}">{label}</span>
                    <div class="meta-line">Threshold: {used_thresh:.0%} · Margin: {margin:+.1%}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2 = st.columns(2)
            with m1:
                st.markdown(
                    f"""
                    <div class="info-card">
                        <div class="card-label">Face Prob</div>
                        <div class="card-value">{prob:.1%}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with m2:
                st.markdown(
                    f"""
                    <div class="info-card">
                        <div class="card-label">Non-Face Prob</div>
                        <div class="card-value">{1.0 - prob:.1%}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.progress(min(max(prob, 0.0), 1.0), text="Face probability")