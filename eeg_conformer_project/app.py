import streamlit as st
import streamlit.components.v1 as components
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.signal import butter, sosfiltfilt


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="NeuroVision",
    page_icon="🧠",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "results" / "full_4_40Hz.pt"

CLASS_NAMES = [
    "Left hand",
    "Right hand",
    "Feet",
    "Tongue"
]


# ============================================================
# EEG CONFORMER MODEL
# ============================================================

class EEGConformerLite(nn.Module):

    def __init__(
        self,
        n_channels,
        n_classes=4,
        d_model=64,
        heads=4,
        layers=2,
        dropout=0.35
    ):
        super().__init__()

        self.frontend = nn.Sequential(

            nn.Conv2d(
                1,
                16,
                kernel_size=(1, 25),
                padding=(0, 12),
                bias=False
            ),

            nn.BatchNorm2d(16),
            nn.ELU(),

            nn.Conv2d(
                16,
                32,
                kernel_size=(n_channels, 1),
                bias=False
            ),

            nn.BatchNorm2d(32),
            nn.ELU(),

            nn.AvgPool2d(
                kernel_size=(1, 4)
            ),

            nn.Dropout(dropout),

            nn.Conv2d(
                32,
                d_model,
                kernel_size=(1, 15),
                padding=(0, 7),
                bias=False
            ),

            nn.BatchNorm2d(d_model),
            nn.ELU(),

            nn.AvgPool2d(
                kernel_size=(1, 4)
            )
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=layers
        )

        self.norm = nn.LayerNorm(d_model)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes)
        )

    def forward(self, x):

        x = x.unsqueeze(1)

        x = self.frontend(x)

        x = x.squeeze(2).transpose(1, 2)

        x = self.transformer(x)

        x = self.norm(
            x.mean(dim=1)
        )

        return self.classifier(x)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        return None, None

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False
    )

    n_channels = checkpoint.get(
        "n_channels",
        22
    )

    model = EEGConformerLite(
        n_channels=n_channels,
        n_classes=4
    )

    model.load_state_dict(
        checkpoint["state_dict"]
    )

    model.eval()

    information = {

        "n_channels": n_channels,

        "sampling_rate":
            checkpoint.get(
                "sampling_rate",
                128
            ),

        "best_epoch":
            checkpoint.get(
                "best_epoch",
                "-"
            ),

        "config":
            checkpoint.get(
                "config",
                "full_4_40Hz"
            ),

        "scaler_mean":
            checkpoint.get(
                "scaler_mean"
            ),

        "scaler_scale":
            checkpoint.get(
                "scaler_scale"
            )
    }

    if information["scaler_mean"] is not None:
        information["scaler_mean"] = np.asarray(
            information["scaler_mean"],
            dtype=np.float32
        )

    if information["scaler_scale"] is not None:
        information["scaler_scale"] = np.asarray(
            information["scaler_scale"],
            dtype=np.float32
        )

    return model, information


model, model_info = load_model()


# ============================================================
# PREPROCESS EEG
# ============================================================

def preprocess_eeg(eeg):

    eeg = np.asarray(
        eeg,
        dtype=np.float32
    )

    if eeg.ndim != 2:
        raise ValueError(
            "EEG must have shape (channels, time)."
        )

    if eeg.shape[0] != model_info["n_channels"]:
        raise ValueError(
            f"Expected {model_info['n_channels']} channels, "
            f"but received {eeg.shape[0]}."
        )

    if eeg.shape[1] != 512:
        raise ValueError(
            f"Expected 512 samples, "
            f"but received {eeg.shape[1]}."
        )

    # 4–40 Hz
    sos = butter(
        4,
        [4, 40],
        btype="bandpass",
        fs=128,
        output="sos"
    )

    eeg = sosfiltfilt(
        sos,
        eeg,
        axis=-1
    ).astype(np.float32)

    # Same scaler used during training
    mean = model_info["scaler_mean"]
    scale = model_info["scaler_scale"]

    if mean is not None and scale is not None:

        eeg = (
            eeg.T - mean
        ) / scale

        eeg = eeg.T

    return eeg.astype(np.float32)


# ============================================================
# PREDICTION
# ============================================================

def predict_eeg(eeg):

    processed = preprocess_eeg(eeg)

    tensor = torch.tensor(
        processed,
        dtype=torch.float32
    ).unsqueeze(0)

    with torch.no_grad():

        logits = model(tensor)

        probabilities = torch.softmax(
            logits,
            dim=1
        )[0].numpy()

    index = int(
        np.argmax(probabilities)
    )

    prediction = CLASS_NAMES[index]

    confidence = float(
        probabilities[index]
    )

    return (
        prediction,
        probabilities,
        confidence
    )


# ============================================================
# CSS
# ============================================================

st.markdown(
    """
    <style>

    .title {
        font-size: 42px;
        font-weight: 800;
        margin-bottom: 0;
    }

    .subtitle {
        color: #94a3b8;
        font-size: 17px;
        margin-bottom: 25px;
    }

    .prediction-box {
        padding: 25px;
        border-radius: 18px;
        text-align: center;
        background: linear-gradient(
            135deg,
            #172554,
            #1e3a8a
        );
        color: white;
        margin: 10px 0 20px 0;
    }

    .prediction-title {
        font-size: 16px;
        color: #bfdbfe;
    }

    .prediction-value {
        font-size: 35px;
        font-weight: 800;
    }

    .confidence {
        font-size: 23px;
        font-weight: 700;
        text-align: center;
        padding: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HEADER
# ============================================================

st.markdown(
    '<div class="title">🧠 NeuroVision</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'EEG Motor Imagery → EEG Conformer → '
    'Confidence → Movement Feedback'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# MODEL CHECK
# ============================================================

if model is None:

    st.error(
        "❌ Model not found."
    )

    st.write(
        "Expected:"
    )

    st.code(
        str(MODEL_PATH)
    )

    st.stop()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("🧠 Model")

    st.success(
        "EEG Conformer loaded"
    )

    st.write(
        "**Dataset:** BCI Competition IV-2a"
    )

    st.write(
        "**Classes:** 4"
    )

    st.write(
        "**Channels:** "
        f"{model_info['n_channels']}"
    )

    st.write(
        "**Sampling:** "
        f"{model_info['sampling_rate']} Hz"
    )

    st.write(
        "**Band:** 4–40 Hz"
    )

    st.write(
        "**Best epoch:** "
        f"{model_info['best_epoch']}"
    )

    st.divider()

    st.metric(
        "Verified Test Accuracy",
        "53.60%"
    )

    st.metric(
        "Macro-F1",
        "53.05%"
    )

    st.caption(
        "Trial-wise stratified evaluation."
    )


# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3 = st.tabs(
    [
        "🧠 Real Model",
        "🧍 Movement Feedback",
        "📊 Results"
    ]
)


# ============================================================
# TAB 1 — REAL MODEL
# ============================================================

with tab1:

    st.header(
        "🧠 EEG Motor Imagery Prediction"
    )

    st.info(
        "Upload one BCI IV-2a EEG trial as "
        "a NumPy .npy file with shape "
        "(22, 512)."
    )

    uploaded = st.file_uploader(
        "Upload EEG trial",
        type=["npy"]
    )

    if uploaded is not None:

        try:

            eeg = np.load(
                uploaded
            )

            st.write(
                "**Uploaded EEG shape:**",
                eeg.shape
            )

            expected_shape = (
                model_info["n_channels"],
                512
            )

            if tuple(eeg.shape) != expected_shape:

                st.error(
                    f"Expected shape "
                    f"{expected_shape}, "
                    f"received {eeg.shape}."
                )

            else:

                if st.button(
                    "🔮 Predict Motor Imagery",
                    type="primary",
                    use_container_width=True
                ):

                    with st.spinner(
                        "Running EEG Conformer..."
                    ):

                        prediction, probabilities, confidence = (
                            predict_eeg(eeg)
                        )

                    st.session_state[
                        "prediction"
                    ] = prediction

                    st.session_state[
                        "probabilities"
                    ] = probabilities

                    st.session_state[
                        "confidence"
                    ] = confidence

                    st.session_state[
                        "prediction_ready"
                    ] = True

        except Exception as error:

            st.error(
                f"Error processing EEG: {error}"
            )


    # --------------------------------------------------------
    # RESULT
    # --------------------------------------------------------

    if st.session_state.get(
        "prediction_ready",
        False
    ):

        prediction = st.session_state[
            "prediction"
        ]

        probabilities = st.session_state[
            "probabilities"
        ]

        confidence = st.session_state[
            "confidence"
        ]

        st.divider()

        st.markdown(
            f"""
            <div class="prediction-box">

                <div class="prediction-title">
                    PREDICTED MOTOR-IMAGERY CLASS
                </div>

                <div class="prediction-value">
                    {prediction}
                </div>

            </div>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
            <div class="confidence">
                Model confidence:
                {confidence * 100:.2f}%
            </div>
            """,
            unsafe_allow_html=True
        )

        # Confidence decision
        if confidence >= 0.60:

            st.success(
                "🟢 High-confidence prediction"
            )

        elif confidence >= 0.40:

            st.warning(
                "🟡 Moderate-confidence prediction"
            )

        else:

            st.error(
                "🔴 Low-confidence / uncertain prediction"
            )

        # ----------------------------------------------------
        # PROBABILITIES
        # ----------------------------------------------------

        st.subheader(
            "📊 Class Probability Distribution"
        )

        for name, probability in zip(
            CLASS_NAMES,
            probabilities
        ):

            col_a, col_b = st.columns(
                [3, 1]
            )

            with col_a:

                st.progress(
                    float(probability)
                )

            with col_b:

                st.write(
                    f"{probability * 100:.1f}%"
                )

            st.write(
                f"**{name}**"
            )

        # ----------------------------------------------------
        # FEEDBACK
        # ----------------------------------------------------

        st.divider()

        st.subheader(
            "🎯 Decision"
        )

        if confidence < 0.40:

            st.warning(
                "Prediction is uncertain. "
                "Movement feedback should not be triggered."
            )

        else:

            st.success(
                f"Prediction accepted: "
                f"{prediction}"
            )

            st.info(
                "Open the **Movement Feedback** "
                "tab to visualize the predicted class."
            )


# ============================================================
# MOVEMENT FEEDBACK
# ============================================================

with tab2:

    st.header("🧍 3D Motor Imagery Movement")

    # IMPORTANT: use the SAME session-state keys created by TAB 1.
    predicted_class = st.session_state.get("prediction", None)
    predicted_confidence = float(
        st.session_state.get("confidence", 0.0)
    )

    if predicted_class is None:
        st.info(
            "⬆️ Upload an EEG sample in the **Real Model** tab, "
            "click **Predict Motor Imagery**, then open this tab."
        )
    else:

        movement = predicted_class.lower()

        # Movement is driven automatically by the uploaded EEG prediction.
        if "left" in movement:
            action = "LEFT HAND"
            action_text = "Left arm is moving"
            active = "left"
        elif "right" in movement:
            action = "RIGHT HAND"
            action_text = "Right arm is moving"
            active = "right"
        elif "feet" in movement:
            action = "FEET"
            action_text = "Both legs are moving"
            active = "feet"
        elif "tongue" in movement:
            action = "TONGUE"
            action_text = "Tongue is moving"
            active = "tongue"
        else:
            action = predicted_class.upper()
            action_text = "Movement feedback"
            active = "none"

        st.success(
            f"🧠 Predicted: **{predicted_class}**  •  "
            f"Model probability: **{predicted_confidence:.2%}**"
        )

        # A real 3D-style CSS human. The prediction adds an active class,
        # and the corresponding body part is animated.
        avatar_html = f"""
        <style>
        * {{
            box-sizing: border-box;
        }}

        body {{
            margin: 0;
            background: #0b1020;
            color: white;
            font-family: Arial, sans-serif;
            overflow: hidden;
        }}

        .scene {{
            width: 100%;
            height: 590px;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            background:
                radial-gradient(circle at 50% 35%, #263b70 0%, #111a33 42%, #080c17 100%);
            border-radius: 24px;
        }}

        .title {{
            font-size: 25px;
            font-weight: 800;
            margin-bottom: 18px;
            letter-spacing: 1px;
        }}

        .stage {{
            position: relative;
            width: 360px;
            height: 440px;
            perspective: 900px;
        }}

        .ground {{
            position: absolute;
            width: 270px;
            height: 55px;
            left: 45px;
            bottom: 15px;
            border-radius: 50%;
            background: rgba(0,0,0,.45);
            transform: rotateX(70deg);
            box-shadow: 0 0 35px rgba(0,0,0,.5);
        }}

        .person {{
            position: absolute;
            width: 180px;
            height: 390px;
            left: 90px;
            top: 5px;
            transform-style: preserve-3d;
            transform: rotateY(-8deg);
        }}

        /* ---------------- HEAD ---------------- */

        .head {{
            position: absolute;
            width: 108px;
            height: 108px;
            left: 36px;
            top: 0;
            border-radius: 50%;
            background: linear-gradient(135deg,#ffe1c2,#e8aa7c);
            border: 4px solid #151515;
            box-shadow:
                inset -12px -10px 0 rgba(150,80,45,.15),
                8px 12px 0 rgba(0,0,0,.18);
            transform: translateZ(28px);
            z-index: 8;
        }}

        .hair {{
            position: absolute;
            width: 96px;
            height: 42px;
            left: 2px;
            top: -3px;
            border-radius: 50px 50px 20px 20px;
            background: #252525;
        }}

        .eye {{
            position: absolute;
            width: 10px;
            height: 13px;
            top: 46px;
            border-radius: 50%;
            background: #111;
        }}

        .eye.left {{ left: 27px; }}
        .eye.right {{ right: 27px; }}

        .mouth {{
            position: absolute;
            width: 32px;
            height: 18px;
            left: 34px;
            top: 68px;
            border-bottom: 4px solid #52251f;
            border-radius: 0 0 50% 50%;
        }}

        .tongue {{
            position: absolute;
            width: 24px;
            height: 30px;
            left: 38px;
            top: 82px;
            border-radius: 0 0 14px 14px;
            background: linear-gradient(90deg,#ff6688,#ff9ab0);
            border: 2px solid #9d3653;
            opacity: 0;
            transform-origin: top center;
            z-index: 10;
        }}

        .tongue.active {{
            opacity: 1;
            animation: tongueMove .55s infinite alternate ease-in-out;
        }}

        @keyframes tongueMove {{
            from {{ transform: translateY(0) scaleY(.55); }}
            to   {{ transform: translateY(24px) scaleY(1.15); }}
        }}

        /* ---------------- BODY ---------------- */

        .torso {{
            position: absolute;
            width: 105px;
            height: 150px;
            left: 38px;
            top: 100px;
            border-radius: 35px 35px 22px 22px;
            background: linear-gradient(90deg,#2948a8,#587df5,#243d92);
            border: 4px solid #121212;
            box-shadow: 10px 12px 0 rgba(0,0,0,.2);
            transform: translateZ(8px);
            z-index: 5;
        }}

        .chest {{
            position: absolute;
            width: 55px;
            height: 75px;
            left: 21px;
            top: 25px;
            border-radius: 50%;
            border: 2px solid rgba(255,255,255,.16);
        }}

        /* ---------------- ARMS ---------------- */

        .arm {{
            position: absolute;
            width: 27px;
            height: 128px;
            top: 112px;
            border-radius: 18px;
            background: linear-gradient(90deg,#c9825c,#ffe0c0,#c9825c);
            border: 4px solid #171717;
            transform-origin: 50% 10px;
            z-index: 4;
            box-shadow: 7px 9px 0 rgba(0,0,0,.16);
        }}

        .arm.left {{
            left: 10px;
            transform: rotate(13deg);
        }}

        .arm.right {{
            right: 10px;
            transform: rotate(-13deg);
        }}

        .hand {{
            position: absolute;
            width: 35px;
            height: 35px;
            top: 218px;
            border-radius: 50%;
            background: linear-gradient(135deg,#ffe0c0,#c9825c);
            border: 4px solid #171717;
            z-index: 3;
        }}

        .hand.left {{ left: 0; }}
        .hand.right {{ right: 0; }}

        /* ---------------- LEGS ---------------- */

        .leg {{
            position: absolute;
            width: 34px;
            height: 142px;
            top: 242px;
            border-radius: 18px;
            background: linear-gradient(90deg,#26356d,#5c72bb,#202d5e);
            border: 4px solid #121212;
            transform-origin: 50% 8px;
            z-index: 2;
        }}

        .leg.left {{ left: 53px; }}
        .leg.right {{ right: 53px; }}

        .shoe {{
            position: absolute;
            width: 58px;
            height: 27px;
            top: 370px;
            border-radius: 18px 25px 12px 12px;
            background: linear-gradient(#252525,#080808);
            border: 3px solid #111;
            z-index: 1;
        }}

        .shoe.left {{ left: 34px; }}
        .shoe.right {{ right: 34px; }}

        /* ---------------- ACTIVE MOVEMENTS ---------------- */

        .person.left-active .arm.left {{
            animation: leftArm .65s infinite alternate ease-in-out;
        }}

        .person.right-active .arm.right {{
            animation: rightArm .65s infinite alternate ease-in-out;
        }}

        .person.feet-active .leg.left {{
            animation: leftLeg .65s infinite alternate ease-in-out;
        }}

        .person.feet-active .leg.right {{
            animation: rightLeg .65s infinite alternate ease-in-out;
        }}

        @keyframes leftArm {{
            from {{ transform: rotate(13deg) translateZ(0); }}
            to   {{ transform: rotate(-62deg) translateZ(12px); }}
        }}

        @keyframes rightArm {{
            from {{ transform: rotate(-13deg) translateZ(0); }}
            to   {{ transform: rotate(62deg) translateZ(12px); }}
        }}

        @keyframes leftLeg {{
            from {{ transform: rotate(0deg); }}
            to   {{ transform: rotate(-28deg) translateZ(8px); }}
        }}

        @keyframes rightLeg {{
            from {{ transform: rotate(0deg); }}
            to   {{ transform: rotate(28deg) translateZ(8px); }}
        }}

        .status {{
            position: absolute;
            left: 50%;
            bottom: 20px;
            transform: translateX(-50%);
            padding: 10px 22px;
            border-radius: 999px;
            background: rgba(255,255,255,.10);
            border: 1px solid rgba(255,255,255,.18);
            font-size: 15px;
            white-space: nowrap;
        }}
        </style>

        <div class="scene">
            <div class="title">🧠 {action}</div>

            <div class="stage">
                <div class="ground"></div>

                <div class="person {active}-active">

                    <div class="head">
                        <div class="hair"></div>
                        <div class="eye left"></div>
                        <div class="eye right"></div>
                        <div class="mouth"></div>
                        <div class="tongue {'active' if active == 'tongue' else ''}"></div>
                    </div>

                    <div class="torso">
                        <div class="chest"></div>
                    </div>

                    <div class="arm left"></div>
                    <div class="arm right"></div>

                    <div class="hand left"></div>
                    <div class="hand right"></div>

                    <div class="leg left"></div>
                    <div class="leg right"></div>

                    <div class="shoe left"></div>
                    <div class="shoe right"></div>

                </div>

                <div class="status">● {action_text}</div>
            </div>
        </div>
        """

        components.html(
            avatar_html,
            height=610,
            scrolling=False
        )

        st.caption(
            "Movement is selected automatically from the EEG Conformer prediction. "
            "The avatar is a class-conditioned visual feedback layer."
        )


# ============================================================
# TAB 3 — RESULTS
# ============================================================

with tab3:

    st.header(
        "📊 Model Results"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Test Accuracy",
            "53.60%"
        )

    with col2:

        st.metric(
            "Macro-F1",
            "53.05%"
        )

    with col3:

        st.metric(
            "Classes",
            "4"
        )

    st.caption(
        "BCI Competition IV-2a • "
        "9 subjects • "
        "Trial-wise stratified evaluation"
    )

    result_file = (
        ROOT /
        "results" /
        "comparison_results.csv"
    )

    if result_file.exists():

        df = pd.read_csv(
            result_file
        )

        columns = [
            "configuration",
            "best_validation_accuracy",
            "test_accuracy",
            "test_macro_f1"
        ]

        columns = [
            c for c in columns
            if c in df.columns
        ]

        st.dataframe(
            df[columns],
            use_container_width=True
        )

    else:

        st.info(
            "comparison_results.csv "
            "not found."
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "NeuroVision | BCI IV-2a | "
    "EEG Conformer | "
    "Class-conditioned visual feedback"
)
