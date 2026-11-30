import streamlit as st
import streamlit.components.v1 as components

from pathlib import Path

import numpy as np
import pandas as pd

import torch
from torch import nn

from scipy.signal import butter, sosfiltfilt


# ============================================================
# PAGE
# ============================================================

st.set_page_config(

    page_title="NeuroVision",

    page_icon="🧠",

    layout="wide"
)


# ============================================================
# MODEL
# ============================================================

ROOT = Path(
    __file__
).resolve().parent

MODEL_PATH = (
    ROOT /
    "results" /
    "full_4_40Hz.pt"
)


CLASS_NAMES = [

    "Left hand",

    "Right hand",

    "Feet",

    "Tongue"

]


# ============================================================
# EEG CONFORMER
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

        enc_layer = nn.TransformerEncoderLayer(

            d_model=d_model,

            nhead=heads,

            dim_feedforward=d_model * 2,

            dropout=dropout,

            activation="gelu",

            batch_first=True,

            norm_first=True

        )

        self.transformer = nn.TransformerEncoder(

            enc_layer,

            num_layers=layers

        )

        self.norm = nn.LayerNorm(

            d_model

        )

        self.classifier = nn.Sequential(

            nn.Dropout(dropout),

            nn.Linear(

                d_model,

                n_classes

            )

        )

    def forward(self, x):

        x = x.unsqueeze(1)

        x = self.frontend(x)

        x = x.squeeze(2).transpose(

            1,

            2

        )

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

    scaler_mean = checkpoint.get(

        "scaler_mean"

    )

    scaler_scale = checkpoint.get(

        "scaler_scale"

    )

    if scaler_mean is not None:

        scaler_mean = np.asarray(

            scaler_mean,

            dtype=np.float32

        )

    if scaler_scale is not None:

        scaler_scale = np.asarray(

            scaler_scale,

            dtype=np.float32

        )

    return (

        model,

        {

            "scaler_mean":
                scaler_mean,

            "scaler_scale":
                scaler_scale,

            "n_channels":
                n_channels,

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
                )

        }

    )


model, model_info = load_model()


# ============================================================
# PREPROCESSING
# ============================================================

def preprocess_eeg(

    X,

    scaler_mean,

    scaler_scale

):

    """

    Expected:

        X = (channels, time)

    For current BCI IV-2a model:

        channels = 22

        time = 512

    """

    X = np.asarray(

        X,

        dtype=np.float32

    )

    if X.ndim != 2:

        raise ValueError(

            "EEG input must have shape "
            "(channels, time)."

        )

    # --------------------------------------------------------
    # 4-40 Hz bandpass
    # --------------------------------------------------------

    sos = butter(

        4,

        [4, 40],

        btype="bandpass",

        fs=128,

        output="sos"

    )

    X = sosfiltfilt(

        sos,

        X,

        axis=-1

    ).astype(

        np.float32

    )

    # --------------------------------------------------------
    # StandardScaler used during training
    # --------------------------------------------------------

    if (

        scaler_mean is not None

        and scaler_scale is not None

    ):

        if len(scaler_mean) != X.shape[0]:

            raise ValueError(

                "Channel count does not match "
                "the trained scaler."

            )

        X = (

            X.T - scaler_mean

        ) / scaler_scale

        X = X.T

    return X.astype(

        np.float32

    )


# ============================================================
# MODEL PREDICTION
# ============================================================

def predict_eeg(

    eeg

):

    processed = preprocess_eeg(

        eeg,

        model_info[
            "scaler_mean"
        ],

        model_info[
            "scaler_scale"
        ]

    )

    tensor = torch.tensor(

        processed,

        dtype=torch.float32

    ).unsqueeze(0)

    with torch.no_grad():

        logits = model(

            tensor

        )

        probabilities = torch.softmax(

            logits,

            dim=1

        )[0].numpy()

    predicted_index = int(

        np.argmax(

            probabilities

        )

    )

    confidence = float(

        probabilities[
            predicted_index
        ]

    )

    return (

        CLASS_NAMES[
            predicted_index
        ],

        probabilities,

        confidence

    )


# ============================================================
# CSS
# ============================================================

st.markdown(

    """
    <style>

    .main-title {

        font-size: 42px;

        font-weight: 800;

        margin-bottom: 5px;

    }

    .subtitle {

        color: #94a3b8;

        font-size: 17px;

        margin-bottom: 25px;

    }

    .prediction {

        font-size: 34px;

        font-weight: 800;

        padding: 20px;

        border-radius: 18px;

        background:
        linear-gradient(
            135deg,
            #172554,
            #1e3a8a
        );

        text-align: center;

    }

    .confidence {

        font-size: 22px;

        font-weight: 700;

        text-align: center;

        padding: 15px;

    }

    </style>
    """,

    unsafe_allow_html=True

)


# ============================================================
# HEADER
# ============================================================

st.markdown(

    '<div class="main-title">🧠 NeuroVision</div>',

    unsafe_allow_html=True

)

st.markdown(

    '<div class="subtitle">'
    'EEG Motor Imagery → AI Prediction → '
    'Confidence → Visual Movement Feedback'
    '</div>',

    unsafe_allow_html=True

)


# ============================================================
# MODEL STATUS
# ============================================================

if model is None:

    st.error(

        "❌ Trained model not found. "
        "Run the training command first."

    )

    st.stop()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header(

    "🧠 Model Information"

)

st.sidebar.success(

    "EEG Conformer loaded"

)

st.sidebar.write(

    "**Dataset:** BCI Competition IV-2a"

)

st.sidebar.write(

    "**Classes:** 4"

)

st.sidebar.write(

    "**Channels:**",

    model_info[
        "n_channels"
    ]

)

st.sidebar.write(

    "**Sampling rate:**",

    f'{model_info["sampling_rate"]} Hz'

)

st.sidebar.write(

    "**Frequency:** 4–40 Hz"

)

st.sidebar.write(

    "**Best epoch:**",

    model_info[
        "best_epoch"
    ]

)

st.sidebar.divider()

st.sidebar.write(

    "**Verified baseline test accuracy:** 53.60%"

)

st.sidebar.caption(

    "Trial-wise stratified evaluation."

)


# ============================================================
# TABS
# ============================================================

tab1, tab2, tab3 = st.tabs(

    [

        "🧠 Model Inference",

        "🎮 Demo / 3D Feedback",

        "📊 Results"

    ]

)


# ============================================================
# TAB 1
# ============================================================

with tab1:

    st.subheader(

        "🧠 EEG Model Inference"

    )

    st.info(

        "The current trained model expects "
        "one EEG trial with 22 channels × 512 samples. "
        "Upload a NumPy .npy file containing "
        "(22, 512) EEG data."

    )

    uploaded = st.file_uploader(

        "Upload EEG trial (.npy)",

        type=["npy"]

    )

    if uploaded is not None:

        try:

            eeg = np.load(

                uploaded

            )

            st.write(

                "Uploaded shape:",

                eeg.shape

            )

            if eeg.shape != (

                model_info[
                    "n_channels"
                ],

                512

            ):

                st.error(

                    f"Expected shape "
                    f"({model_info['n_channels']}, 512), "
                    f"but received {eeg.shape}."

                )

            else:

                if st.button(

                    "🔮 Predict Motor Imagery",

                    type="primary"

                ):

                    prediction, probabilities, confidence = predict_eeg(

                        eeg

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

        except Exception as e:

            st.error(

                f"Could not process EEG file: {e}"

            )


    # --------------------------------------------------------
    # SHOW PREDICTION
    # --------------------------------------------------------

    if "prediction" in st.session_state:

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
            <div class="prediction">

            Prediction: {prediction}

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

        # ----------------------------------------------------
        # CONFIDENCE STATUS
        # ----------------------------------------------------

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
        # PROBABILITY BARS
        # ----------------------------------------------------

        st.subheader(

            "Class probability distribution"

        )

        for name, probability in zip(

            CLASS_NAMES,

            probabilities

        ):

            st.write(

                f"**{name}** — "
                f"{probability * 100:.2f}%"

            )

            st.progress(

                float(probability)

            )

        st.divider()

        st.subheader(

            "Visual feedback"

        )

        st.write(

            f"The predicted class is **{prediction}**."

        )

        if confidence < 0.40:

            st.warning(

                "Confidence is low, so the system "
                "should not trigger a strong movement response."

            )

        else:

            st.success(

                "Prediction accepted for visual feedback."

            )


# ============================================================
# TAB 2 — DEMO
# ============================================================

with tab2:

    st.subheader(

        "🎮 3D / Movement Feedback Demo"

    )

    st.caption(

        "This is a class-conditioned visual "
        "feedback demonstration. The movement "
        "angle is NOT decoded from EEG."

    )

    selected = st.selectbox(

        "Select motor-imagery class",

        CLASS_NAMES

    )

    angle = st.slider(

        "Display movement angle",

        10,

        80,

        35,

        5

    )

    speed = st.select_slider(

        "Animation speed",

        options=[

            "Slow",

            "Normal",

            "Fast"

        ],

        value="Normal"

    )

    duration = {

        "Slow": "1.8s",

        "Normal": "1.0s",

        "Fast": "0.55s"

    }[speed]

    left_arm = (

        f"rotate({-angle}deg)"

        if selected == "Left hand"

        else

        "rotate(0deg)"

    )

    right_arm = (

        f"rotate({angle}deg)"

        if selected == "Right hand"

        else

        "rotate(0deg)"

    )

    left_leg = (

        f"rotate({-angle // 2}deg)"

        if selected == "Feet"

        else

        "rotate(0deg)"

    )

    right_leg = (

        f"rotate({angle // 2}deg)"

        if selected == "Feet"

        else

        "rotate(0deg)"

    )

    tongue_class = (

        selected == "Tongue"

    )

    html = f"""

    <html>

    <head>

    <style>

    body {{

        margin: 0;

        background: #0f172a;

        color: white;

        font-family: Arial;

    }}

    .panel {{

        height: 500px;

        display: flex;

        align-items: center;

        justify-content: center;

        position: relative;

        overflow: hidden;

    }}

    .floor {{

        position: absolute;

        bottom: 40px;

        width: 250px;

        height: 9px;

        border-radius: 50%;

        background: #334155;

    }}

    .avatar {{

        position: relative;

        width: 200px;

        height: 390px;

    }}

    .head {{

        position: absolute;

        left: 80px;

        top: 15px;

        width: 40px;

        height: 40px;

        border-radius: 50%;

        background: #f8c9a0;

        border: 3px solid white;

    }}

    .torso {{

        position: absolute;

        left: 77px;

        top: 58px;

        width: 46px;

        height: 115px;

        border-radius: 18px;

        background: #60a5fa;

        border: 2px solid #dbeafe;

    }}

    .limb {{

        position: absolute;

        width: 16px;

        border-radius: 12px;

        transform-origin: 50% 8px;

        transition:

        transform {duration}

        ease-in-out;

    }}

    .arm {{

        height: 105px;

        top: 67px;

        background: #f8c9a0;

        border: 2px solid white;

    }}

    .la {{

        left: 64px;

        transform: {left_arm};

    }}

    .ra {{

        left: 120px;

        transform: {right_arm};

    }}

    .leg {{

        height: 115px;

        top: 165px;

        background: #94a3b8;

        border: 2px solid #e2e8f0;

    }}

    .ll {{

        left: 84px;

        transform: {left_leg};

    }}

    .rl {{

        left: 108px;

        transform: {right_leg};

    }}

    .pulse {{

        animation:

        pulse {duration}

        infinite alternate;

    }}

    @keyframes pulse {{

        from {{

            box-shadow:

            0 0 0 0

            rgba(245,158,11,0);

        }}

        to {{

            box-shadow:

            0 0 0 14px

            rgba(245,158,11,0.25);

        }}

    }}

    .label {{

        position: absolute;

        top: 18px;

        left: 18px;

        color: #cbd5e1;

        font-size: 15px;

    }}

    .caption {{

        position: absolute;

        bottom: 10px;

        width: 100%;

        text-align: center;

        color: #94a3b8;

        font-size: 13px;

    }}

    </style>

    </head>

    <body>

    <div class="panel">

        <div class="label">

            Motor imagery:
            <b>{selected}</b>

        </div>

        <div class="avatar">

            <div class="head {

                'pulse'

                if tongue_class

                else ''

            }"></div>

            <div class="torso"></div>

            <div class="limb arm la"></div>

            <div class="limb arm ra"></div>

            <div class="limb leg ll"></div>

            <div class="limb leg rl"></div>

        </div>

        <div class="floor"></div>

        <div class="caption">

            Class-conditioned movement feedback.

        </div>

    </div>

    </body>

    </html>

    """

    components.html(

        html,

        height=510,

        scrolling=False

    )


# ============================================================
# TAB 3 — RESULTS
# ============================================================

with tab3:

    st.subheader(

        "📊 Experimental Results"

    )

    st.metric(

        "Best verified test accuracy",

        "53.60%"

    )

    st.metric(

        "Best verified macro-F1",

        "53.05%"

    )

    st.caption(

        "BCI Competition IV-2a, "
        "9 subjects, 4 classes, "
        "trial-wise stratified evaluation."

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

        display_cols = [

            "configuration",

            "best_validation_accuracy",

            "test_accuracy",

            "test_macro_f1"

        ]

        available = [

            c for c in display_cols

            if c in df.columns

        ]

        st.dataframe(

            df[available].style.format(

                {

                    "best_validation_accuracy":
                        "{:.1%}",

                    "test_accuracy":
                        "{:.1%}",

                    "test_macro_f1":
                        "{:.1%}"

                }

            ),

            use_container_width=True

        )

    else:

        st.info(

            "No comparison results found."

        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(

    "NeuroVision • EEG Conformer • "
    "BCI Competition IV-2a • "
    "Class-conditioned visual feedback"

)