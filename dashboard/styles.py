import streamlit as st
import base64

from pathlib import Path


# ==================================================
# 1. ASSET PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[1]

ASSETS_DIR = BASE_DIR / "assets"


# ==================================================
# 2. COLOUR PALETTE
# ==================================================

COLORS = {

    "pink": "#F9E1E7",

    "yellow": "#FFF0A3",

    "blue": "#B9DCEB",

    "sage": "#DCEAC8",

    "lavender": "#E2DCF3",

    "text": "#34465C",

    "muted": "#61758A",

    "white": "#FFFFFF"
}


# ==================================================
# 3. BACKGROUND
# ==================================================

@st.cache_data(show_spinner=False)
def encode_asset(path):

    return base64.b64encode(
        Path(path).read_bytes()
    ).decode("utf-8")


def apply_background():

    video_path = ASSETS_DIR / "clouds.mp4"

    image_path = ASSETS_DIR / "clouds.jpg"

    if video_path.exists():

        video_data = encode_asset(str(video_path))

        st.markdown(

            f"""
            <video
                autoplay
                muted
                loop
                playsinline
                class="weather-background"
                aria-hidden="true"
            >
                <source
                    src="data:video/mp4;base64,{video_data}"
                    type="video/mp4"
                >
            </video>
            """,

            unsafe_allow_html=True
        )

    elif image_path.exists():

        image_data = encode_asset(str(image_path))

        st.markdown(

            f"""
            <style>

            .stApp {{

                background-image:
                    linear-gradient(
                        rgba(255,255,255,0.12),
                        rgba(249,225,231,0.20)
                    ),
                    url("data:image/jpeg;base64,{image_data}");

                background-size: cover;

                background-position: center;

                background-attachment: fixed;
            }}

            </style>
            """,

            unsafe_allow_html=True
        )


# ==================================================
# 4. MAIN DASHBOARD STYLING
# ==================================================

def apply_styles():

    st.markdown(

        """
        <style>

        @import url(
            'https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=Playfair+Display:ital,wght@0,400;0,500;0,600;1,400&family=Space+Grotesk:wght@400;500;600;700&display=swap'
        );


        /* ------------------------------------------
           GLOBAL THEME
        ------------------------------------------ */

        :root {

            --pink: #F9E1E7;

            --yellow: #FFF0A3;

            --blue: #B9DCEB;

            --sage: #DCEAC8;

            --lavender: #E2DCF3;

            --text: #34465C;

            --muted: #61758A;

            --glass: rgba(255,255,255,0.25);

            --glass-border: rgba(255,255,255,0.65);

        }


        .stApp {

            background:

                radial-gradient(
                    ellipse at 15% 15%,
                    #E6F3FA 0%,
                    transparent 45%
                ),

                radial-gradient(
                    ellipse at 90% 80%,
                    #F9E1E7 0%,
                    transparent 50%
                ),

                linear-gradient(
                    135deg,
                    #B9DCEB,
                    #E7EAF5,
                    #F9E1E7
                );

            background-attachment: fixed;

            color: var(--text);

            font-family:
                'Manrope',
                sans-serif;

        }


        /* ------------------------------------------
           VIDEO BACKGROUND
        ------------------------------------------ */

        .weather-background {

            position: fixed;

            top: 0;

            left: 0;

            width: 100vw;

            height: 100vh;

            object-fit: cover;

            pointer-events: none;

            z-index: 0;

        }


        [data-testid="stMain"] {

            position: relative;

            z-index: 1;

            background: transparent;

        }


        [data-testid="stAppViewContainer"] {

            background: transparent;

        }


        /* ------------------------------------------
           MAIN CONTENT
        ------------------------------------------ */

        .block-container {

            max-width: 1550px;

            padding-top: 2.5rem;

            padding-bottom: 3rem;

            padding-left: 3rem;

            padding-right: 3rem;

        }


        /* ------------------------------------------
           TYPOGRAPHY
        ------------------------------------------ */

        h1 {

            font-family:
                'Playfair Display',
                Georgia,
                serif !important;

            font-weight: 500 !important;

            font-size: 3.2rem !important;

            letter-spacing: -1.5px;

            color: var(--text) !important;

        }


        h2, h3 {

            font-family:
                'Playfair Display',
                Georgia,
                serif !important;

            font-weight: 500 !important;

            color: var(--text) !important;

        }


        p, label, li {

            font-family:
                'Manrope',
                sans-serif;

            color: var(--text);

        }


        [data-testid="stCaptionContainer"] p {

            color: var(--muted) !important;

            font-size: 0.82rem;

        }


        /* ------------------------------------------
           SIDEBAR
        ------------------------------------------ */

        [data-testid="stSidebar"] {

            background:
                rgba(247,248,255,0.48);

            backdrop-filter: blur(25px);

            -webkit-backdrop-filter: blur(25px);

            border-right:
                1px solid rgba(255,255,255,0.7);

            box-shadow:
                5px 0 30px rgba(52,70,92,0.06);

        }


        [data-testid="stSidebar"] h1 {

            font-size: 1.7rem !important;

            letter-spacing: -0.6px;

        }


        [data-testid="stSidebar"] h3 {

            font-size: 1.2rem !important;

        }


        [data-testid="stSidebar"]
        div[role="radiogroup"] {

            gap: 5px;

        }


        [data-testid="stSidebar"]
        div[role="radiogroup"] label {

            padding: 10px 12px;

            border-radius: 13px;

            transition: all 0.2s ease;

        }


        [data-testid="stSidebar"]
        div[role="radiogroup"] label:hover {

            background:
                rgba(255,255,255,0.5);

            transform: translateX(3px);

        }


        [data-testid="stSidebar"]
        div[role="radiogroup"]
        label:has(input:checked) {

            background:

                linear-gradient(
                    135deg,
                    rgba(249,225,231,0.85),
                    rgba(255,255,255,0.5)
                );

            border:
                1px solid rgba(255,255,255,0.8);

            box-shadow:
                0 4px 15px rgba(52,70,92,0.05);

        }


        /* ------------------------------------------
           LIQUID GLASS METRIC CARDS
        ------------------------------------------ */

        [data-testid="stMetric"] {

            background:

                linear-gradient(
                    135deg,
                    rgba(255,255,255,0.45),
                    rgba(255,255,255,0.15)
                );

            backdrop-filter: blur(20px);

            -webkit-backdrop-filter: blur(20px);

            border:
                1px solid rgba(255,255,255,0.75);

            border-radius: 24px;

            padding: 22px;

            min-height: 120px;

            box-shadow:

                0 8px 25px rgba(52,70,92,0.07),

                inset 0 1px 2px
                rgba(255,255,255,0.8);

            transition:

                transform 0.25s ease,

                box-shadow 0.25s ease;

        }


        [data-testid="stMetric"]:hover {

            transform: translateY(-3px);

            box-shadow:
                0 12px 30px rgba(52,70,92,0.12);

        }


        [data-testid="stMetricValue"] {

            font-family:
                'Space Grotesk',
                sans-serif !important;

            font-size: 2rem !important;

            font-weight: 500 !important;

            color: #34465C !important;

        }


        [data-testid="stMetricLabel"] p {

            font-size: 0.85rem;

            font-weight: 600;

            color: var(--muted);

        }


        /* ------------------------------------------
           GLASS CONTAINERS
        ------------------------------------------ */

        [data-testid="stVerticalBlockBorderWrapper"] {

            background:
                rgba(255,255,255,0.23);

            backdrop-filter: blur(18px);

            -webkit-backdrop-filter: blur(18px);

            border:
                1px solid rgba(255,255,255,0.65);

            border-radius: 24px;

            box-shadow:
                0 8px 25px rgba(52,70,92,0.06);

        }


        /* ------------------------------------------
           BUTTONS
        ------------------------------------------ */

        .stButton > button {

            background:
                rgba(255,255,255,0.4);

            border:
                1px solid rgba(255,255,255,0.85);

            border-radius: 15px;

            color: var(--text);

            font-weight: 700;

            padding: 0.65rem 1.3rem;

            backdrop-filter: blur(12px);

            transition: all 0.2s ease;

        }


        .stButton > button:hover {

            background: #F9E1E7;

            border-color: #FFFFFF;

            color: var(--text);

            transform: translateY(-2px);

            box-shadow:
                0 5px 15px rgba(52,70,92,0.10);

        }


        .stButton > button[kind="primary"] {

            background:

                linear-gradient(
                    135deg,
                    #FFF0A3,
                    #F9E1E7
                );

            color: #34465C;

            border:
                1px solid rgba(255,255,255,0.9);

        }


        /* ------------------------------------------
           INPUTS AND SELECTORS
        ------------------------------------------ */

        div[data-baseweb="select"] > div,

        div[data-baseweb="input"] > div,

        div[data-baseweb="textarea"] > div {

            background:
                rgba(255,255,255,0.45) !important;

            border:
                1px solid rgba(255,255,255,0.8)
                !important;

            border-radius: 12px !important;

            color: var(--text) !important;

        }


        /* ------------------------------------------
           ALERTS
        ------------------------------------------ */

        [data-testid="stAlert"] {

            border-radius: 16px;

            backdrop-filter: blur(12px);

            border:
                1px solid rgba(255,255,255,0.65);

        }


        /* ------------------------------------------
           DATA TABLES
        ------------------------------------------ */

        [data-testid="stDataFrame"] {

            border-radius: 18px;

            overflow: hidden;

            background:
                rgba(255,255,255,0.3);

        }


        /* ------------------------------------------
           CHART CONTAINERS
        ------------------------------------------ */

        [data-testid="stPlotlyChart"] {

            background:
                rgba(255,255,255,0.23);

            backdrop-filter: blur(16px);

            border:
                1px solid rgba(255,255,255,0.65);

            border-radius: 22px;

            padding: 12px;

        }


        /* ------------------------------------------
           TABS
        ------------------------------------------ */

        .stTabs [data-baseweb="tab-list"] {

            gap: 8px;

            background:
                rgba(255,255,255,0.25);

            border-radius: 14px;

            padding: 5px;

        }


        .stTabs [data-baseweb="tab"] {

            border-radius: 10px;

            padding: 10px 18px;

        }


        .stTabs [aria-selected="true"] {

            background: #F9E1E7;

            color: #34465C;

        }


        /* ------------------------------------------
           HEADER AND DIVIDERS
        ------------------------------------------ */

        [data-testid="stHeader"] {

            background: transparent;

        }


        hr {

            border-color:
                rgba(255,255,255,0.65) !important;

        }


        footer {

            visibility: hidden;

        }


        /* ------------------------------------------
           RESPONSIVE LAYOUT
        ------------------------------------------ */

        @media (max-width: 768px) {

            .block-container {

                padding-left: 1rem;

                padding-right: 1rem;

                padding-top: 2rem;

            }

            h1 {

                font-size: 2.3rem !important;

            }

            [data-testid="stMetricValue"] {

                font-size: 1.5rem !important;

            }

            [data-testid="stMetric"] {

                padding: 14px;

            }

        }


        /* ------------------------------------------
           REDUCED MOTION ACCESSIBILITY
        ------------------------------------------ */

        @media (prefers-reduced-motion: reduce) {

            * {

                animation: none !important;

                transition: none !important;

            }

            .weather-background {

                display: none;

            }

        }

        </style>
        """,

        unsafe_allow_html=True
    )

    apply_background()


# ==================================================
# 5. SHARED PLOTLY CHART THEME
# ==================================================

def style_chart(fig, height=400):

    fig.update_layout(

        paper_bgcolor="rgba(0,0,0,0)",

        plot_bgcolor="rgba(0,0,0,0)",

        font=dict(

            family="Manrope, sans-serif",

            color=COLORS["text"],

            size=12
        ),

        colorway=[

            "#D98FA7",

            "#D4B44C",

            "#79AFCB",

            "#8BAF86",

            "#A79ACB"
        ],

        height=height,

        margin=dict(

            l=25,

            r=25,

            t=50,

            b=25
        ),

        hoverlabel=dict(

            bgcolor="#FFF5F8",

            font_color=COLORS["text"],

            bordercolor="#FFFFFF"
        ),

        legend=dict(

            bgcolor="rgba(255,255,255,0.2)"
        )
    )

    fig.update_xaxes(

        gridcolor="rgba(52,70,92,0.08)",

        zeroline=False
    )

    fig.update_yaxes(

        gridcolor="rgba(52,70,92,0.08)",

        zeroline=False
    )

    return fig