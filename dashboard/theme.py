from __future__ import annotations
from html import escape
import streamlit as st

THEME = {
    "page_bg": "#171C22",
    "background": "#1E252D",
    "surface": "#29323D",
    "surface_glow": "#3A424C",
    "foreground": "#F1F3F5",
    "text": "#E6E8EB",
    "muted": "#A3ADB8",
    "border": "rgba(255,255,255,0.12)",
    "divider": "#414B56",
    "primary": "#7FA88A",
    "primary_text": "#17221B",
    "accent": "#7FA88A",
}

def to_css() -> str:
    return """
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');

    :root {
        --page-bg: #171C22;
        --background: #1E252D;
        --surface: #29323D;
        --surface-glow: #3A424C;
        --foreground: #F1F3F5;
        --text: #E6E8EB;
        --muted: #A3ADB8;
        --border: rgba(255,255,255,0.12);
        --divider: #414B56;
        --primary: #7FA88A;
        --primary-text: #17221B;
        --accent: #7FA88A;
    }

    html, body, .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stMainBlockContainer"] {
        background: #171C22 !important;
        color: #E6E8EB !important;
        font-family: 'IBM Plex Sans', sans-serif !important;
    }

    .main .block-container {
        max-width: 1500px;
        padding: 2rem 3rem 4rem;
        background: #1E252D !important;
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 28px;
        min-height: 94vh;
    }

    section[data-testid="stSidebar"] {
        background: #171C22 !important;
        border-right: 1px solid rgba(255,255,255,0.10);
    }

    section[data-testid="stSidebar"] * {
        color: #E6E8EB;
    }

    h1, h2, h3, h4 {
        color: #F1F3F5 !important;
        font-family: 'IBM Plex Sans', sans-serif !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em;
        text-wrap: balance;
    }

    [data-testid="stMetricValue"] {
        font-variant-numeric: tabular-nums;
        letter-spacing: -0.01em;
    }

    ::selection {
        background: rgba(127,168,138,0.35);
        color: #F1F3F5;
    }

    a {
        text-underline-offset: 2px;
    }

    p, li, label, span,
    [data-testid="stMarkdownContainer"] {
        color: #E6E8EB;
    }

    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] * {
        color: #A3ADB8 !important;
    }

    /* Alert boxes (st.info / warning / success / error) keep Streamlit's
       light pastel backgrounds, so force dark text and icons inside them;
       the app-wide light text color is unreadable on those backgrounds. */
    [data-testid="stAlert"],
    [data-testid="stAlert"] p,
    [data-testid="stAlert"] span,
    [data-testid="stAlert"] div,
    [data-testid="stAlert"] li,
    [data-testid="stAlert"] a,
    [data-testid="stNotification"],
    [data-testid="stNotification"] p,
    [data-testid="stNotification"] span,
    [data-testid="stNotification"] div {
        color: #262730 !important;
    }

    [data-testid="stAlert"] svg,
    [data-testid="stNotification"] svg {
        fill: #262730 !important;
    }

    .colbo-hero {
        padding: 3.5rem;
        margin-bottom: 2.5rem;
        min-height: 290px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        background: #29323D;
        border: 1px solid rgba(255,255,255,0.14);
        border-radius: 28px;
    }

    .colbo-eyebrow {
        color: #7FA88A;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.20em;
        margin-bottom: 1.2rem;
    }

    .colbo-hero-title {
        color: #F1F3F5;
        font-family: 'IBM Plex Sans', sans-serif;
        font-size: clamp(2rem, 4vw, 3.5rem);
        font-weight: 700;
        letter-spacing: -0.02em;
        line-height: 1.05;
        margin-bottom: 1.2rem;
    }

    .colbo-hero-subtitle {
        color: #A3ADB8;
        font-size: 1rem;
        line-height: 1.8;
        max-width: 700px;
    }

    .colbo-card {
        min-height: 190px;
        padding: 2rem;
        background: #29323D;
        border: 1px solid rgba(255,255,255,0.14);
        border-radius: 24px;
    }

    .colbo-card-label {
        color: #7FA88A;
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.16em;
        margin-bottom: 1.2rem;
    }

    .colbo-card-title {
        color: #F1F3F5;
        font-family: 'IBM Plex Sans', sans-serif;
        font-size: 1.4rem;
        font-weight: 600;
        margin-bottom: 0.8rem;
    }

    .colbo-card-description {
        color: #A3ADB8;
        font-size: 0.9rem;
        line-height: 1.7;
    }

    [data-testid="stMetric"] {
        background: #29323D;
        border: 1px solid rgba(255,255,255,0.13);
        border-radius: 20px;
        padding: 1.4rem;
    }

    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] * {
        color: #A3ADB8 !important;
    }

    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] * {
        color: #F1F3F5 !important;
        font-family: 'IBM Plex Sans', sans-serif;
    }

    [data-testid="stPlotlyChart"] {
        background: #29323D;
        border: 1px solid rgba(255,255,255,0.10);
        border-radius: 20px;
        padding: 0.7rem;
    }

    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    div[data-baseweb="textarea"] > div {
        background: #29323D !important;
        border: 1px solid rgba(255,255,255,0.16) !important;
        border-radius: 12px !important;
    }

    div[data-baseweb="select"] *,
    div[data-baseweb="input"] input,
    div[data-baseweb="textarea"] textarea {
        color: #E6E8EB !important;
    }

    [data-baseweb="popover"],
    [data-baseweb="menu"],
    [role="listbox"] {
        background: #29323D !important;
        color: #E6E8EB !important;
    }

    [role="option"] {
        color: #E6E8EB !important;
    }

    .stButton > button,
    .stDownloadButton > button {
        background: #7FA88A !important;
        color: #17221B !important;
        border: none !important;
        border-radius: 999px !important;
        font-weight: 700;
        padding: 0.55rem 1.6rem;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        background: #9BC0A5 !important;
        color: #17221B !important;
    }

    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        background: #29323D !important;
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 16px;
        overflow: hidden;
    }

    [data-testid="stExpander"] {
        background: #29323D;
        border: 1px solid rgba(255,255,255,0.12);
        border-radius: 16px;
    }

    hr {
        border-color: #414B56 !important;
    }

    [data-testid="stSidebarNav"] a[aria-current="page"] {
        background: #29323D;
        border-left: 3px solid #7FA88A;
    }

    [data-testid="stSidebarNav"] a:hover {
        background: #29323D;
    }

    #MainMenu, footer {
        visibility: hidden;
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stMetric"], .colbo-card {
        transition: border-color 0.2s ease, transform 0.2s ease;
    }

    [data-testid="stMetric"]:hover, .colbo-card:hover {
        border-color: rgba(127,168,138,0.55);
        transform: translateY(-2px);
    }

    .colbo-hero {
        border-left: 3px solid #7FA88A;
    }

    .main .block-container {
        animation: page-in 0.3s ease-out;
    }

    @keyframes page-in {
        from { opacity: 0; transform: translateY(6px); }
        to { opacity: 1; transform: none; }
    }

    @media (prefers-reduced-motion: reduce) {
        * { animation: none !important; transition: none !important; }
    }

    @media(max-width: 900px) {
        .main .block-container {
            padding: 1rem;
            margin: 0;
        }

        .colbo-hero {
            padding: 2rem;
        }
    }

    /* Keyboard focus stays visible on every control, not just text fields. */
    [data-testid="stAppViewContainer"] :focus-visible {
        outline: 2px solid var(--accent) !important;
        outline-offset: 2px;
    }

    /* The page still works with animations turned off. */
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            animation-duration: 0.001ms !important;
            transition-duration: 0.001ms !important;
        }
    }

    /* Wide tables get their own scroll area instead of squeezing the page. */
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid var(--border);
        border-radius: 12px;
        overflow: auto;
    }

    /* Captions and help text were hard to read on the dark page. */
    [data-testid="stCaptionContainer"], .stCaption, small {
        color: #C3CBD4 !important;
    }
    """

def apply_theme() -> None:
    st.markdown(f"<style>{to_css()}</style>", unsafe_allow_html=True)

def render_hero(title: str, subtitle: str = "",
                eyebrow: str = "STUDENT PERFORMANCE EXPLORER") -> None:
    st.markdown(
        f"""
        <section class="colbo-hero">
            <div class="colbo-hero-title">{escape(str(title))}</div>
            <div class="colbo-hero-subtitle">{escape(str(subtitle))}</div>
        </section>
        """,
        unsafe_allow_html=True
    )

def render_glass_card(title: str, description: str = "",
                      label: str = "ACADEMIC WORKSPACE") -> None:
    st.markdown(
        f"""
        <section class="colbo-card">
            <div class="colbo-card-title">{escape(str(title))}</div>
            <div class="colbo-card-description">{escape(str(description))}</div>
        </section>
        """,
        unsafe_allow_html=True
    )
