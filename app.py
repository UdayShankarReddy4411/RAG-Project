import streamlit as st


st.set_page_config(
        page_title="GPU-Accelerated RAG System",
        page_icon="🚀",
        layout="wide",
        initial_sidebar_state="expanded"
    )

import os
import atexit

from database import MongoDB
from auth import show_login_page, show_signup_page, check_session, logout_user
from rag import EnhancedRAG
from notebooks import show_notebooks_page, show_notebook_detail_page, show_document_view_page
from settings import show_settings_page
from chat import show_chat_page
from utils import init_session_state, cleanup_temp_files, set_page_style

st.markdown("""
<style>
    /* ── Google Fonts ── */
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=Playfair+Display:wght@500;600&display=swap');
 
    /* ── Root Variables ── */
    :root {
        --glass-bg:       rgba(255, 255, 255, 0.10);
        --glass-border:   rgba(255, 255, 255, 0.22);
        --glass-shadow:   0 8px 32px rgba(0, 0, 0, 0.25);
        --blur:           blur(18px);
        --accent:         #a78bfa;          /* soft violet */
        --accent-warm:    #f0abfc;          /* lilac-pink   */
        --accent-cool:    #7dd3fc;          /* sky blue     */
        --text-primary:   rgba(255,255,255,0.92);
        --text-muted:     rgba(255,255,255,0.55);
        --radius:         16px;
        --radius-sm:      10px;
        --font-body:      'DM Sans', sans-serif;
        --font-display:   'Playfair Display', serif;
    }
 
    /* ── App Background ── */
    .stApp {
        background:
            radial-gradient(ellipse at 20% 20%, rgba(167,139,250,0.30) 0%, transparent 55%),
            radial-gradient(ellipse at 80% 80%, rgba(125,211,252,0.25) 0%, transparent 55%),
            radial-gradient(ellipse at 60% 10%, rgba(240,171,252,0.20) 0%, transparent 45%),
            linear-gradient(135deg, #0f0c29 0%, #1a1535 40%, #0d1b3e 100%);
        background-attachment: fixed;
        font-family: var(--font-body);
        color: var(--text-primary);
    }
 
    /* ── Noise grain overlay ── */
    .stApp::before {
        content: "";
        position: fixed;
        inset: 0;
        background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 256 256' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='noise'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23noise)' opacity='0.04'/%3E%3C/svg%3E");
        pointer-events: none;
        z-index: 0;
        opacity: 0.5;
    }
 
    /* ── Sidebar — glass panel ── */
    section[data-testid="stSidebar"] {
        background: var(--glass-bg) !important;
        backdrop-filter: var(--blur);
        -webkit-backdrop-filter: var(--blur);
        border-right: 1px solid var(--glass-border);
        box-shadow: var(--glass-shadow);
    }
 
    section[data-testid="stSidebar"] * {
        color: var(--text-primary) !important;
        font-family: var(--font-body) !important;
    }
 
    /* ── Sidebar title ── */
    section[data-testid="stSidebar"] h1 {
        font-family: var(--font-display) !important;
        font-size: 1.4rem !important;
        background: linear-gradient(90deg, var(--accent-warm), var(--accent-cool));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.25rem;
    }
 
    /* ── Radio nav pills ── */
    div[data-testid="stRadio"] > label {
        display: none;
    }
    div[data-testid="stRadio"] > div {
        gap: 6px !important;
    }
    div[data-testid="stRadio"] > div > label {
        background: var(--glass-bg);
        border: 1px solid var(--glass-border);
        backdrop-filter: var(--blur);
        border-radius: var(--radius-sm) !important;
        padding: 10px 16px !important;
        transition: background 0.25s, border-color 0.25s;
        cursor: pointer;
    }
    div[data-testid="stRadio"] > div > label:hover {
        background: rgba(167,139,250,0.18);
        border-color: var(--accent);
    }
    div[data-testid="stRadio"] > div > label[data-checked="true"] {
        background: rgba(167,139,250,0.25);
        border-color: var(--accent);
        box-shadow: 0 0 12px rgba(167,139,250,0.30);
    }
 
    /* ── Buttons ── */
    .stButton > button {
        background: var(--glass-bg) !important;
        backdrop-filter: var(--blur);
        -webkit-backdrop-filter: var(--blur);
        border: 1px solid var(--glass-border) !important;
        border-radius: var(--radius-sm) !important;
        color: var(--text-primary) !important;
        font-family: var(--font-body) !important;
        font-weight: 500 !important;
        letter-spacing: 0.02em;
        padding: 10px 22px !important;
        transition: background 0.25s, border-color 0.25s, box-shadow 0.25s, transform 0.15s !important;
    }
    .stButton > button:hover {
        background: rgba(167,139,250,0.22) !important;
        border-color: var(--accent) !important;
        box-shadow: 0 4px 20px rgba(167,139,250,0.25) !important;
        transform: translateY(-1px);
    }
    .stButton > button:active {
        transform: translateY(0px);
    }
 
    /* ── Text inputs ── */
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea {
        background: var(--glass-bg) !important;
        backdrop-filter: var(--blur);
        -webkit-backdrop-filter: var(--blur);
        border: 1px solid var(--glass-border) !important;
        border-radius: var(--radius-sm) !important;
        color: var(--text-primary) !important;
        font-family: var(--font-body) !important;
        padding: 10px 14px !important;
        transition: border-color 0.25s, box-shadow 0.25s;
    }
    .stTextInput > div > div > input:focus,
    .stTextArea > div > div > textarea:focus {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 3px rgba(167,139,250,0.15) !important;
        outline: none !important;
    }
    .stTextInput > div > div > input::placeholder,
    .stTextArea > div > div > textarea::placeholder {
        color: var(--text-muted) !important;
    }
 
    /* ── Select boxes ── */
    .stSelectbox > div > div {
        background: var(--glass-bg) !important;
        backdrop-filter: var(--blur);
        border: 1px solid var(--glass-border) !important;
        border-radius: var(--radius-sm) !important;
        color: var(--text-primary) !important;
    }
 
    /* ── Metric cards ── */
    div[data-testid="metric-container"] {
        background: var(--glass-bg);
        backdrop-filter: var(--blur);
        -webkit-backdrop-filter: var(--blur);
        border: 1px solid var(--glass-border);
        border-radius: var(--radius);
        box-shadow: var(--glass-shadow);
        padding: 18px 22px;
    }
 
    /* ── Expanders ── */
    details {
        background: var(--glass-bg) !important;
        backdrop-filter: var(--blur);
        border: 1px solid var(--glass-border) !important;
        border-radius: var(--radius) !important;
        box-shadow: var(--glass-shadow);
        margin-bottom: 10px;
    }
    details summary {
        color: var(--text-primary) !important;
        font-family: var(--font-body) !important;
        font-weight: 500;
        padding: 12px 16px;
    }
 
    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] {
        background: var(--glass-bg);
        backdrop-filter: var(--blur);
        border: 1px solid var(--glass-border);
        border-radius: var(--radius);
        padding: 4px;
        gap: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent !important;
        border-radius: var(--radius-sm) !important;
        color: var(--text-muted) !important;
        font-family: var(--font-body) !important;
        transition: background 0.2s;
    }
    .stTabs [aria-selected="true"] {
        background: rgba(167,139,250,0.25) !important;
        color: var(--text-primary) !important;
        box-shadow: 0 2px 12px rgba(167,139,250,0.20);
    }
 
    /* ── Chat bubbles ── */
    .chat-bubble {
        padding: 14px 18px;
        border-radius: var(--radius);
        margin: 8px 0;
        max-width: 72%;
        font-family: var(--font-body);
        font-size: 0.95rem;
        line-height: 1.6;
        backdrop-filter: var(--blur);
        -webkit-backdrop-filter: var(--blur);
        border: 1px solid var(--glass-border);
        box-shadow: var(--glass-shadow);
        animation: fadeUp 0.3s ease forwards;
    }
    .user-bubble {
        background: rgba(167,139,250,0.20);
        border-color: rgba(167,139,250,0.35);
        margin-left: auto;
        border-bottom-right-radius: 4px;
    }
    .bot-bubble {
        background: rgba(125,211,252,0.12);
        border-color: rgba(125,211,252,0.28);
        margin-right: auto;
        border-bottom-left-radius: 4px;
    }
 
    /* ── Glass card utility ── */
    .glass-card {
        background: var(--glass-bg);
        backdrop-filter: var(--blur);
        -webkit-backdrop-filter: var(--blur);
        border: 1px solid var(--glass-border);
        border-radius: var(--radius);
        box-shadow: var(--glass-shadow);
        padding: 24px;
        margin-bottom: 16px;
    }
 
    /* ── Page headings ── */
    h1, h2, h3 {
        font-family: var(--font-display) !important;
        color: var(--text-primary) !important;
        letter-spacing: -0.01em;
    }
    h1 { font-size: 2.1rem !important; }
    h2 { font-size: 1.5rem !important; }
    h3 { font-size: 1.2rem !important; }
 
    /* ── Dividers ── */
    hr {
        border: none;
        border-top: 1px solid var(--glass-border);
        margin: 20px 0;
    }
 
    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb {
        background: rgba(167,139,250,0.35);
        border-radius: 3px;
    }
    ::-webkit-scrollbar-thumb:hover {
        background: rgba(167,139,250,0.55);
    }
 
    /* ── Progress bar ── */
    .progress-bar {
        width: 100%;
        background: rgba(255,255,255,0.08);
        border-radius: 100px;
        overflow: hidden;
        margin: 10px 0;
        border: 1px solid var(--glass-border);
    }
    .progress-bar-fill {
        height: 6px;
        background: linear-gradient(90deg, var(--accent), var(--accent-cool));
        border-radius: 100px;
        transition: width 0.6s ease;
    }
 
    /* ── Animations ── */
    @keyframes fadeUp {
        from { opacity: 0; transform: translateY(8px); }
        to   { opacity: 1; transform: translateY(0);   }
    }
    @keyframes shimmer {
        0%   { background-position: -200% center; }
        100% { background-position:  200% center; }
    }
 
    /* ── Glow accent on focus elements ── */
    .stTextInput > div > div > input:focus {
        animation: none;
    }
 
    /* ── Badge ── */
    .glass-badge {
        display: inline-block;
        background: rgba(167,139,250,0.18);
        border: 1px solid rgba(167,139,250,0.35);
        border-radius: 100px;
        padding: 3px 12px;
        font-size: 0.78rem;
        font-family: var(--font-body);
        color: var(--accent-warm);
        letter-spacing: 0.04em;
        font-weight: 500;
    }
 
    /* ── Remove Streamlit default branding ── */
    #MainMenu, footer, header { visibility: hidden; }
 
    /* ── Smooth page fade-in ── */
    .main .block-container {
        animation: fadeUp 0.5s ease forwards;
        padding-top: 2rem;
    }
</style>
""", unsafe_allow_html=True)
def main():
    """Main application entry point."""
    
    set_page_style()
    
    init_session_state()
    
    if not st.session_state.mongo_db:
        connection_string = os.environ.get("MONGODB_URI", "mongodb://localhost:27017/")
        st.session_state.mongo_db = MongoDB(connection_string)
    
    logged_in = check_session(st.session_state.mongo_db)
    
    if not logged_in and st.session_state.user is None:
        st.markdown(
            """<h1 style="color: lightblue; font-family: 'Ceveat', cursive;">
                🚀 Advanced RAG System with Multiple Modes
            </h1>""",
            unsafe_allow_html=True
        )
        
        if st.session_state.auth_page == "login":
            show_login_page(st.session_state.mongo_db)
        else:
            show_signup_page(st.session_state.mongo_db)
        return
    
    with st.sidebar:
        st.title("WELCOME ")
        st.markdown(f"Welcome, **{st.session_state.user['name']}**!")
        
        st.header("📌 Navigation")
        nav_options = {
            "chat": "💬 Chat",
            "notebooks": "📚 Notebooks",
            "settings": "⚙️ Settings"
        }
        
        selected_nav = st.radio(
            "Go to",
            options=list(nav_options.keys()),
            format_func=lambda x: nav_options[x],
            key="nav_selection",
            index=list(nav_options.keys()).index(st.session_state.page) if st.session_state.page in nav_options else 0
        )
        
        if selected_nav != st.session_state.page and st.session_state.page in nav_options:
            st.session_state.page = selected_nav
            st.rerun()
        
        st.button("Logout", on_click=logout_user, args=(st.session_state.mongo_db,))
    
    if st.session_state.page == "notebooks":
        show_notebooks_page(st.session_state.mongo_db, st.session_state.user['user_id'])
    elif st.session_state.page == "notebook_detail":
        show_notebook_detail_page(
            st.session_state.mongo_db, 
            st.session_state.user['user_id'],
            EnhancedRAG
        )
    elif st.session_state.page == "document_view":
        show_document_view_page(st.session_state.mongo_db, st.session_state.user['user_id'])
    elif st.session_state.page == "settings":
        show_settings_page(st.session_state.mongo_db, st.session_state.user['user_id'])
    else:
        show_chat_page(
            st.session_state.mongo_db, 
            st.session_state.user['user_id'],
            EnhancedRAG
        )

if __name__ == "__main__":
    atexit.register(cleanup_temp_files)
    
    main()