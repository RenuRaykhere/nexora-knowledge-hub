import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.components.auth import render_login  # noqa: E402
from frontend.components.layout import inject_css, render_sidebar  # noqa: E402
from frontend.components.state import auth_required, ensure_local_session, init_state, is_admin  # noqa: E402

st.set_page_config(page_title="Nexora Knowledge Hub", page_icon=":material/auto_awesome:", layout="centered",
                   initial_sidebar_state="expanded")
inject_css()
init_state()

if auth_required():
    if not st.session_state.token:
        render_login()
        st.stop()
else:
    ensure_local_session()

PAGES_DIR = Path(__file__).parent / "pages"
pages = {
    "chat": st.Page(PAGES_DIR / "chat.py", title="Assistant", icon=":material/forum:", default=True),
    "documents": st.Page(PAGES_DIR / "documents.py", title="Document Library", icon=":material/folder_open:"),
}
if is_admin():
    pages["diagnostics"] = st.Page(PAGES_DIR / "diagnostics.py", title="System Health", icon=":material/monitor_heart:")
    pages["evaluation"] = st.Page(PAGES_DIR / "evaluation.py", title="Evaluation", icon=":material/analytics:")

navigation = st.navigation(list(pages.values()), position="hidden")
st.session_state["_pages"] = pages
render_sidebar(pages)
navigation.run()
