from __future__ import annotations

import streamlit as st

from frontend.components.state import api
from frontend.services.api_client import ApiError


def render_login() -> None:
    st.markdown(
        '<div class="nx-login-head"><div class="nx-brand-mark">N</div>'
        "<h1>Nexora Knowledge Hub</h1>"
        "<p>Sign in to ask questions about company policies and procedures.</p></div>",
        unsafe_allow_html=True,
    )
    _, center, _ = st.columns([1, 2.2, 1])
    with center:
        with st.form("login", border=True):
            username = st.text_input("Username", autocomplete="username")
            password = st.text_input("Password", type="password", autocomplete="current-password")
            submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
        if submitted:
            if not username or not password:
                st.error("Enter your username and password.")
                return
            try:
                result = api().login(username.strip(), password)
            except ApiError as exc:
                st.error(str(exc))
                return
            st.session_state.token = result["access_token"]
            st.session_state.user = {"username": result["username"], "role": result["role"]}
            st.rerun()
        st.markdown(
            '<div class="nx-login-foot">Accounts are created from BOOTSTRAP_* settings in .env. '
            "POC authentication - not a production identity provider.</div>",
            unsafe_allow_html=True,
        )
