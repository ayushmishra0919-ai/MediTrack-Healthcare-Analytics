"""MediTrack – Smart Healthcare Analytics & Prediction System.

Main Streamlit application entry point featuring a premium Healthcare SaaS UI,
fixed navigation sidebar, persistent SQLite initialization, and modular routing.
"""

import streamlit as st

from config import APP_TITLE, APP_VERSION, DB_PATH
from database.db import init_db, seed_database_if_empty
from modules.analytics import (
    get_total_patients_count,
    render_analytics_page,
    render_dashboard_page,
)
from modules.appointments import render_appointments_page
from modules.patients import render_patients_page
from modules.prediction import render_prediction_page
from modules.reports import render_about_page, render_reports_page
from modules.ui import ICONS, inject_global_css

st.set_page_config(
    page_title=f"{APP_TITLE} — Healthcare Analytics Platform",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Initializing MediTrack database...")
def _ensure_database_ready() -> dict:
    """Create tables and seed initial demo data once per server startup if DB is empty."""
    init_db()
    return seed_database_if_empty()


def main() -> None:
    """Render the SaaS sidebar navigation and route to the active page module."""
    inject_global_css()
    _ensure_database_ready()

    pages = [
        ("▦  Dashboard", render_dashboard_page),
        ("◎  Patients", render_patients_page),
        ("◷  Appointments", render_appointments_page),
        ("◔  Data Analytics", render_analytics_page),
        ("◈  ML Predictions", render_prediction_page),
        ("▤  Reports", render_reports_page),
        ("ⓘ  About Project", render_about_page),
    ]
    nav_labels = [label for label, _ in pages]
    page_map = dict(pages)

    with st.sidebar:
        st.markdown(
            f"""
            <div class="mt-brand">
                <div class="mt-brand-icon">{ICONS["logo"]}</div>
                <div>
                    <div class="mt-brand-name">{APP_TITLE}</div>
                    <div class="mt-brand-tag">Healthcare SaaS</div>
                </div>
            </div>
            <div class="mt-nav-section-label">Workspace</div>
            """,
            unsafe_allow_html=True,
        )

        selected_label = st.radio(
            "Navigation",
            options=nav_labels,
            label_visibility="collapsed",
            key="sidebar_nav",
        )

        patient_count = get_total_patients_count()
        st.markdown(
            f"""
            <div class="mt-profile-card">
                <div class="mt-profile-row">
                    <div class="mt-avatar">HA</div>
                    <div>
                        <div class="mt-profile-name">Hospital Admin</div>
                        <div class="mt-profile-role">Operations Lead</div>
                    </div>
                </div>
                <div class="mt-db-status">
                    <span><span class="mt-status-dot"></span>SQLite Live</span>
                    <span><strong>{patient_count:,}</strong> patients</span>
                </div>
                <div style="margin-top:0.35rem;font-size:0.68rem;color:#94A3B8;">
                    {DB_PATH.name} · v{APP_VERSION}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    page_map[selected_label]()


if __name__ == "__main__":
    main()
