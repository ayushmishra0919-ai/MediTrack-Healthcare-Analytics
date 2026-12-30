"""Reports & CSV exports module + polished About Project page."""

import json
from typing import Dict

import pandas as pd
import streamlit as st

from config import (
    APP_SUBTITLE,
    APP_TITLE,
    APP_VERSION,
    EVAL_REPORT_CSV_PATH,
    EVAL_RESULTS_PATH,
    MODEL_METADATA_PATH,
)
from modules.analytics import (
    compute_department_summary,
    compute_monthly_summary,
    load_analytics_dataframe,
)
from modules.ui import (
    PALETTE,
    render_empty_state,
    render_kpi_grid,
    render_page_header,
)


# ---------------------------------------------------------------------------
# Pure CSV builder functions (preserved unchanged for Pytest & integrity)
# ---------------------------------------------------------------------------

def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize any DataFrame to UTF-8 CSV bytes for download."""
    return df.to_csv(index=False).encode("utf-8")


def build_all_reports(target_engine=None) -> Dict[str, pd.DataFrame]:
    """Generate all four operational and ML evaluation report DataFrames."""
    analytics_df = load_analytics_dataframe(target_engine=target_engine)

    if analytics_df.empty:
        appt_report = pd.DataFrame(
            columns=[
                "appointment_code", "patient_code", "department", "appointment_date",
                "scheduled_date", "lead_days", "status", "sms_received", "no_show_probability",
            ]
        )
    else:
        appt_report = analytics_df[
            [
                "appointment_code", "patient_code", "age", "gender", "department",
                "appointment_date", "scheduled_date", "lead_days", "status",
                "sms_received", "no_show_probability",
            ]
        ].copy()
        appt_report["appointment_date"] = appt_report["appointment_date"].dt.strftime("%Y-%m-%d")
        appt_report["scheduled_date"] = appt_report["scheduled_date"].dt.strftime("%Y-%m-%d %H:%M")

    dept_report = compute_department_summary(analytics_df)
    monthly_report = compute_monthly_summary(analytics_df)

    if EVAL_REPORT_CSV_PATH.exists():
        ml_report = pd.read_csv(EVAL_REPORT_CSV_PATH)
    else:
        ml_report = pd.DataFrame(
            columns=[
                "Model", "Selected", "Accuracy", "Precision", "Recall",
                "F1-Score", "ROC-AUC", "True Negatives", "False Positives",
                "False Negatives", "True Positives",
            ]
        )

    return {
        "appointments": appt_report,
        "departments": dept_report,
        "monthly": monthly_report,
        "ml_evaluation": ml_report,
    }


# ---------------------------------------------------------------------------
# Streamlit UI: Reports
# ---------------------------------------------------------------------------

def render_reports_page() -> None:
    """Render the redesigned downloadable CSV Reports center."""
    render_page_header(
        title="Reports & Data Exports",
        subtitle="Filter live operational datasets, preview summary tables, and export clean CSV reports.",
    )

    raw_df = load_analytics_dataframe()
    has_dates = not raw_df.empty

    col_cat, col_dates = st.columns([2.1, 1.3], vertical_alignment="bottom")
    with col_cat:
        category = st.radio(
            "Select Report Category",
            options=[
                "Appointment Summary",
                "Department-wise Report",
                "Monthly Analytics Report",
                "ML Evaluation Report",
            ],
            horizontal=True,
            key="report_category_radio",
        )
    with col_dates:
        start_d, end_d = None, None
        if has_dates and category != "ML Evaluation Report":
            min_d = raw_df["appointment_date"].dt.date.min()
            max_d = raw_df["appointment_date"].dt.date.max()
            picked = st.date_input(
                "Date Range Filter",
                value=(min_d, max_d),
                min_value=min_d,
                max_value=max_d,
                key="report_date_range",
            )
            if isinstance(picked, (tuple, list)) and len(picked) == 2:
                start_d, end_d = picked[0], picked[1]

    # Build filtered report dynamically
    if category == "ML Evaluation Report":
        df = pd.read_csv(EVAL_REPORT_CSV_PATH) if EVAL_REPORT_CSV_PATH.exists() else pd.DataFrame()
        filename = "meditrack_ml_evaluation_report.csv"
        subtitle_note = "Hold-out test set metrics comparing Logistic Regression and Random Forest Classifier."
    else:
        filtered = load_analytics_dataframe(start_date=start_d, end_date=end_d) if has_dates else raw_df
        if category == "Appointment Summary":
            if filtered.empty:
                df = pd.DataFrame()
            else:
                df = filtered[
                    [
                        "appointment_code", "patient_code", "age", "gender", "department",
                        "appointment_date", "scheduled_date", "lead_days", "status",
                        "sms_received", "no_show_probability",
                    ]
                ].copy()
                df["appointment_date"] = df["appointment_date"].dt.strftime("%Y-%m-%d")
                df["scheduled_date"] = df["scheduled_date"].dt.strftime("%Y-%m-%d %H:%M")
            filename = "meditrack_appointment_summary.csv"
            subtitle_note = "Detailed appointment-level export joined with patient demographics."
        elif category == "Department-wise Report":
            df = compute_department_summary(filtered)
            filename = "meditrack_department_report.csv"
            subtitle_note = "Aggregated volume, attendance rate, no-show rate, and average lead time per department."
        else:
            df = compute_monthly_summary(filtered)
            filename = "meditrack_monthly_report.csv"
            subtitle_note = "Monthly breakdown of total, completed, no-show, cancelled, and scheduled visits."

    render_kpi_grid(
        [
            {
                "label": "Selected Report",
                "value": category.replace(" Report", "").replace(" Summary", ""),
                "subtitle": filename,
                "icon": "file_text",
                "accent": PALETTE["navy"],
                "icon_bg": "#EEF2F7",
            },
            {
                "label": "Rows Ready to Export",
                "value": f"{len(df):,}",
                "subtitle": f"{len(df.columns)} columns included",
                "icon": "check_circle",
                "accent": PALETTE["teal"],
                "icon_bg": PALETTE["teal_soft"],
            },
            {
                "label": "Export Format",
                "value": "UTF-8 CSV",
                "subtitle": "Compatible with Excel & BI tools",
                "icon": "activity",
                "accent": PALETTE["cyan"],
                "icon_bg": PALETTE["cyan_soft"],
            },
        ],
        columns=3,
    )

    if df.empty:
        render_empty_state("No data available for export", "Adjust the date range filter or verify the database is populated.")
        return

    c_head, c_dl = st.columns([3, 1.15], vertical_alignment="center")
    with c_head:
        st.markdown(f"#### Preview — {category}")
        st.caption(subtitle_note)
    with c_dl:
        st.download_button(
            label="Download CSV",
            data=dataframe_to_csv_bytes(df),
            file_name=filename,
            mime="text/csv",
            type="primary",
            use_container_width=True,
        )

    st.dataframe(df.head(500), use_container_width=True, hide_index=True, height=420)


# ---------------------------------------------------------------------------
# Streamlit UI: About Project
# ---------------------------------------------------------------------------

def render_about_page() -> None:
    """Render the redesigned About Project documentation page."""
    render_page_header(
        title=f"About {APP_TITLE}",
        subtitle=f"{APP_SUBTITLE} · Version {APP_VERSION}",
    )

    st.markdown(
        """
        <div class="mt-info-card" style="border-left: 4px solid #0D9488; margin-bottom: 1rem;">
            <strong>Executive Summary:</strong> MediTrack is an end-to-end healthcare operations analytics and
            appointment no-show prediction platform built with Python, SQLite, SQLAlchemy, Pandas, Scikit-learn,
            Plotly, Streamlit, and Pytest. It is strictly a <em>management &amp; operational analytics</em> system —
            <strong>not</strong> a medical diagnosis or treatment tool.
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="mt-info-card">
                <h4>Real-World Problem Statement</h4>
                Missed outpatient appointments waste clinician capacity, increase hospital costs, and delay
                care for other patients. MediTrack empowers administrators to track KPIs, detect operational
                bottlenecks, and prioritize reminder outreach using transparent risk estimates.
                <h4 style="margin-top:1rem;">Technology Stack</h4>
                <ul style="margin:0.3rem 0 0 1.1rem;padding:0;">
                    <li><strong>Data &amp; Backend:</strong> Python 3.12, Pandas, NumPy</li>
                    <li><strong>Database:</strong> SQLite + SQLAlchemy ORM (foreign keys enforced)</li>
                    <li><strong>Machine Learning:</strong> Scikit-learn (Logistic Regression &amp; Random Forest)</li>
                    <li><strong>Frontend UI:</strong> Streamlit, Plotly, Custom Healthcare SaaS CSS</li>
                    <li><strong>Quality Assurance:</strong> Pytest unit, DB, validation &amp; ML tests</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="mt-info-card">
                <h4>System Architecture</h4>
                <ol style="margin:0.3rem 0 0 1.1rem;padding:0;">
                    <li><strong>Data Layer (<code>database/</code>):</strong> Normalized <code>patients</code> and <code>appointments</code> tables with primary keys, foreign keys, and CHECK constraints.</li>
                    <li><strong>ML Pipeline (<code>ml/</code>):</strong> Cleans the public Brazil Medical Appointment No-Shows dataset, builds strictly leak-free pre-appointment features, trains and evaluates both models, and saves the best pipeline via <code>joblib</code>.</li>
                    <li><strong>Service Layer (<code>modules/</code>):</strong> Pure, unit-testable CRUD, SQL/Pandas analytics, ML inference, and CSV export functions.</li>
                    <li><strong>Presentation Layer (<code>app.py</code> + <code>modules/ui.py</code>):</strong> Unified Healthcare SaaS design system with responsive grids and interactive Plotly charts.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)
    st.markdown(
        """
        <div class="mt-info-card">
            <h4>Dataset Attribution &amp; Transparency</h4>
            <ul style="margin:0.3rem 0 0 1.1rem;padding:0;">
                <li><strong>ML Training Dataset:</strong> <em>Medical Appointment No Shows</em> (Vitória, ES, Brazil; April–June 2016) published on Kaggle by Joni Hoppen &amp; Aquarela Analytics (<strong>CC BY-NC-SA 4.0</strong>).</li>
                <li><strong>No Real PII:</strong> Patient names and <code>555</code>-series phone contacts in SQLite are fictional.</li>
                <li><strong>Department Mapping:</strong> Because the source dataset records clinic <em>Neighbourhood</em> rather than clinical specialty, departments are mapped solely for operational demonstration and <strong>excluded from ML features</strong>.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if MODEL_METADATA_PATH.exists():
        meta = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
        m = meta.get("metrics", {})
        st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)
        render_kpi_grid(
            [
                {
                    "label": "Selected Model",
                    "value": meta.get("model_name", "N/A").replace(" Classifier", ""),
                    "subtitle": f"{meta.get('total_records', 0):,} total rows",
                    "icon": "cpu",
                    "accent": PALETTE["navy"],
                    "icon_bg": "#EEF2F7",
                },
                {
                    "label": "ROC-AUC",
                    "value": f"{m.get('roc_auc', 0):.3f}",
                    "subtitle": "Primary selection metric",
                    "icon": "activity",
                    "accent": PALETTE["teal"],
                    "icon_bg": PALETTE["teal_soft"],
                },
                {
                    "label": "Recall",
                    "value": f"{m.get('recall', 0) * 100:.1f}%",
                    "subtitle": "No-shows detected",
                    "icon": "check_circle",
                    "accent": PALETTE["cyan"],
                    "icon_bg": PALETTE["cyan_soft"],
                },
                {
                    "label": "Accuracy / F1",
                    "value": f"{m.get('accuracy', 0):.3f} / {m.get('f1_score', 0):.3f}",
                    "subtitle": "Balanced weighting",
                    "icon": "info",
                    "accent": PALETTE["amber"],
                    "icon_bg": PALETTE["amber_soft"],
                },
            ],
            columns=4,
        )

    if EVAL_RESULTS_PATH.exists():
        eval_d = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
        st.caption(
            f"Selection criterion: {eval_d.get('selection_criterion', '')} · "
            f"Last trained: {eval_d.get('trained_at_utc', '')}"
        )
