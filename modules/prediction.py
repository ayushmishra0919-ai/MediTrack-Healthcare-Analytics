"""ML No-Show Prediction: model loading, inference helper + premium Healthcare SaaS UI."""

import json
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import (
    ALL_MODEL_FEATURES,
    DEPARTMENTS,
    EVAL_RESULTS_PATH,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    WEEKDAY_NAMES,
)
from modules.ui import (
    PALETTE,
    render_kpi_grid,
    render_page_header,
    style_plotly_chart,
)
from modules.validators import validate_prediction_input


# ---------------------------------------------------------------------------
# Pure ML inference helpers (preserved unchanged for Pytest & integrity)
# ---------------------------------------------------------------------------

def load_model_bundle(
    model_path: Path = MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
    eval_path: Path = EVAL_RESULTS_PATH,
) -> Optional[Dict[str, Any]]:
    """Load the saved scikit-learn pipeline, metadata, and evaluation report."""
    if not model_path.exists():
        return None
    pipeline = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    eval_results = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
    return {
        "pipeline": pipeline,
        "metadata": metadata,
        "evaluation": eval_results,
    }


def _build_inference_row(payload: Dict[str, Any]) -> pd.DataFrame:
    """Convert raw user inputs into a single-row feature DataFrame matching training schema."""
    lead_days = int(payload["lead_days"])
    prev_appts = int(payload.get("prev_appointments", 0))
    prev_ns = int(payload.get("prev_no_shows", 0))
    prior_rate = (prev_ns / prev_appts) if prev_appts > 0 else 0.0

    row = {
        "age": float(payload["age"]),
        "lead_days": lead_days,
        "scheduled_hour": int(payload.get("scheduled_hour", 9)),
        "prev_appointments": prev_appts,
        "prev_no_shows": prev_ns,
        "prior_no_show_rate": float(prior_rate),
        "sms_received": int(bool(payload.get("sms_received", 0))),
        "scholarship": int(bool(payload.get("scholarship", 0))),
        "hypertension": int(bool(payload.get("hypertension", 0))),
        "diabetes": int(bool(payload.get("diabetes", 0))),
        "alcoholism": int(bool(payload.get("alcoholism", 0))),
        "handicap": int(bool(payload.get("handicap", 0))),
        "is_same_day": 1 if lead_days == 0 else 0,
        "gender": str(payload.get("gender", "Female")),
        "appointment_weekday": str(payload.get("appointment_weekday", "Monday")),
    }
    return pd.DataFrame([row])[ALL_MODEL_FEATURES]


def predict_no_show(
    payload: Dict[str, Any],
    bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Predict no-show probability and class for a single pre-appointment record."""
    valid, error = validate_prediction_input(
        age=payload.get("age"),
        lead_days=payload.get("lead_days"),
        scheduled_hour=payload.get("scheduled_hour", 9),
        prev_appointments=payload.get("prev_appointments", 0),
        prev_no_shows=payload.get("prev_no_shows", 0),
        gender=str(payload.get("gender", "Female")),
        appointment_weekday=str(payload.get("appointment_weekday", "Monday")),
    )
    if not valid:
        raise ValueError(error)

    loaded = bundle or load_model_bundle()
    if loaded is None:
        raise FileNotFoundError(
            "Trained ML model not found. Run `python ml/train_model.py` first."
        )

    pipeline = loaded["pipeline"]
    metadata = loaded.get("metadata", {})
    X_row = _build_inference_row(payload)

    proba = pipeline.predict_proba(X_row)[0]
    attendance_prob = float(max(0.0, min(1.0, proba[0])))
    no_show_prob = float(max(0.0, min(1.0, proba[1])))
    predicted_class = 1 if no_show_prob >= 0.5 else 0

    if no_show_prob >= 0.65:
        risk_band = "High Risk"
    elif no_show_prob >= 0.45:
        risk_band = "Moderate Risk"
    else:
        risk_band = "Low Risk"

    return {
        "predicted_class": predicted_class,
        "predicted_label": "Likely No-Show" if predicted_class == 1 else "Likely to Attend",
        "no_show_probability": round(no_show_prob, 4),
        "attendance_probability": round(attendance_prob, 4),
        "risk_band": risk_band,
        "model_used": metadata.get("model_name", type(pipeline.named_steps.get("model")).__name__),
    }


@st.cache_resource(show_spinner=False)
def _cached_model_bundle() -> Optional[Dict[str, Any]]:
    return load_model_bundle()


def _render_result_card(result: Dict[str, Any], department: str, weekday: str, lead_days: int) -> None:
    """Render a crisp SaaS prediction result card with dual probability bars."""
    ns_pct = result["no_show_probability"] * 100
    att_pct = result["attendance_probability"] * 100
    risk_band = result["risk_band"]

    if risk_band == "High Risk":
        badge_bg, badge_fg, bar_color = PALETTE["rose_soft"], PALETTE["rose"], PALETTE["rose"]
        action = (
            "Send a proactive reminder 48–24 hours ahead, offer easy digital rescheduling, "
            "or confirm attendance via a brief phone call."
        )
    elif risk_band == "Moderate Risk":
        badge_bg, badge_fg, bar_color = PALETTE["amber_soft"], PALETTE["amber"], PALETTE["amber"]
        action = "Include an additional SMS reminder 24 hours before the scheduled appointment."
    else:
        badge_bg, badge_fg, bar_color = PALETTE["teal_soft"], PALETTE["teal_dark"], PALETTE["teal"]
        action = "Standard automated confirmation and reminder workflow is recommended."

    st.markdown(
        f"""
        <div class="mt-pred-card" style="border-top: 3px solid {bar_color};">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.65rem;">
                <span style="font-size:0.78rem;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;color:#64748B;">
                    Estimated Risk Output
                </span>
                <span class="mt-pred-badge" style="background:{badge_bg};color:{badge_fg};">
                    {risk_band}
                </span>
            </div>
            <div style="font-size:1.55rem;font-weight:800;color:#0F2942;letter-spacing:-0.02em;margin-bottom:0.2rem;">
                {result["predicted_label"]}
            </div>
            <div style="font-size:0.8rem;color:#64748B;margin-bottom:0.9rem;">
                {department} · {weekday} · {lead_days} day lead time · Model: <strong>{result["model_used"]}</strong>
            </div>
            <div class="mt-prob-bar-wrap">
                <div class="mt-prob-bar-head">
                    <span>No-Show Probability</span>
                    <span style="color:{bar_color};font-variant-numeric:tabular-nums;">{ns_pct:.1f}%</span>
                </div>
                <div class="mt-prob-track">
                    <div class="mt-prob-fill" style="width:{ns_pct:.1f}%;background:{bar_color};"></div>
                </div>
            </div>
            <div class="mt-prob-bar-wrap">
                <div class="mt-prob-bar-head">
                    <span>Attendance Probability</span>
                    <span style="color:{PALETTE['teal']};font-variant-numeric:tabular-nums;">{att_pct:.1f}%</span>
                </div>
                <div class="mt-prob-track">
                    <div class="mt-prob-fill" style="width:{att_pct:.1f}%;background:{PALETTE['teal']};"></div>
                </div>
            </div>
            <div style="margin-top:0.85rem;padding-top:0.75rem;border-top:1px solid #EDF2F7;font-size:0.82rem;color:#334155;line-height:1.45;">
                <strong>Suggested Scheduling Action:</strong> {action}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    fig_g = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=ns_pct,
            number={"suffix": "%", "font": {"size": 30, "color": PALETTE["navy"]}},
            title={"text": "No-Show Risk Gauge", "font": {"size": 13, "color": PALETTE["slate"]}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": PALETTE["slate_light"]},
                "bar": {"color": bar_color, "thickness": 0.34},
                "bgcolor": "#F8FAFC",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 45], "color": "#CCFBF1"},
                    {"range": [45, 65], "color": "#FEF3C7"},
                    {"range": [65, 100], "color": "#FEE2E2"},
                ],
            },
        )
    )
    fig_g.update_layout(height=230, margin=dict(l=22, r=22, t=44, b=12), paper_bgcolor="#FFFFFF")
    st.plotly_chart(fig_g, use_container_width=True)


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

def render_prediction_page() -> None:
    """Render the redesigned ML No-Show Predictions & Model Evaluation page."""
    render_page_header(
        title="ML Predictions & Risk Estimator",
        subtitle="Estimate appointment no-show risk from pre-appointment inputs and review transparent model metrics.",
    )

    bundle = _cached_model_bundle()
    if bundle is None:
        st.error(
            "Trained ML model file not found at `ml/saved_model/noshow_model.joblib`. "
            "Please run `python ml/train_model.py` to train and save the model."
        )
        return

    metadata = bundle.get("metadata", {})
    eval_data = bundle.get("evaluation", {})
    metrics = metadata.get("metrics", {})
    model_name = metadata.get("model_name", "Saved Classifier")

    render_kpi_grid(
        [
            {
                "label": "Active Production Model",
                "value": model_name.replace(" Classifier", ""),
                "subtitle": f"{metadata.get('train_records', 0):,} training records",
                "icon": "cpu",
                "accent": PALETTE["navy"],
                "icon_bg": "#EEF2F7",
            },
            {
                "label": "Hold-Out ROC-AUC",
                "value": f"{metrics.get('roc_auc', 0):.3f}",
                "subtitle": f"On {metadata.get('test_records', 0):,} test records",
                "icon": "activity",
                "accent": PALETTE["teal"],
                "icon_bg": PALETTE["teal_soft"],
            },
            {
                "label": "No-Show Recall",
                "value": f"{metrics.get('recall', 0) * 100:.1f}%",
                "subtitle": "Balanced class weighting",
                "icon": "check_circle",
                "accent": PALETTE["cyan"],
                "icon_bg": PALETTE["cyan_soft"],
            },
            {
                "label": "Precision / F1-Score",
                "value": f"{metrics.get('precision', 0):.2f} / {metrics.get('f1_score', 0):.2f}",
                "subtitle": "Strictly leak-free features",
                "icon": "alert_circle",
                "accent": PALETTE["amber"],
                "icon_bg": PALETTE["amber_soft"],
            },
        ],
        columns=4,
    )

    tab_pred, tab_eval = st.tabs(["Risk Estimator", "Model Evaluation & Diagnostics"])

    with tab_pred:
        col_form, col_result = st.columns([1.2, 1], gap="large")

        with col_form:
            with st.form("prediction_form"):
                st.markdown("#### Pre-Appointment Details")
                st.caption("Department is stored for scheduling context only — it is excluded from model features.")

                c1, c2 = st.columns(2)
                with c1:
                    age = st.number_input("Patient Age (years)", min_value=0, max_value=120, value=34, step=1)
                    gender = st.selectbox("Gender", options=["Female", "Male", "Other"])
                    department = st.selectbox("Department (Context)", options=DEPARTMENTS)
                    scheduled_hour = st.slider("Booking Hour (0–23)", min_value=0, max_value=23, value=10)
                with c2:
                    appointment_weekday = st.selectbox("Appointment Weekday", options=WEEKDAY_NAMES, index=0)
                    lead_days = st.number_input("Lead Days (Booking → Visit)", min_value=0, max_value=365, value=14, step=1)
                    prev_appointments = st.number_input("Previous Appointments", min_value=0, max_value=200, value=1, step=1)
                    prev_no_shows = st.number_input("Previous No-Shows", min_value=0, max_value=200, value=0, step=1)

                sms_received = st.radio("SMS Reminder Planned / Sent?", options=["Yes", "No"], horizontal=True, index=0)

                st.markdown("**Optional Context Flags**")
                f1, f2, f3 = st.columns(3)
                with f1:
                    scholarship = st.checkbox("Welfare / Scholarship")
                    hypertension = st.checkbox("Hypertension")
                with f2:
                    diabetes = st.checkbox("Diabetes")
                    alcoholism = st.checkbox("Alcoholism")
                with f3:
                    handicap = st.checkbox("Disability")

                predict_btn = st.form_submit_button("Predict No-Show Risk", type="primary", use_container_width=True)

        with col_result:
            if predict_btn:
                payload = {
                    "age": age,
                    "gender": gender,
                    "department": department,
                    "appointment_weekday": appointment_weekday,
                    "lead_days": lead_days,
                    "scheduled_hour": scheduled_hour,
                    "prev_appointments": prev_appointments,
                    "prev_no_shows": prev_no_shows,
                    "sms_received": 1 if sms_received == "Yes" else 0,
                    "scholarship": int(scholarship),
                    "hypertension": int(hypertension),
                    "diabetes": int(diabetes),
                    "alcoholism": int(alcoholism),
                    "handicap": int(handicap),
                }
                try:
                    with st.spinner("Computing risk estimate..."):
                        res = predict_no_show(payload, bundle=bundle)
                    st.session_state["last_prediction"] = (res, department, appointment_weekday, int(lead_days))
                except ValueError as err:
                    st.error(str(err))

            if "last_prediction" in st.session_state:
                res, dep, wd, ld = st.session_state["last_prediction"]
                _render_result_card(res, dep, wd, ld)
            else:
                st.markdown(
                    """
                    <div class="mt-pred-card" style="text-align:center;padding:2.6rem 1.5rem;border-style:dashed;border-color:#CBD5E1;">
                        <div style="font-size:1rem;font-weight:700;color:#0F2942;margin-bottom:0.35rem;">
                            Ready to Estimate Risk
                        </div>
                        <div style="font-size:0.84rem;color:#64748B;line-height:1.45;">
                            Fill in the pre-appointment details on the left and click
                            <strong>Predict No-Show Risk</strong> to generate probabilities and
                            operational recommendations.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.warning(
                "**Operational Disclaimer:** Predictions are statistical risk estimates to support "
                "reminder outreach and scheduling optimization only. They are **not** medical diagnoses "
                "and must **never** be used to deny or restrict healthcare services."
            )

    with tab_eval:
        models_eval = eval_data.get("models", [])
        if not models_eval:
            st.info("No evaluation metrics found.")
            return

        comp_rows = [
            {
                "Model": m["model_name"],
                "Status": "Selected" if m["model_name"] == eval_data.get("selected_model") else "Candidate",
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1-Score": m["f1_score"],
                "ROC-AUC": m["roc_auc"],
            }
            for m in models_eval
        ]
        st.markdown("#### Model Comparison — Stratified 20% Hold-Out Test Set")
        st.caption(
            f"Train: {eval_data.get('train_records', 0):,} · Test: {eval_data.get('test_records', 0):,} · "
            f"Random Seed: `{eval_data.get('random_state', 42)}` · "
            f"Imbalance Strategy: `{eval_data.get('class_imbalance_strategy', 'class_weight=balanced')}`"
        )
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

        c_roc, c_cm = st.columns(2)
        with c_roc:
            fig_roc = go.Figure()
            for m, color in zip(models_eval, [PALETTE["navy"], PALETTE["teal"]]):
                roc = m.get("roc_curve", {})
                fig_roc.add_trace(
                    go.Scatter(
                        x=roc.get("fpr", []),
                        y=roc.get("tpr", []),
                        mode="lines",
                        name=f"{m['model_name'].replace(' Classifier', '')} (AUC={m['roc_auc']:.3f})",
                        line=dict(width=2.5, color=color),
                    )
                )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Baseline (0.500)",
                    line=dict(width=1.5, dash="dash", color="#94A3B8"),
                )
            )
            fig_roc.update_layout(
                title="ROC Curves Comparison",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
            )
            st.plotly_chart(style_plotly_chart(fig_roc, height=375, bottom_margin=92, legend_y=-0.32), use_container_width=True)

        with c_cm:
            selected_eval = next(
                (m for m in models_eval if m["model_name"] == eval_data.get("selected_model")),
                models_eval[0],
            )
            cm = selected_eval["confusion_matrix"]["matrix"]
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Pred: Attend", "Pred: No-Show"],
                y=["Actual: Attend", "Actual: No-Show"],
                color_continuous_scale=["#F0FDFA", "#0D9488", "#0F2942"],
                title=f"Confusion Matrix — {selected_eval['model_name'].replace(' Classifier', '')}",
            )
            fig_cm.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style_plotly_chart(fig_cm, height=375, bottom_margin=64, show_legend=False), use_container_width=True)

        top_feats = selected_eval.get("top_features", [])
        if top_feats:
            feat_df = pd.DataFrame(top_feats).sort_values("score", ascending=True)
            fig_fi = px.bar(
                feat_df,
                x="score",
                y="feature",
                orientation="h",
                title=f"Top Predictive Drivers ({selected_eval['model_name'].replace(' Classifier', '')})",
                color_discrete_sequence=[PALETTE["teal"]],
                labels={"score": top_feats[0]["type"], "feature": ""},
            )
            st.plotly_chart(style_plotly_chart(fig_fi, height=360, bottom_margin=52, show_legend=False), use_container_width=True)

        st.markdown("#### Model Limitations")
        for lim in eval_data.get("limitations", []):
            st.markdown(f"- {lim}")
