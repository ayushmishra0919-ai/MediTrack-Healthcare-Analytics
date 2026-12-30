"""Appointment Management: booking, updating, cancelling, filtering + premium SaaS UI."""

from datetime import date, datetime, time, timedelta
from typing import Optional, Tuple

import pandas as pd
from sqlalchemy import func
import streamlit as st

from config import APPOINTMENT_STATUSES, DEPARTMENTS
from database.db import get_session
from database.models import Appointment, Patient
from modules.patients import get_patient_by_id, list_patient_options
from modules.prediction import load_model_bundle, predict_no_show
from modules.ui import (
    PALETTE,
    render_empty_state,
    render_kpi_grid,
    render_page_header,
)
from modules.validators import validate_appointment_input


# ---------------------------------------------------------------------------
# Pure service / database functions (preserved unchanged for Pytest & integrity)
# ---------------------------------------------------------------------------

def _next_appointment_code(session) -> str:
    """Generate next sequential appointment code (e.g., AP-002401)."""
    max_id = session.query(func.max(Appointment.id)).scalar() or 0
    return f"AP-{max_id + 1:06d}"


def book_appointment(
    patient_id: int,
    department: str,
    appointment_date: date,
    scheduled_date: Optional[datetime] = None,
    sms_received: int = 0,
    status: str = "Scheduled",
    notes: str = "",
    predicted_no_show: Optional[int] = None,
    no_show_probability: Optional[float] = None,
    session_factory=None,
) -> Tuple[bool, str, Optional[dict]]:
    """Validate inputs, verify patient FK exists, and insert a new appointment."""
    sched_dt = scheduled_date or datetime.now().replace(microsecond=0)
    if isinstance(sched_dt, date) and not isinstance(sched_dt, datetime):
        sched_dt = datetime.combine(sched_dt, time(9, 0))

    valid, error = validate_appointment_input(
        patient_id=patient_id,
        department=department,
        scheduled_date=sched_dt,
        appointment_date=appointment_date,
        status=status,
        sms_received=int(sms_received),
    )
    if not valid:
        return False, error, None

    if no_show_probability is not None and not (0.0 <= float(no_show_probability) <= 1.0):
        return False, "No-show probability must be between 0.0 and 1.0.", None

    with get_session(session_factory) as session:
        patient = session.get(Patient, int(patient_id))
        if patient is None:
            return False, f"Invalid patient reference: Patient ID {patient_id} does not exist.", None

        code = _next_appointment_code(session)
        appt = Appointment(
            appointment_code=code,
            patient_id=patient.id,
            department=department,
            scheduled_date=sched_dt,
            appointment_date=appointment_date,
            sms_received=1 if sms_received else 0,
            status=status,
            predicted_no_show=int(predicted_no_show) if predicted_no_show is not None else None,
            no_show_probability=round(float(no_show_probability), 4) if no_show_probability is not None else None,
            notes=(notes or "").strip()[:255],
        )
        session.add(appt)
        session.flush()
        result = {
            "id": appt.id,
            "appointment_code": appt.appointment_code,
            "patient_id": appt.patient_id,
            "patient_code": patient.patient_code,
            "department": appt.department,
            "scheduled_date": appt.scheduled_date,
            "appointment_date": appt.appointment_date,
            "status": appt.status,
            "predicted_no_show": appt.predicted_no_show,
            "no_show_probability": appt.no_show_probability,
        }
    return True, f"Appointment {result['appointment_code']} booked successfully.", result


def get_appointments(
    patient_search: str = "",
    department: str = "All",
    status: str = "All",
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    session_factory=None,
) -> pd.DataFrame:
    """Query appointments joined with patient details using optional filters."""
    with get_session(session_factory) as session:
        query = session.query(Appointment, Patient).join(Patient, Appointment.patient_id == Patient.id)

        if patient_search and patient_search.strip():
            term = patient_search.strip()
            like_term = f"%{term}%"
            if term.isdigit():
                query = query.filter(
                    (Patient.id == int(term))
                    | (Patient.patient_code.ilike(like_term))
                    | (Appointment.appointment_code.ilike(like_term))
                )
            else:
                query = query.filter(
                    (Patient.patient_code.ilike(like_term))
                    | (Patient.name.ilike(like_term))
                    | (Appointment.appointment_code.ilike(like_term))
                )

        if department and department != "All":
            query = query.filter(Appointment.department == department)
        if status and status != "All":
            query = query.filter(Appointment.status == status)
        if start_date is not None:
            query = query.filter(Appointment.appointment_date >= start_date)
        if end_date is not None:
            query = query.filter(Appointment.appointment_date <= end_date)

        rows = query.order_by(Appointment.appointment_date.desc(), Appointment.id.desc()).all()
        if not rows:
            return pd.DataFrame(
                columns=[
                    "id", "appointment_code", "patient_id", "patient_code", "patient_name",
                    "department", "scheduled_date", "appointment_date", "sms_received",
                    "status", "predicted_no_show", "no_show_probability", "notes",
                ]
            )

        data = [
            {
                "id": appt.id,
                "appointment_code": appt.appointment_code,
                "patient_id": appt.patient_id,
                "patient_code": patient.patient_code,
                "patient_name": patient.name,
                "department": appt.department,
                "scheduled_date": appt.scheduled_date,
                "appointment_date": appt.appointment_date,
                "sms_received": appt.sms_received,
                "status": appt.status,
                "predicted_no_show": appt.predicted_no_show,
                "no_show_probability": appt.no_show_probability,
                "notes": appt.notes or "",
            }
            for appt, patient in rows
        ]
    return pd.DataFrame(data)


def update_appointment(
    appointment_id: int,
    department: Optional[str] = None,
    appointment_date: Optional[date] = None,
    status: Optional[str] = None,
    sms_received: Optional[int] = None,
    notes: Optional[str] = None,
    session_factory=None,
) -> Tuple[bool, str]:
    """Update fields on an existing appointment with validation."""
    with get_session(session_factory) as session:
        appt = session.get(Appointment, int(appointment_id))
        if appt is None:
            return False, f"Appointment ID {appointment_id} was not found."

        new_dept = department if department is not None else appt.department
        new_date = appointment_date if appointment_date is not None else appt.appointment_date
        new_status = status if status is not None else appt.status
        new_sms = int(sms_received) if sms_received is not None else appt.sms_received

        valid, error = validate_appointment_input(
            patient_id=appt.patient_id,
            department=new_dept,
            scheduled_date=appt.scheduled_date,
            appointment_date=new_date,
            status=new_status,
            sms_received=new_sms,
        )
        if not valid:
            return False, error

        appt.department = new_dept
        appt.appointment_date = new_date
        appt.status = new_status
        appt.sms_received = new_sms
        if notes is not None:
            appt.notes = notes.strip()[:255]

    return True, f"Appointment ID {appointment_id} updated successfully."


def cancel_appointment(appointment_id: int, session_factory=None) -> Tuple[bool, str]:
    """Cancel an appointment by setting its status to 'Cancelled'."""
    with get_session(session_factory) as session:
        appt = session.get(Appointment, int(appointment_id))
        if appt is None:
            return False, f"Appointment ID {appointment_id} was not found."
        if appt.status == "Cancelled":
            return False, f"Appointment {appt.appointment_code} is already cancelled."
        appt.status = "Cancelled"
        code = appt.appointment_code
    return True, f"Appointment {code} has been cancelled."


def _compute_auto_prediction(
    patient_info: dict, appt_date: date, sched_dt: datetime, sms_received: int
) -> Tuple[Optional[int], Optional[float]]:
    """Run the trained ML model automatically on newly booked appointments if available."""
    bundle = load_model_bundle()
    if bundle is None:
        return None, None
    lead_days = max(0, (appt_date - sched_dt.date()).days)
    payload = {
        "age": int(patient_info["age"]),
        "gender": patient_info["gender"],
        "lead_days": lead_days,
        "scheduled_hour": sched_dt.hour,
        "appointment_weekday": appt_date.strftime("%A"),
        "sms_received": int(sms_received),
        "scholarship": int(patient_info.get("scholarship", 0)),
        "hypertension": int(patient_info.get("hypertension", 0)),
        "diabetes": int(patient_info.get("diabetes", 0)),
        "alcoholism": int(patient_info.get("alcoholism", 0)),
        "handicap": int(patient_info.get("handicap", 0)),
        "prev_appointments": int(patient_info.get("total_appointments", 0)),
        "prev_no_shows": int(patient_info.get("no_show_count", 0)),
    }
    res = predict_no_show(payload, bundle=bundle)
    return int(res["predicted_class"]), float(res["no_show_probability"])


_STATUS_BADGE_MAP = {
    "Completed": "● Completed",
    "Scheduled": "◷ Scheduled",
    "No-Show": "▲ No-Show",
    "Cancelled": "○ Cancelled",
}


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

def render_appointments_page() -> None:
    """Render the redesigned Appointment Management workspace."""
    render_page_header(
        title="Appointment Management",
        subtitle="Track hospital scheduling, apply multi-field filters, book visits, and score no-show risk automatically.",
    )

    all_appts = get_appointments()
    counts = all_appts["status"].value_counts() if not all_appts.empty else {}
    render_kpi_grid(
        [
            {
                "label": "Total Appointments",
                "value": f"{len(all_appts):,}",
                "subtitle": "All records in SQLite",
                "icon": "calendar",
                "accent": PALETTE["navy"],
                "icon_bg": "#EEF2F7",
            },
            {
                "label": "Upcoming Scheduled",
                "value": f"{int(counts.get('Scheduled', 0)):,}",
                "subtitle": "Awaiting visit date",
                "icon": "clock",
                "accent": PALETTE["cyan"],
                "icon_bg": PALETTE["cyan_soft"],
            },
            {
                "label": "Completed Visits",
                "value": f"{int(counts.get('Completed', 0)):,}",
                "subtitle": "Patient attended",
                "icon": "check_circle",
                "accent": PALETTE["teal"],
                "icon_bg": PALETTE["teal_soft"],
            },
            {
                "label": "No-Show / Cancelled",
                "value": f"{int(counts.get('No-Show', 0) + counts.get('Cancelled', 0)):,}",
                "subtitle": f"{int(counts.get('No-Show', 0)):,} no-shows · {int(counts.get('Cancelled', 0)):,} cancelled",
                "icon": "alert_circle",
                "accent": PALETTE["rose"],
                "icon_bg": PALETTE["rose_soft"],
            },
        ],
        columns=4,
    )

    tab_view, tab_book, tab_update = st.tabs(["Appointments List", "Book Appointment", "Update / Cancel"])

    with tab_view:
        with st.expander("Search & Filters", expanded=True):
            f1, f2, f3, f4 = st.columns([2, 1.3, 1.2, 1.1])
            with f1:
                p_search = st.text_input(
                    "Patient ID / Code / Name",
                    placeholder="e.g., PT-00001 or 12",
                    key="appt_search",
                )
            with f2:
                dept_filter = st.selectbox("Department", options=["All"] + DEPARTMENTS, key="appt_dept_filter")
            with f3:
                status_filter = st.selectbox("Status", options=["All"] + APPOINTMENT_STATUSES, key="appt_status_filter")
            with f4:
                use_dates = st.checkbox("Date Range", value=False, key="appt_use_dates")

            start_d, end_d = None, None
            if use_dates:
                dc1, dc2 = st.columns(2)
                with dc1:
                    start_d = st.date_input("From date", value=date.today() - timedelta(days=30), key="appt_from")
                with dc2:
                    end_d = st.date_input("To date", value=date.today() + timedelta(days=30), key="appt_to")

        df = get_appointments(
            patient_search=p_search,
            department=dept_filter,
            status=status_filter,
            start_date=start_d,
            end_date=end_d,
        )
        st.caption(f"Showing **{len(df):,}** matching appointment(s).")

        if df.empty:
            render_empty_state(
                "No appointments match these filters",
                "Clear your search or expand the Department, Status, or Date Range filter.",
            )
        else:
            disp = df.copy()
            disp["scheduled_date"] = pd.to_datetime(disp["scheduled_date"]).dt.strftime("%Y-%m-%d %H:%M")
            disp["status_display"] = disp["status"].map(_STATUS_BADGE_MAP).fillna(disp["status"])
            disp["no_show_pct"] = disp["no_show_probability"].apply(lambda x: round(float(x) * 100, 1) if pd.notna(x) else None)
            disp["predicted_no_show"] = disp["predicted_no_show"].map({0: "Low Risk", 1: "Higher Risk"}).fillna("—")
            disp["sms_received"] = disp["sms_received"].map({1: "Sent", 0: "No"})

            st.dataframe(
                disp[
                    [
                        "appointment_code", "patient_code", "patient_name", "department",
                        "appointment_date", "scheduled_date", "status_display", "sms_received",
                        "predicted_no_show", "no_show_pct",
                    ]
                ].rename(
                    columns={
                        "appointment_code": "Appt Code",
                        "patient_code": "Patient ID",
                        "patient_name": "Patient Name",
                        "department": "Department",
                        "appointment_date": "Appt Date",
                        "scheduled_date": "Booked On",
                        "status_display": "Status",
                        "sms_received": "SMS",
                        "predicted_no_show": "ML Risk",
                        "no_show_pct": "No-Show %",
                    }
                ),
                use_container_width=True,
                hide_index=True,
                height=440,
                column_config={
                    "No-Show %": st.column_config.ProgressColumn(
                        "No-Show %", min_value=0, max_value=100, format="%.1f%%"
                    ),
                },
            )

    with tab_book:
        options = list_patient_options()
        if not options:
            render_empty_state("No registered patients", "Add a patient on the Patients page before booking.")
            return

        st.markdown("#### Schedule a New Appointment")
        with st.form("book_appt_form"):
            c1, c2 = st.columns(2)
            with c1:
                selected_lbl = st.selectbox("Select Patient *", options=[lbl for _, lbl in options])
            with c2:
                dept = st.selectbox("Department *", options=DEPARTMENTS)

            c3, c4, c5 = st.columns(3)
            with c3:
                sched_d = st.date_input("Booking Date *", value=date.today())
            with c4:
                appt_d = st.date_input("Appointment Date *", value=date.today() + timedelta(days=5))
            with c5:
                sms_flag = st.selectbox("SMS Reminder", options=["No", "Yes"], index=1)

            c6, c7 = st.columns([1, 2])
            with c6:
                status = st.selectbox("Initial Status", options=APPOINTMENT_STATUSES, index=0)
            with c7:
                notes = st.text_input("Operational Notes (optional)", placeholder="e.g., Morning follow-up slot")

            auto_score = st.checkbox("Auto-score ML no-show risk upon booking", value=True)
            submit = st.form_submit_button("Book Appointment", type="primary")

            if submit:
                pid = next(p for p, lbl in options if lbl == selected_lbl)
                sched_dt = datetime.combine(sched_d, datetime.now().time().replace(microsecond=0))
                sms_int = 1 if sms_flag == "Yes" else 0
                pred_cls, pred_prob = None, None
                if auto_score:
                    p_info = get_patient_by_id(pid)
                    if p_info is not None:
                        pred_cls, pred_prob = _compute_auto_prediction(p_info, appt_d, sched_dt, sms_int)

                ok, msg, res = book_appointment(
                    patient_id=pid,
                    department=dept,
                    appointment_date=appt_d,
                    scheduled_date=sched_dt,
                    sms_received=sms_int,
                    status=status,
                    notes=notes,
                    predicted_no_show=pred_cls,
                    no_show_probability=pred_prob,
                )
                if ok and res is not None:
                    extra = (
                        f" Estimated no-show probability: **{res['no_show_probability'] * 100:.1f}%**."
                        if res["no_show_probability"] is not None
                        else ""
                    )
                    st.success(msg + extra)
                    st.rerun()
                else:
                    st.error(msg)

    with tab_update:
        if all_appts.empty:
            render_empty_state("No appointments found", "Book an appointment first to update or cancel.")
            return

        recent_df = all_appts.head(500)
        appt_labels = [
            f"{row.appointment_code}  |  {row.patient_code} ({row.patient_name})  |  {row.department}  |  {row.appointment_date} [{row.status}]"
            for row in recent_df.itertuples()
        ]
        sel_label = st.selectbox("Select appointment (latest 500 shown)", options=appt_labels)
        sel_row = recent_df.iloc[appt_labels.index(sel_label)]

        with st.form("update_appt_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                u_dept = st.selectbox(
                    "Department",
                    options=DEPARTMENTS,
                    index=DEPARTMENTS.index(sel_row["department"]) if sel_row["department"] in DEPARTMENTS else 0,
                )
            with c2:
                u_date = st.date_input("Appointment Date", value=sel_row["appointment_date"])
            with c3:
                u_status = st.selectbox(
                    "Status",
                    options=APPOINTMENT_STATUSES,
                    index=APPOINTMENT_STATUSES.index(sel_row["status"]) if sel_row["status"] in APPOINTMENT_STATUSES else 0,
                )

            c4, c5 = st.columns([1, 2])
            with c4:
                u_sms = st.checkbox("SMS Reminder Sent", value=bool(sel_row["sms_received"]))
            with c5:
                u_notes = st.text_input("Notes", value=str(sel_row["notes"]))

            b1, b2 = st.columns(2)
            with b1:
                save_clicked = st.form_submit_button("Update Appointment", type="primary", use_container_width=True)
            with b2:
                cancel_clicked = st.form_submit_button("Cancel Appointment", type="secondary", use_container_width=True)

            if save_clicked:
                ok, msg = update_appointment(
                    appointment_id=int(sel_row["id"]),
                    department=u_dept,
                    appointment_date=u_date,
                    status=u_status,
                    sms_received=int(u_sms),
                    notes=u_notes,
                )
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

            if cancel_clicked:
                ok, msg = cancel_appointment(int(sel_row["id"]))
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)
