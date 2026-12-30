"""Patient Management: CRUD service functions + premium Healthcare SaaS UI."""

from datetime import date
from typing import List, Optional, Tuple

import pandas as pd
from sqlalchemy import func, or_
import streamlit as st

from config import GENDERS
from database.db import get_session
from database.models import Appointment, Patient
from modules.ui import (
    PALETTE,
    render_empty_state,
    render_kpi_grid,
    render_page_header,
)
from modules.validators import validate_patient_input


# ---------------------------------------------------------------------------
# Pure service / database functions (preserved unchanged for Pytest & integrity)
# ---------------------------------------------------------------------------

def _next_patient_code(session) -> str:
    """Generate the next sequential patient code (e.g., PT-00801)."""
    max_id = session.query(func.max(Patient.id)).scalar() or 0
    return f"PT-{max_id + 1:05d}"


def add_patient(
    name: str,
    age: int,
    gender: str,
    contact: str,
    registration_date: Optional[date] = None,
    neighbourhood: str = "Central Clinic",
    scholarship: int = 0,
    hypertension: int = 0,
    diabetes: int = 0,
    alcoholism: int = 0,
    handicap: int = 0,
    session_factory=None,
) -> Tuple[bool, str, Optional[dict]]:
    """Validate and insert a new patient record."""
    reg_date = registration_date or date.today()
    valid, error = validate_patient_input(name, age, gender, contact, reg_date)
    if not valid:
        return False, error, None

    with get_session(session_factory) as session:
        code = _next_patient_code(session)
        patient = Patient(
            patient_code=code,
            name=name.strip(),
            age=int(age),
            gender=gender,
            contact=contact.strip(),
            neighbourhood=(neighbourhood or "Central Clinic").strip()[:80],
            scholarship=1 if scholarship else 0,
            hypertension=1 if hypertension else 0,
            diabetes=1 if diabetes else 0,
            alcoholism=1 if alcoholism else 0,
            handicap=1 if handicap else 0,
            registration_date=reg_date,
        )
        session.add(patient)
        session.flush()
        result = {
            "id": patient.id,
            "patient_code": patient.patient_code,
            "name": patient.name,
            "age": patient.age,
            "gender": patient.gender,
            "contact": patient.contact,
            "registration_date": patient.registration_date,
        }
    return True, f"Patient {result['patient_code']} ({result['name']}) added successfully.", result


def get_patients(search_query: str = "", session_factory=None) -> pd.DataFrame:
    """Return patients matching an optional search query (name, code, contact, or ID)."""
    with get_session(session_factory) as session:
        query = session.query(Patient)
        if search_query and search_query.strip():
            term = search_query.strip()
            like_term = f"%{term}%"
            filters = [
                Patient.name.ilike(like_term),
                Patient.patient_code.ilike(like_term),
                Patient.contact.ilike(like_term),
                Patient.neighbourhood.ilike(like_term),
            ]
            if term.isdigit():
                filters.append(Patient.id == int(term))
            query = query.filter(or_(*filters))

        rows = query.order_by(Patient.id.desc()).all()
        if not rows:
            return pd.DataFrame(
                columns=[
                    "id", "patient_code", "name", "age", "gender", "contact",
                    "neighbourhood", "scholarship", "hypertension", "diabetes",
                    "alcoholism", "handicap", "registration_date",
                ]
            )

        data = [
            {
                "id": p.id,
                "patient_code": p.patient_code,
                "name": p.name,
                "age": p.age,
                "gender": p.gender,
                "contact": p.contact,
                "neighbourhood": p.neighbourhood or "",
                "scholarship": p.scholarship,
                "hypertension": p.hypertension,
                "diabetes": p.diabetes,
                "alcoholism": p.alcoholism,
                "handicap": p.handicap,
                "registration_date": p.registration_date,
            }
            for p in rows
        ]
    return pd.DataFrame(data)


def get_patient_by_id(patient_id: int, session_factory=None) -> Optional[dict]:
    """Fetch a single patient dictionary by primary key ID."""
    with get_session(session_factory) as session:
        patient = session.get(Patient, int(patient_id))
        if patient is None:
            return None
        appt_count = session.query(func.count(Appointment.id)).filter(Appointment.patient_id == patient.id).scalar() or 0
        no_show_count = (
            session.query(func.count(Appointment.id))
            .filter(Appointment.patient_id == patient.id, Appointment.status == "No-Show")
            .scalar()
            or 0
        )
        return {
            "id": patient.id,
            "patient_code": patient.patient_code,
            "name": patient.name,
            "age": patient.age,
            "gender": patient.gender,
            "contact": patient.contact,
            "neighbourhood": patient.neighbourhood or "Central Clinic",
            "scholarship": patient.scholarship,
            "hypertension": patient.hypertension,
            "diabetes": patient.diabetes,
            "alcoholism": patient.alcoholism,
            "handicap": patient.handicap,
            "registration_date": patient.registration_date,
            "total_appointments": int(appt_count),
            "no_show_count": int(no_show_count),
        }


def update_patient(
    patient_id: int,
    name: str,
    age: int,
    gender: str,
    contact: str,
    neighbourhood: Optional[str] = None,
    scholarship: Optional[int] = None,
    hypertension: Optional[int] = None,
    diabetes: Optional[int] = None,
    alcoholism: Optional[int] = None,
    handicap: Optional[int] = None,
    session_factory=None,
) -> Tuple[bool, str]:
    """Validate and update an existing patient's record."""
    valid, error = validate_patient_input(name, age, gender, contact)
    if not valid:
        return False, error

    with get_session(session_factory) as session:
        patient = session.get(Patient, int(patient_id))
        if patient is None:
            return False, f"Patient with ID {patient_id} was not found."

        patient.name = name.strip()
        patient.age = int(age)
        patient.gender = gender
        patient.contact = contact.strip()
        if neighbourhood is not None:
            patient.neighbourhood = neighbourhood.strip()[:80]
        if scholarship is not None:
            patient.scholarship = 1 if scholarship else 0
        if hypertension is not None:
            patient.hypertension = 1 if hypertension else 0
        if diabetes is not None:
            patient.diabetes = 1 if diabetes else 0
        if alcoholism is not None:
            patient.alcoholism = 1 if alcoholism else 0
        if handicap is not None:
            patient.handicap = 1 if handicap else 0

    return True, f"Patient ID {patient_id} updated successfully."


def delete_patient(patient_id: int, session_factory=None) -> Tuple[bool, str]:
    """Delete a patient (and cascade-delete their linked appointments)."""
    with get_session(session_factory) as session:
        patient = session.get(Patient, int(patient_id))
        if patient is None:
            return False, f"Patient with ID {patient_id} was not found."
        code = patient.patient_code
        name = patient.name
        session.delete(patient)
    return True, f"Patient {code} ({name}) and linked appointments deleted."


def list_patient_options(session_factory=None) -> List[Tuple[int, str]]:
    """Return sorted (id, display_label) tuples for dropdown selectors."""
    with get_session(session_factory) as session:
        rows = session.query(Patient.id, Patient.patient_code, Patient.name).order_by(Patient.name.asc()).all()
        return [(r.id, f"{r.patient_code} — {r.name} (ID: {r.id})") for r in rows]


# ---------------------------------------------------------------------------
# Modal confirmation dialog for safe deletion
# ---------------------------------------------------------------------------

@st.dialog("Confirm Patient Deletion")
def _confirm_delete_dialog(patient: dict) -> None:
    st.warning(
        f"You are about to permanently delete **{patient['patient_code']} — {patient['name']}** "
        f"and all **{patient['total_appointments']}** associated appointment record(s)."
    )
    st.caption("This action cannot be undone.")
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Cancel", use_container_width=True):
            st.rerun()
    with c2:
        if st.button("Confirm Delete", type="primary", use_container_width=True):
            ok, msg = delete_patient(int(patient["id"]))
            if ok:
                st.toast(msg, icon="✓")
                st.rerun()
            else:
                st.error(msg)


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------

def render_patients_page() -> None:
    """Render the redesigned Patient Management workspace."""
    render_page_header(
        title="Patient Management",
        subtitle="Search registered profiles, add new patients, and manage records safely.",
    )

    all_patients = get_patients("")
    total_cnt = len(all_patients)
    avg_age = float(all_patients["age"].mean()) if total_cnt > 0 else 0.0
    female_cnt = int((all_patients["gender"] == "Female").sum()) if total_cnt > 0 else 0
    male_cnt = int((all_patients["gender"] == "Male").sum()) if total_cnt > 0 else 0

    render_kpi_grid(
        [
            {
                "label": "Total Registered Patients",
                "value": f"{total_cnt:,}",
                "subtitle": "Active records in SQLite",
                "icon": "patients",
                "accent": PALETTE["navy"],
                "icon_bg": "#EEF2F7",
            },
            {
                "label": "Average Patient Age",
                "value": f"{avg_age:.1f} yrs",
                "subtitle": "Across registered cohort",
                "icon": "activity",
                "accent": PALETTE["cyan"],
                "icon_bg": PALETTE["cyan_soft"],
            },
            {
                "label": "Gender Split (F / M)",
                "value": f"{female_cnt} / {male_cnt}",
                "subtitle": "Female vs male profiles",
                "icon": "check_circle",
                "accent": PALETTE["teal"],
                "icon_bg": PALETTE["teal_soft"],
            },
        ],
        columns=3,
    )

    tab_view, tab_add, tab_manage = st.tabs(["Patient Directory", "Add Patient", "Edit / Delete Record"])

    with tab_view:
        col_search, col_badge = st.columns([3.4, 1], vertical_alignment="bottom")
        with col_search:
            search_query = st.text_input(
                "Search patients",
                placeholder="Search by Name, Patient ID (e.g., PT-00001), DB ID, Contact, or Clinic...",
                key="patient_search_input",
            )
        df = get_patients(search_query) if search_query.strip() else all_patients
        with col_badge:
            st.metric("Results Shown", f"{len(df):,}")

        if df.empty:
            render_empty_state(
                "No matching patients",
                "Try clearing your search term or add a new patient in the Add Patient tab.",
            )
        else:
            display_df = df[
                [
                    "patient_code", "name", "age", "gender",
                    "contact", "neighbourhood", "registration_date",
                ]
            ].rename(
                columns={
                    "patient_code": "Patient ID",
                    "name": "Full Name",
                    "age": "Age",
                    "gender": "Gender",
                    "contact": "Contact (Fictional)",
                    "neighbourhood": "Clinic / Area",
                    "registration_date": "Registered",
                }
            )
            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True,
                height=440,
                column_config={
                    "Age": st.column_config.NumberColumn("Age", format="%d yrs"),
                    "Registered": st.column_config.DateColumn("Registered", format="YYYY-MM-DD"),
                },
            )

    with tab_add:
        st.markdown("#### Register a New Patient")
        st.caption("All contact fields use fictional demo details. Required fields are marked with *.")
        with st.form("add_patient_form", clear_on_submit=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                name = st.text_input("Full Name *", placeholder="e.g., Riya Sharma")
            with c2:
                age = st.number_input("Age (years) *", min_value=0, max_value=120, value=32, step=1)
            with c3:
                gender = st.selectbox("Gender *", options=GENDERS)

            c4, c5, c6 = st.columns(3)
            with c4:
                contact = st.text_input("Contact (Phone or Email) *", placeholder="+1-555-019-2834")
            with c5:
                neighbourhood = st.text_input("Clinic / Neighbourhood", value="Central Clinic")
            with c6:
                reg_date = st.date_input("Registration Date *", value=date.today(), max_value=date.today())

            st.markdown("**Optional Pre-Appointment Profile Flags**")
            f1, f2, f3, f4, f5 = st.columns(5)
            with f1:
                scholarship = st.checkbox("Welfare / Scholarship")
            with f2:
                hypertension = st.checkbox("Hypertension")
            with f3:
                diabetes = st.checkbox("Diabetes")
            with f4:
                alcoholism = st.checkbox("Alcoholism")
            with f5:
                handicap = st.checkbox("Disability")

            submitted = st.form_submit_button("Add Patient", type="primary")
            if submitted:
                ok, msg, _ = add_patient(
                    name=name,
                    age=int(age),
                    gender=gender,
                    contact=contact,
                    registration_date=reg_date,
                    neighbourhood=neighbourhood,
                    scholarship=int(scholarship),
                    hypertension=int(hypertension),
                    diabetes=int(diabetes),
                    alcoholism=int(alcoholism),
                    handicap=int(handicap),
                )
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    with tab_manage:
        options = list_patient_options()
        if not options:
            render_empty_state("No patients available", "Add a patient first before editing or deleting records.")
            return

        selected_label = st.selectbox(
            "Select patient to edit or delete",
            options=[lbl for _, lbl in options],
            key="manage_patient_select",
        )
        selected_id = next(pid for pid, lbl in options if lbl == selected_label)
        patient = get_patient_by_id(selected_id)
        if patient is None:
            st.error("Selected patient could not be loaded.")
            return

        st.markdown(
            f'<div class="mt-info-card" style="margin-bottom:0.85rem;padding:0.8rem 1rem;">'
            f'<strong>{patient["patient_code"]}</strong> · {patient["name"]} · '
            f'Total Appointments: <strong>{patient["total_appointments"]}</strong> · '
            f'Historical No-Shows: <strong>{patient["no_show_count"]}</strong>'
            f'</div>',
            unsafe_allow_html=True,
        )

        with st.form("update_patient_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                u_name = st.text_input("Full Name *", value=patient["name"])
            with c2:
                u_age = st.number_input("Age *", min_value=0, max_value=120, value=int(patient["age"]), step=1)
            with c3:
                g_idx = GENDERS.index(patient["gender"]) if patient["gender"] in GENDERS else 0
                u_gender = st.selectbox("Gender *", options=GENDERS, index=g_idx)

            c4, c5 = st.columns(2)
            with c4:
                u_contact = st.text_input("Contact *", value=patient["contact"])
            with c5:
                u_neighbourhood = st.text_input("Clinic / Neighbourhood", value=patient["neighbourhood"])

            f1, f2, f3, f4, f5 = st.columns(5)
            with f1:
                u_scholarship = st.checkbox("Welfare / Scholarship", value=bool(patient["scholarship"]))
            with f2:
                u_hypertension = st.checkbox("Hypertension", value=bool(patient["hypertension"]))
            with f3:
                u_diabetes = st.checkbox("Diabetes", value=bool(patient["diabetes"]))
            with f4:
                u_alcoholism = st.checkbox("Alcoholism", value=bool(patient["alcoholism"]))
            with f5:
                u_handicap = st.checkbox("Disability", value=bool(patient["handicap"]))

            save_btn = st.form_submit_button("Save Changes", type="primary")
            if save_btn:
                ok, msg = update_patient(
                    patient_id=selected_id,
                    name=u_name,
                    age=int(u_age),
                    gender=u_gender,
                    contact=u_contact,
                    neighbourhood=u_neighbourhood,
                    scholarship=int(u_scholarship),
                    hypertension=int(u_hypertension),
                    diabetes=int(u_diabetes),
                    alcoholism=int(u_alcoholism),
                    handicap=int(u_handicap),
                )
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        c_warn, c_btn = st.columns([3, 1], vertical_alignment="center")
        with c_warn:
            st.caption(
                f"Need to remove **{patient['patient_code']}**? Deleting a patient removes all linked appointments."
            )
        with c_btn:
            if st.button("Delete Patient", type="secondary", use_container_width=True):
                _confirm_delete_dialog(patient)
