"""Shared input validation helpers for MediTrack."""

from datetime import date, datetime
import re
from typing import Optional, Tuple

from config import APPOINTMENT_STATUSES, DEPARTMENTS, GENDERS

_PHONE_OR_EMAIL_RE = re.compile(
    r"^(?:\+?[\d\s\-()]{7,20}|[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})$"
)


def validate_patient_input(
    name: str,
    age: object,
    gender: str,
    contact: str,
    registration_date: Optional[date] = None,
) -> Tuple[bool, str]:
    """Validate patient form inputs. Returns (is_valid, error_message)."""
    if not name or not str(name).strip():
        return False, "Patient name is required."
    if len(str(name).strip()) < 2:
        return False, "Patient name must be at least 2 characters."
    if len(str(name).strip()) > 120:
        return False, "Patient name must be 120 characters or fewer."

    try:
        age_int = int(age)  # type: ignore[arg-type]
        if float(age) != age_int:  # type: ignore[arg-type]
            return False, "Age must be a whole number."
    except (TypeError, ValueError):
        return False, "Age must be a valid integer."

    if age_int < 0 or age_int > 120:
        return False, "Age must be between 0 and 120."

    if gender not in GENDERS:
        return False, f"Gender must be one of: {', '.join(GENDERS)}."

    if not contact or not str(contact).strip():
        return False, "Contact information is required."
    if not _PHONE_OR_EMAIL_RE.match(str(contact).strip()):
        return False, "Contact must be a valid phone number (7-20 digits/symbols) or email address."

    if registration_date is not None:
        if not isinstance(registration_date, date):
            return False, "Registration date must be a valid date."
        if registration_date > date.today():
            return False, "Registration date cannot be in the future."

    return True, ""


def validate_appointment_input(
    patient_id: object,
    department: str,
    scheduled_date: object,
    appointment_date: object,
    status: str = "Scheduled",
    sms_received: int = 0,
) -> Tuple[bool, str]:
    """Validate appointment booking/update inputs. Returns (is_valid, error_message)."""
    try:
        pid = int(patient_id)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return False, "A valid patient must be selected."
    if pid <= 0:
        return False, "Patient ID must be a positive integer."

    if not department or department not in DEPARTMENTS:
        return False, f"Department must be one of: {', '.join(DEPARTMENTS)}."

    if isinstance(scheduled_date, datetime):
        sched_d = scheduled_date.date()
    elif isinstance(scheduled_date, date):
        sched_d = scheduled_date
    else:
        return False, "Scheduled date must be a valid date or datetime."

    if isinstance(appointment_date, datetime):
        appt_d = appointment_date.date()
    elif isinstance(appointment_date, date):
        appt_d = appointment_date
    else:
        return False, "Appointment date must be a valid date."

    if appt_d < sched_d:
        return False, "Appointment date cannot be earlier than the scheduled date."

    if status not in APPOINTMENT_STATUSES:
        return False, f"Status must be one of: {', '.join(APPOINTMENT_STATUSES)}."

    if sms_received not in (0, 1):
        return False, "SMS reminder flag must be 0 or 1."

    return True, ""


def validate_prediction_input(
    age: object,
    lead_days: object,
    scheduled_hour: object,
    prev_appointments: object,
    prev_no_shows: object,
    gender: str,
    appointment_weekday: str,
) -> Tuple[bool, str]:
    """Validate user inputs on the ML No-Show Prediction page."""
    try:
        age_v = float(age)  # type: ignore[arg-type]
        if age_v < 0 or age_v > 120:
            return False, "Age must be between 0 and 120."
    except (TypeError, ValueError):
        return False, "Age must be a number."

    try:
        lead_v = int(lead_days)  # type: ignore[arg-type]
        if lead_v < 0 or lead_v > 365:
            return False, "Days between booking and appointment must be between 0 and 365."
    except (TypeError, ValueError):
        return False, "Lead days must be an integer."

    try:
        hour_v = int(scheduled_hour)  # type: ignore[arg-type]
        if hour_v < 0 or hour_v > 23:
            return False, "Scheduled hour must be between 0 and 23."
    except (TypeError, ValueError):
        return False, "Scheduled hour must be an integer."

    try:
        prev_a = int(prev_appointments)  # type: ignore[arg-type]
        prev_n = int(prev_no_shows)  # type: ignore[arg-type]
        if prev_a < 0 or prev_n < 0:
            return False, "Previous appointment counts cannot be negative."
        if prev_n > prev_a:
            return False, "Previous no-shows cannot exceed previous appointments."
    except (TypeError, ValueError):
        return False, "Previous appointment counts must be integers."

    if gender not in ("Female", "Male", "Other"):
        return False, "Gender must be Female, Male, or Other."

    valid_days = {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"}
    if appointment_weekday not in valid_days:
        return False, "Please select a valid weekday."

    return True, ""
