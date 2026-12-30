"""Tests for Appointment booking, validation, updates, cancellation, and filters."""

from datetime import date, datetime

from modules.appointments import (
    book_appointment,
    cancel_appointment,
    get_appointments,
    update_appointment,
)


def test_book_and_filter_appointments(temp_db, sample_patient):
    _, factory = temp_db
    ok, msg, appt = book_appointment(
        patient_id=sample_patient["id"],
        department="Cardiology",
        scheduled_date=datetime(2026, 2, 1, 9, 0),
        appointment_date=date(2026, 2, 10),
        sms_received=1,
        status="Scheduled",
        predicted_no_show=0,
        no_show_probability=0.22,
        session_factory=factory,
    )
    assert ok is True
    assert appt is not None
    assert "AP-" in msg

    df_dept = get_appointments(department="Cardiology", session_factory=factory)
    assert len(df_dept) == 1
    assert df_dept.iloc[0]["no_show_probability"] == 0.22

    df_other = get_appointments(department="Dermatology", session_factory=factory)
    assert df_other.empty

    df_pid = get_appointments(patient_search=sample_patient["patient_code"], session_factory=factory)
    assert len(df_pid) == 1

    df_dates = get_appointments(
        start_date=date(2026, 2, 1),
        end_date=date(2026, 2, 15),
        session_factory=factory,
    )
    assert len(df_dates) == 1


def test_invalid_patient_id_rejected(temp_db):
    _, factory = temp_db
    ok, err, appt = book_appointment(
        patient_id=99999,
        department="General Medicine",
        scheduled_date=datetime(2026, 2, 1, 10, 0),
        appointment_date=date(2026, 2, 5),
        session_factory=factory,
    )
    assert ok is False
    assert appt is None
    assert "patient" in err.lower()


def test_invalid_appointment_date_rejected(temp_db, sample_patient):
    _, factory = temp_db
    ok, err, _ = book_appointment(
        patient_id=sample_patient["id"],
        department="ENT",
        scheduled_date=datetime(2026, 3, 10, 10, 0),
        appointment_date=date(2026, 3, 5),  # Earlier than scheduled date!
        session_factory=factory,
    )
    assert ok is False
    assert "earlier" in err.lower()


def test_update_and_cancel_appointment(temp_db, sample_patient):
    _, factory = temp_db
    ok, _, appt = book_appointment(
        patient_id=sample_patient["id"],
        department="Orthopedics",
        scheduled_date=datetime(2026, 2, 1, 8, 30),
        appointment_date=date(2026, 2, 8),
        session_factory=factory,
    )
    assert ok and appt is not None

    ok_u, _ = update_appointment(
        appointment_id=appt["id"],
        department="Neurology",
        status="Completed",
        sms_received=1,
        session_factory=factory,
    )
    assert ok_u is True
    df_u = get_appointments(status="Completed", session_factory=factory)
    assert len(df_u) == 1
    assert df_u.iloc[0]["department"] == "Neurology"

    ok_c, _ = cancel_appointment(appt["id"], session_factory=factory)
    assert ok_c is True
    df_c = get_appointments(status="Cancelled", session_factory=factory)
    assert len(df_c) == 1

    # Cancelling an already cancelled appointment fails gracefully
    ok_c2, _ = cancel_appointment(appt["id"], session_factory=factory)
    assert ok_c2 is False
