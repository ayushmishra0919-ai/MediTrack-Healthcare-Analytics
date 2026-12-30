"""Tests for preprocessing, leak-free features, model loading, and predictions."""

import pandas as pd
import pytest

from config import ALL_MODEL_FEATURES, MODEL_PATH
from ml.preprocessing import build_feature_matrix, clean_raw_dataset
from modules.prediction import load_model_bundle, predict_no_show


def test_preprocessing_cleans_invalid_rows_and_prevents_same_day_leakage():
    raw = pd.DataFrame(
        [
            # Valid rows for same patient across 2 days + same-day duplicate day
            {
                "PatientId": 1001,
                "AppointmentID": 1,
                "Gender": "F",
                "ScheduledDay": "2016-05-01T08:00:00Z",
                "AppointmentDay": "2016-05-05T00:00:00Z",
                "Age": 30,
                "Neighbourhood": "JARDIM DA PENHA",
                "Scholarship": 0,
                "Hipertension": 0,
                "Diabetes": 0,
                "Alcoholism": 0,
                "Handcap": 0,
                "SMS_received": 1,
                "No-show": "Yes",
            },
            {
                # Same patient, SAME appointment day -> must NOT see row 1's no_show!
                "PatientId": 1001,
                "AppointmentID": 2,
                "Gender": "F",
                "ScheduledDay": "2016-05-02T10:00:00Z",
                "AppointmentDay": "2016-05-05T00:00:00Z",
                "Age": 30,
                "Neighbourhood": "JARDIM DA PENHA",
                "Scholarship": 0,
                "Hipertension": 0,
                "Diabetes": 0,
                "Alcoholism": 0,
                "Handcap": 0,
                "SMS_received": 0,
                "No-show": "No",
            },
            {
                # Same patient, LATER appointment day -> MUST see 1 prior appt & 1 prior no-show
                "PatientId": 1001,
                "AppointmentID": 3,
                "Gender": "F",
                "ScheduledDay": "2016-05-06T09:00:00Z",
                "AppointmentDay": "2016-05-10T00:00:00Z",
                "Age": 30,
                "Neighbourhood": "JARDIM DA PENHA",
                "Scholarship": 0,
                "Hipertension": 0,
                "Diabetes": 0,
                "Alcoholism": 0,
                "Handcap": 0,
                "SMS_received": 1,
                "No-show": "No",
            },
            {
                # Duplicate AppointmentID -> dropped
                "PatientId": 1001,
                "AppointmentID": 3,
                "Gender": "F",
                "ScheduledDay": "2016-05-06T09:00:00Z",
                "AppointmentDay": "2016-05-10T00:00:00Z",
                "Age": 30,
                "Neighbourhood": "JARDIM DA PENHA",
                "Scholarship": 0,
                "Hipertension": 0,
                "Diabetes": 0,
                "Alcoholism": 0,
                "Handcap": 0,
                "SMS_received": 1,
                "No-show": "No",
            },
            {
                # Invalid negative age -> dropped
                "PatientId": 1002,
                "AppointmentID": 4,
                "Gender": "M",
                "ScheduledDay": "2016-05-01T08:00:00Z",
                "AppointmentDay": "2016-05-03T00:00:00Z",
                "Age": -1,
                "Neighbourhood": "CENTRO",
                "Scholarship": 0,
                "Hipertension": 0,
                "Diabetes": 0,
                "Alcoholism": 0,
                "Handcap": 0,
                "SMS_received": 0,
                "No-show": "No",
            },
            {
                # Negative lead_days (scheduled after appointment) -> dropped
                "PatientId": 1003,
                "AppointmentID": 5,
                "Gender": "M",
                "ScheduledDay": "2016-05-12T08:00:00Z",
                "AppointmentDay": "2016-05-10T00:00:00Z",
                "Age": 40,
                "Neighbourhood": "CENTRO",
                "Scholarship": 0,
                "Hipertension": 0,
                "Diabetes": 0,
                "Alcoholism": 0,
                "Handcap": 0,
                "SMS_received": 0,
                "No-show": "No",
            },
        ]
    )

    cleaned, stats = clean_raw_dataset(raw)
    assert stats["duplicates_removed"] == 1
    assert stats["invalid_age_rows_removed"] == 1
    assert stats["negative_lead_days_removed"] == 1
    assert len(cleaned) == 3

    # Verify zero same-day leakage
    may5_rows = cleaned[cleaned["appointment_date"] == "2016-05-05"]
    assert (may5_rows["prev_appointments"] == 0).all()
    assert (may5_rows["prev_no_shows"] == 0).all()

    may10_row = cleaned[cleaned["appointment_date"] == "2016-05-10"].iloc[0]
    assert int(may10_row["prev_appointments"]) == 2
    assert int(may10_row["prev_no_shows"]) == 1
    assert may10_row["prior_no_show_rate"] == pytest.approx(0.5)

    # Target column must never appear inside model feature matrix
    X = build_feature_matrix(cleaned)
    assert list(X.columns) == ALL_MODEL_FEATURES
    assert "no_show" not in X.columns


def test_saved_model_loads_and_predicts_valid_probabilities():
    assert MODEL_PATH.exists(), "Trained model file must exist before running prediction tests."
    bundle = load_model_bundle()
    assert bundle is not None

    payload = {
        "age": 34,
        "gender": "Female",
        "lead_days": 14,
        "scheduled_hour": 10,
        "appointment_weekday": "Monday",
        "prev_appointments": 2,
        "prev_no_shows": 1,
        "sms_received": 1,
        "scholarship": 0,
        "hypertension": 0,
        "diabetes": 0,
        "alcoholism": 0,
        "handicap": 0,
    }
    res = predict_no_show(payload, bundle=bundle)
    assert res["predicted_class"] in (0, 1)
    assert 0.0 <= res["no_show_probability"] <= 1.0
    assert 0.0 <= res["attendance_probability"] <= 1.0
    assert res["no_show_probability"] + res["attendance_probability"] == pytest.approx(1.0, abs=0.01)
    assert len(res["model_used"]) > 0


def test_prediction_rejects_inconsistent_prior_history():
    bundle = load_model_bundle()
    bad_payload = {
        "age": 30,
        "gender": "Male",
        "lead_days": 5,
        "scheduled_hour": 9,
        "appointment_weekday": "Tuesday",
        "prev_appointments": 1,
        "prev_no_shows": 3,  # More no-shows than appointments!
    }
    with pytest.raises(ValueError):
        predict_no_show(bad_payload, bundle=bundle)
