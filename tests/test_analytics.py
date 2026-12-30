"""Tests for dashboard KPI calculations, insights, and CSV exports."""

from datetime import date, datetime

from modules.analytics import (
    compute_department_summary,
    compute_kpis,
    compute_monthly_summary,
    generate_business_insights,
    load_analytics_dataframe,
)
from modules.appointments import book_appointment
from modules.patients import add_patient
from modules.reports import build_all_reports, dataframe_to_csv_bytes


def _populate_analytics_db(factory):
    _, _, p1 = add_patient("Patient One", 25, "Female", "+1-555-010-0001", date(2025, 1, 1), session_factory=factory)
    _, _, p2 = add_patient("Patient Two", 60, "Male", "+1-555-010-0002", date(2025, 1, 2), session_factory=factory)

    records = [
        (p1["id"], "Cardiology", datetime(2026, 1, 1, 9, 0), date(2026, 1, 5), "Completed"),
        (p1["id"], "Cardiology", datetime(2026, 1, 2, 9, 0), date(2026, 1, 12), "Completed"),
        (p2["id"], "Cardiology", datetime(2026, 2, 1, 9, 0), date(2026, 2, 10), "No-Show"),
        (p2["id"], "Dermatology", datetime(2026, 2, 5, 11, 0), date(2026, 2, 20), "Completed"),
        (p1["id"], "Dermatology", datetime(2026, 2, 10, 14, 0), date(2026, 2, 25), "Scheduled"),
        (p2["id"], "ENT", datetime(2026, 2, 10, 14, 0), date(2026, 2, 22), "Cancelled"),
    ]
    for pid, dept, sched_dt, appt_d, status in records:
        ok, _, _ = book_appointment(pid, dept, appt_d, sched_dt, status=status, session_factory=factory)
        assert ok


def test_dashboard_kpi_calculations(temp_db):
    engine, factory = temp_db
    _populate_analytics_db(factory)

    df = load_analytics_dataframe(target_engine=engine)
    kpis = compute_kpis(df)

    assert kpis["total_patients"] == 2
    assert kpis["total_appointments"] == 6
    assert kpis["completed"] == 3
    assert kpis["no_shows"] == 1
    assert kpis["scheduled"] == 1
    assert kpis["cancelled"] == 1
    # Resolved = 3 + 1 = 4 -> 75% attendance, 25% no-show
    assert kpis["attendance_rate"] == 75.0
    assert kpis["no_show_rate"] == 25.0


def test_monthly_and_department_summaries_and_insights(temp_db):
    engine, factory = temp_db
    _populate_analytics_db(factory)

    df = load_analytics_dataframe(target_engine=engine)
    monthly = compute_monthly_summary(df)
    assert list(monthly["month"]) == ["2026-01", "2026-02"]

    dept = compute_department_summary(df)
    assert dept.iloc[0]["department"] == "Cardiology"
    assert int(dept.iloc[0]["total_appointments"]) == 3

    insights = generate_business_insights(df)
    assert len(insights) >= 3
    assert any("Cardiology" in text for text in insights)


def test_csv_export_generation(temp_db):
    engine, factory = temp_db
    _populate_analytics_db(factory)

    reports = build_all_reports(target_engine=engine)
    assert set(reports.keys()) == {"appointments", "departments", "monthly", "ml_evaluation"}
    assert len(reports["appointments"]) == 6

    csv_bytes = dataframe_to_csv_bytes(reports["appointments"])
    csv_text = csv_bytes.decode("utf-8")
    assert "appointment_code" in csv_text
    assert "Cardiology" in csv_text
    assert len(csv_text.strip().splitlines()) == 7  # header + 6 rows
