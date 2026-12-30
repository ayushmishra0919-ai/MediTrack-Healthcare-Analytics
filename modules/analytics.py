"""SQL + Pandas analytics engine, executive Dashboard UI, and BI Data Analytics UI."""

from datetime import date
from typing import Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sqlalchemy import text
import streamlit as st

from config import (
    AGE_BINS,
    AGE_LABELS,
    APPOINTMENT_STATUSES,
    DEPARTMENTS,
    WEEKDAY_NAMES,
)
from database.db import engine as default_engine
from modules.ui import (
    PALETTE,
    render_empty_state,
    render_insight_cards,
    render_kpi_grid,
    render_page_header,
    render_stat_strip,
    style_plotly_chart,
)


# ---------------------------------------------------------------------------
# Pure SQL & Pandas computation functions (unit-testable without Streamlit)
# ---------------------------------------------------------------------------

def load_analytics_dataframe(
    target_engine=None,
    departments: Optional[List[str]] = None,
    statuses: Optional[List[str]] = None,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
) -> pd.DataFrame:
    """Load joined appointments + patient demographics via SQL for analytics."""
    eng = target_engine or default_engine
    sql = """
        SELECT
            a.id AS appointment_id,
            a.appointment_code,
            a.patient_id,
            p.patient_code,
            p.age,
            p.gender,
            p.neighbourhood,
            a.department,
            a.scheduled_date,
            a.appointment_date,
            a.sms_received,
            a.status,
            a.no_show_probability
        FROM appointments a
        INNER JOIN patients p ON a.patient_id = p.id
    """
    df = pd.read_sql_query(text(sql), con=eng)
    if df.empty:
        return df

    df["appointment_date"] = pd.to_datetime(df["appointment_date"])
    df["scheduled_date"] = pd.to_datetime(df["scheduled_date"])
    df["lead_days"] = (
        df["appointment_date"].dt.normalize() - df["scheduled_date"].dt.normalize()
    ).dt.days.clip(lower=0)
    df["month"] = df["appointment_date"].dt.to_period("M").astype(str)
    df["weekday"] = pd.Categorical(
        df["appointment_date"].dt.day_name(),
        categories=WEEKDAY_NAMES,
        ordered=True,
    )
    df["age_group"] = pd.cut(df["age"], bins=AGE_BINS, labels=AGE_LABELS, right=True)

    if departments:
        df = df[df["department"].isin(departments)]
    if statuses:
        df = df[df["status"].isin(statuses)]
    if start_date is not None:
        df = df[df["appointment_date"].dt.date >= start_date]
    if end_date is not None:
        df = df[df["appointment_date"].dt.date <= end_date]

    return df.reset_index(drop=True)


def get_total_patients_count(target_engine=None) -> int:
    """Return total registered patients count directly from SQLite."""
    eng = target_engine or default_engine
    with eng.connect() as conn:
        result = conn.execute(text("SELECT COUNT(*) FROM patients")).scalar()
    return int(result or 0)


def compute_kpis(df: pd.DataFrame, total_patients_override: Optional[int] = None) -> Dict[str, float]:
    """Compute core KPI metrics from a filtered analytics DataFrame.

    Attendance rate and no-show rate are calculated over *resolved* appointments
    (Completed + No-Show), avoiding distortion from future Scheduled or Cancelled visits.
    """
    if df.empty:
        return {
            "total_patients": int(total_patients_override or 0),
            "total_appointments": 0,
            "completed": 0,
            "no_shows": 0,
            "scheduled": 0,
            "cancelled": 0,
            "attendance_rate": 0.0,
            "no_show_rate": 0.0,
        }

    total_patients = (
        int(total_patients_override)
        if total_patients_override is not None
        else int(df["patient_id"].nunique())
    )
    counts = df["status"].value_counts()
    completed = int(counts.get("Completed", 0))
    no_shows = int(counts.get("No-Show", 0))
    scheduled = int(counts.get("Scheduled", 0))
    cancelled = int(counts.get("Cancelled", 0))
    resolved = completed + no_shows

    attendance_rate = round((completed / resolved) * 100.0, 2) if resolved > 0 else 0.0
    no_show_rate = round((no_shows / resolved) * 100.0, 2) if resolved > 0 else 0.0

    return {
        "total_patients": total_patients,
        "total_appointments": int(len(df)),
        "completed": completed,
        "no_shows": no_shows,
        "scheduled": scheduled,
        "cancelled": cancelled,
        "attendance_rate": attendance_rate,
        "no_show_rate": no_show_rate,
    }


def compute_monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate monthly appointment counts and attendance / no-show rates."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "month", "total_appointments", "completed", "no_shows",
                "cancelled", "scheduled", "attendance_rate", "no_show_rate",
            ]
        )
    grouped = (
        df.groupby("month", as_index=False)
        .agg(
            total_appointments=("appointment_id", "count"),
            completed=("status", lambda s: int((s == "Completed").sum())),
            no_shows=("status", lambda s: int((s == "No-Show").sum())),
            cancelled=("status", lambda s: int((s == "Cancelled").sum())),
            scheduled=("status", lambda s: int((s == "Scheduled").sum())),
        )
        .sort_values("month")
    )
    resolved = grouped["completed"] + grouped["no_shows"]
    grouped["attendance_rate"] = (
        grouped["completed"].div(resolved).where(resolved > 0, 0.0) * 100
    ).round(2)
    grouped["no_show_rate"] = (
        grouped["no_shows"].div(resolved).where(resolved > 0, 0.0) * 100
    ).round(2)
    return grouped.reset_index(drop=True)


def compute_month_over_month_trends(monthly_df: pd.DataFrame) -> Dict[str, Optional[dict]]:
    """Compute real MoM deltas using only the last two full resolved months.

    Returns None for any metric when fewer than 2 resolved months exist.
    """
    empty: Dict[str, Optional[dict]] = {
        "total_appointments": None,
        "completed": None,
        "no_show_rate": None,
    }
    if monthly_df.empty:
        return empty

    resolved_months = monthly_df[(monthly_df["completed"] + monthly_df["no_shows"]) >= 10].sort_values("month")
    if len(resolved_months) < 2:
        return empty

    prev_m = resolved_months.iloc[-2]
    curr_m = resolved_months.iloc[-1]

    def _pct_delta(curr: float, prev: float, higher_is_good: bool) -> Optional[dict]:
        if prev <= 0:
            return None
        diff = ((curr - prev) / prev) * 100.0
        if abs(diff) < 0.05:
            return None
        return {
            "text": f"{diff:+.1f}% vs {prev_m['month']}",
            "positive": (diff >= 0) if higher_is_good else (diff <= 0),
        }

    ns_diff = float(curr_m["no_show_rate"] - prev_m["no_show_rate"])
    ns_trend = (
        {"text": f"{ns_diff:+.1f} pp vs {prev_m['month']}", "positive": ns_diff <= 0}
        if abs(ns_diff) >= 0.05
        else None
    )

    return {
        "total_appointments": _pct_delta(float(curr_m["total_appointments"]), float(prev_m["total_appointments"]), True),
        "completed": _pct_delta(float(curr_m["completed"]), float(prev_m["completed"]), True),
        "no_show_rate": ns_trend,
    }


def compute_department_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate department-wise appointment volume and no-show percentages."""
    if df.empty:
        return pd.DataFrame(
            columns=[
                "department", "total_appointments", "completed", "no_shows",
                "cancelled", "scheduled", "attendance_rate", "no_show_rate", "avg_lead_days",
            ]
        )
    grouped = (
        df.groupby("department", as_index=False)
        .agg(
            total_appointments=("appointment_id", "count"),
            completed=("status", lambda s: int((s == "Completed").sum())),
            no_shows=("status", lambda s: int((s == "No-Show").sum())),
            cancelled=("status", lambda s: int((s == "Cancelled").sum())),
            scheduled=("status", lambda s: int((s == "Scheduled").sum())),
            avg_lead_days=("lead_days", "mean"),
        )
        .sort_values("total_appointments", ascending=False)
    )
    resolved = grouped["completed"] + grouped["no_shows"]
    grouped["attendance_rate"] = (
        grouped["completed"].div(resolved).where(resolved > 0, 0.0) * 100
    ).round(2)
    grouped["no_show_rate"] = (
        grouped["no_shows"].div(resolved).where(resolved > 0, 0.0) * 100
    ).round(2)
    grouped["avg_lead_days"] = grouped["avg_lead_days"].round(1)
    return grouped.reset_index(drop=True)


def compute_weekday_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate appointment volume and no-show rate by day of week."""
    if df.empty:
        return pd.DataFrame(columns=["weekday", "total_appointments", "completed", "no_shows", "no_show_rate"])
    grouped = (
        df.groupby("weekday", observed=False, as_index=False)
        .agg(
            total_appointments=("appointment_id", "count"),
            completed=("status", lambda s: int((s == "Completed").sum())),
            no_shows=("status", lambda s: int((s == "No-Show").sum())),
        )
    )
    resolved = grouped["completed"] + grouped["no_shows"]
    grouped["no_show_rate"] = (
        grouped["no_shows"].div(resolved).where(resolved > 0, 0.0) * 100
    ).round(2)
    return grouped


def generate_business_insights(df: pd.DataFrame) -> List[str]:
    """Generate concise, strictly data-supported operational insights in plain English."""
    if df.empty:
        return ["No appointment records match the current selection, so no operational insights can be computed."]

    insights: List[str] = []
    kpis = compute_kpis(df)

    resolved = kpis["completed"] + kpis["no_shows"]
    if resolved > 0:
        insights.append(
            f"Out of <strong>{resolved:,}</strong> resolved appointments, <strong>{kpis['attendance_rate']:.1f}%</strong> "
            f"were attended and <strong>{kpis['no_show_rate']:.1f}%</strong> ({kpis['no_shows']:,}) were missed."
        )

    dept_df = compute_department_summary(df)
    if not dept_df.empty:
        top_dept = dept_df.iloc[0]
        share = (top_dept["total_appointments"] / len(df)) * 100.0
        insights.append(
            f"<strong>{top_dept['department']}</strong> drives the highest volume with "
            f"<strong>{int(top_dept['total_appointments']):,}</strong> appointments ({share:.1f}% of demand)."
        )
        elig_depts = dept_df[(dept_df["completed"] + dept_df["no_shows"]) >= 20]
        if not elig_depts.empty:
            worst_dept = elig_depts.sort_values("no_show_rate", ascending=False).iloc[0]
            insights.append(
                f"<strong>{worst_dept['department']}</strong> records the highest no-show rate at "
                f"<strong>{worst_dept['no_show_rate']:.1f}%</strong> (avg lead time: {worst_dept['avg_lead_days']:.1f} days)."
            )

    wd_df = compute_weekday_summary(df)
    if not wd_df.empty and wd_df["total_appointments"].sum() > 0:
        peak_day = wd_df.sort_values("total_appointments", ascending=False).iloc[0]
        insights.append(
            f"<strong>{peak_day['weekday']}</strong> is the peak appointment day with "
            f"<strong>{int(peak_day['total_appointments']):,}</strong> scheduled visits."
        )

    resolved_df = df[df["status"].isin(["Completed", "No-Show"])].copy()
    if len(resolved_df) >= 20:
        same_day = resolved_df[resolved_df["lead_days"] == 0]
        booked_ahead = resolved_df[resolved_df["lead_days"] >= 14]
        if len(same_day) >= 10 and len(booked_ahead) >= 10:
            sd_rate = (same_day["status"] == "No-Show").mean() * 100
            ba_rate = (booked_ahead["status"] == "No-Show").mean() * 100
            diff = ba_rate - sd_rate
            if diff > 1.0:
                insights.append(
                    f"Bookings made <strong>14+ days ahead</strong> show a <strong>{ba_rate:.1f}%</strong> no-show rate "
                    f"vs <strong>{sd_rate:.1f}%</strong> for same-day visits (+{diff:.1f} pp)."
                )
            elif diff < -1.0:
                insights.append(
                    f"Same-day bookings currently show a <strong>{sd_rate:.1f}%</strong> no-show rate vs "
                    f"<strong>{ba_rate:.1f}%</strong> for visits booked 14+ days ahead."
                )

    age_resolved = resolved_df.groupby("age_group", observed=False).agg(
        total=("appointment_id", "count"),
        no_shows=("status", lambda s: (s == "No-Show").sum()),
    )
    age_resolved = age_resolved[age_resolved["total"] >= 20]
    if not age_resolved.empty:
        age_resolved["ns_rate"] = age_resolved["no_shows"] / age_resolved["total"] * 100
        highest_age = age_resolved["ns_rate"].idxmax()
        insights.append(
            f"Among age groups with ≥20 resolved visits, <strong>{highest_age}</strong> has the highest "
            f"missed rate at <strong>{age_resolved.loc[highest_age, 'ns_rate']:.1f}%</strong>."
        )

    if "sms_received" in resolved_df.columns:
        sms_grp = resolved_df.groupby("sms_received").agg(
            total=("appointment_id", "count"),
            ns_rate=("status", lambda s: (s == "No-Show").mean() * 100),
        )
        if 0 in sms_grp.index and 1 in sms_grp.index and sms_grp.loc[0, "total"] >= 20 and sms_grp.loc[1, "total"] >= 20:
            r0 = sms_grp.loc[0, "ns_rate"]
            r1 = sms_grp.loc[1, "ns_rate"]
            insights.append(
                f"SMS-flagged visits show <strong>{r1:.1f}%</strong> no-shows vs <strong>{r0:.1f}%</strong> without SMS "
                f"(reminders target advance bookings, so this correlates with lead time)."
            )

    return insights


# ---------------------------------------------------------------------------
# Shared Filter Bar
# ---------------------------------------------------------------------------

def _render_filter_bar(raw_df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Collapsible interactive filter bar shared across Dashboard & Analytics."""
    if raw_df.empty:
        return raw_df
    min_d = raw_df["appointment_date"].dt.date.min()
    max_d = raw_df["appointment_date"].dt.date.max()

    with st.expander("Filter Data (Departments, Status & Date Range)", expanded=False):
        c1, c2, c3 = st.columns([2, 1.5, 1.5])
        with c1:
            sel_depts = st.multiselect(
                "Departments", options=DEPARTMENTS, default=DEPARTMENTS, key=f"{prefix}_depts"
            )
        with c2:
            sel_statuses = st.multiselect(
                "Appointment Status", options=APPOINTMENT_STATUSES, default=APPOINTMENT_STATUSES, key=f"{prefix}_statuses"
            )
        with c3:
            date_range = st.date_input(
                "Appointment Date Range",
                value=(min_d, max_d),
                min_value=min_d,
                max_value=max_d,
                key=f"{prefix}_dates",
            )

    filtered = raw_df.copy()
    filtered = filtered[filtered["department"].isin(sel_depts)] if sel_depts else filtered.iloc[0:0]
    filtered = filtered[filtered["status"].isin(sel_statuses)] if sel_statuses else filtered.iloc[0:0]
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        filtered = filtered[
            (filtered["appointment_date"].dt.date >= date_range[0])
            & (filtered["appointment_date"].dt.date <= date_range[1])
        ]
    return filtered


# ---------------------------------------------------------------------------
# Streamlit UI: Dashboard
# ---------------------------------------------------------------------------

def render_dashboard_page() -> None:
    """Render the executive Healthcare Analytics Overview dashboard."""
    refreshed = render_page_header(
        title="Healthcare Analytics Overview",
        subtitle="Monitor hospital operations and patient appointment insights.",
        show_date_and_refresh=True,
    )
    if refreshed:
        st.cache_data.clear()
        st.toast("Dashboard refreshed from SQLite database.", icon="✓")
        st.rerun()

    raw_df = load_analytics_dataframe()
    if raw_df.empty:
        render_empty_state(
            "No appointment records found",
            "Add patients and schedule appointments to populate real-time operations analytics.",
        )
        return

    df = _render_filter_bar(raw_df, prefix="dash")
    if df.empty:
        render_empty_state(
            "No matching records",
            "Adjust the Department, Status, or Date Range filters above to display charts.",
        )
        return

    kpis = compute_kpis(df)
    monthly_df = compute_monthly_summary(df)
    dept_df = compute_department_summary(df)
    trends = compute_month_over_month_trends(monthly_df)

    # 4 Primary Premium KPI Cards with real MoM trend badges only when data exists
    render_kpi_grid(
        [
            {
                "label": "Total Patients",
                "value": f"{kpis['total_patients']:,}",
                "subtitle": "Unique registered in view",
                "icon": "patients",
                "accent": PALETTE["navy"],
                "icon_bg": "#EEF2F7",
            },
            {
                "label": "Total Appointments",
                "value": f"{kpis['total_appointments']:,}",
                "subtitle": f"{kpis['scheduled']:,} upcoming scheduled",
                "icon": "calendar",
                "accent": PALETTE["cyan"],
                "icon_bg": PALETTE["cyan_soft"],
                "trend_text": trends["total_appointments"]["text"] if trends["total_appointments"] else None,
                "trend_positive": trends["total_appointments"]["positive"] if trends["total_appointments"] else True,
            },
            {
                "label": "Completed Appointments",
                "value": f"{kpis['completed']:,}",
                "subtitle": f"{kpis['attendance_rate']:.1f}% attendance rate",
                "icon": "check_circle",
                "accent": PALETTE["teal"],
                "icon_bg": PALETTE["teal_soft"],
                "trend_text": trends["completed"]["text"] if trends["completed"] else None,
                "trend_positive": trends["completed"]["positive"] if trends["completed"] else True,
            },
            {
                "label": "No-Show Rate",
                "value": f"{kpis['no_show_rate']:.1f}%",
                "subtitle": f"{kpis['no_shows']:,} missed of resolved visits",
                "icon": "alert_circle",
                "accent": PALETTE["rose"],
                "icon_bg": PALETTE["rose_soft"],
                "trend_text": trends["no_show_rate"]["text"] if trends["no_show_rate"] else None,
                "trend_positive": trends["no_show_rate"]["positive"] if trends["no_show_rate"] else False,
            },
        ],
        columns=4,
    )

    # Secondary compact metrics strip so zero metrics are lost
    render_stat_strip(
        [
            ("Attendance Rate", f"{kpis['attendance_rate']:.1f}%"),
            ("No-Show Visits", f"{kpis['no_shows']:,}"),
            ("Upcoming Scheduled", f"{kpis['scheduled']:,}"),
            ("Cancelled Visits", f"{kpis['cancelled']:,}"),
        ]
    )

    # Row 1 Charts: Monthly Appointment Trends + Department-wise Appointments
    c1, c2 = st.columns([1.25, 1])
    with c1:
        trend_df = monthly_df[(monthly_df["completed"] + monthly_df["no_shows"]) > 0].copy()
        fig_month = go.Figure()
        fig_month.add_trace(
            go.Bar(
                x=monthly_df["month"],
                y=monthly_df["completed"],
                name="Completed",
                marker_color=PALETTE["teal"],
                marker_line_width=0,
            )
        )
        fig_month.add_trace(
            go.Bar(
                x=monthly_df["month"],
                y=monthly_df["no_shows"],
                name="No-Show",
                marker_color=PALETTE["rose"],
                marker_line_width=0,
            )
        )
        fig_month.add_trace(
            go.Bar(
                x=monthly_df["month"],
                y=monthly_df["scheduled"] + monthly_df["cancelled"],
                name="Sched. / Cancel.",
                marker_color="#CBD5E1",
                marker_line_width=0,
            )
        )
        fig_month.update_layout(barmode="stack", bargap=0.28, title="Monthly Appointment Trends")
        fig_month.update_xaxes(tickangle=-30)
        st.plotly_chart(
            style_plotly_chart(fig_month, height=395, bottom_margin=108, legend_y=-0.42),
            use_container_width=True,
        )

    with c2:
        fig_dept = px.bar(
            dept_df.sort_values("total_appointments", ascending=True),
            x="total_appointments",
            y="department",
            orientation="h",
            title="Department-wise Appointments",
            color="no_show_rate",
            color_continuous_scale=["#0D9488", "#0891B2", "#D97706", "#DC2626"],
            labels={"total_appointments": "Appointments", "department": "", "no_show_rate": "No-Show %"},
        )
        fig_dept.update_layout(
            coloraxis_colorbar=dict(
                title=dict(text="NS %", side="top", font=dict(size=10, color=PALETTE["slate"])),
                thickness=10,
                len=0.72,
            )
        )
        st.plotly_chart(
            style_plotly_chart(fig_dept, height=395, bottom_margin=56, show_legend=False),
            use_container_width=True,
        )

    # Row 2 Charts: Attendance vs No-Show Rate + Appointment Status Analysis
    c3, c4 = st.columns(2)
    with c3:
        fig_rate = go.Figure()
        fig_rate.add_trace(
            go.Scatter(
                x=trend_df["month"],
                y=trend_df["attendance_rate"],
                mode="lines+markers",
                name="Attendance (%)",
                line=dict(color=PALETTE["teal"], width=2.8, shape="spline"),
                marker=dict(size=6.5),
                fill="tozeroy",
                fillcolor="rgba(13, 148, 136, 0.08)",
            )
        )
        fig_rate.add_trace(
            go.Scatter(
                x=trend_df["month"],
                y=trend_df["no_show_rate"],
                mode="lines+markers",
                name="No-Show (%)",
                line=dict(color=PALETTE["rose"], width=2.4, dash="dash", shape="spline"),
                marker=dict(size=6),
            )
        )
        fig_rate.update_layout(title="Attendance vs No-Show Distribution (%)", yaxis=dict(range=[0, 105]))
        fig_rate.update_xaxes(tickangle=-30)
        st.plotly_chart(
            style_plotly_chart(fig_rate, height=355, bottom_margin=88, legend_y=-0.34),
            use_container_width=True,
        )

    with c4:
        status_counts = df["status"].value_counts().reset_index()
        status_counts.columns = ["status", "count"]
        color_map = {
            "Completed": PALETTE["teal"],
            "No-Show": PALETTE["rose"],
            "Scheduled": PALETTE["cyan"],
            "Cancelled": "#94A3B8",
        }
        fig_status = px.pie(
            status_counts,
            names="status",
            values="count",
            hole=0.60,
            title="Appointment Status Analysis",
            color="status",
            color_discrete_map=color_map,
        )
        fig_status.update_traces(textinfo="percent", textposition="inside", textfont=dict(size=12))
        st.plotly_chart(
            style_plotly_chart(fig_status, height=355, bottom_margin=64, legend_y=-0.08),
            use_container_width=True,
        )

    # Row 3 Charts: Patient Demographics (Age Group + Gender)
    c5, c6 = st.columns(2)
    with c5:
        age_grp = df.groupby("age_group", observed=False).size().reset_index(name="count")
        fig_age = px.bar(
            age_grp,
            x="age_group",
            y="count",
            title="Patient Demographics — Age Groups",
            color_discrete_sequence=[PALETTE["navy_soft"]],
            labels={"age_group": "", "count": "Appointments"},
        )
        fig_age.update_layout(bargap=0.30)
        fig_age.update_xaxes(tickangle=-22)
        st.plotly_chart(
            style_plotly_chart(fig_age, height=335, bottom_margin=72, show_legend=False),
            use_container_width=True,
        )

    with c6:
        gender_df = df.drop_duplicates(subset=["patient_id"])["gender"].value_counts().reset_index()
        gender_df.columns = ["gender", "patients"]
        fig_gender = px.pie(
            gender_df,
            names="gender",
            values="patients",
            hole=0.60,
            title="Patient Demographics — Gender Split",
            color_discrete_sequence=[PALETTE["navy"], PALETTE["teal"], PALETTE["cyan"]],
        )
        fig_gender.update_traces(textinfo="percent", textposition="inside", textfont=dict(size=12))
        st.plotly_chart(
            style_plotly_chart(fig_gender, height=335, bottom_margin=64, legend_y=-0.08),
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Streamlit UI: Data Analytics (BI Deep Dive)
# ---------------------------------------------------------------------------

def render_analytics_page() -> None:
    """Render the Business Intelligence Data Analytics module."""
    render_page_header(
        title="Data Analytics & Business Intelligence",
        subtitle="Explore weekday demand, lead-time impact, department performance, and data-backed insights.",
    )

    raw_df = load_analytics_dataframe()
    if raw_df.empty:
        render_empty_state("No analytics data yet", "Seed or add appointment records to run BI analytics.")
        return

    df = _render_filter_bar(raw_df, prefix="analytics")
    if df.empty:
        render_empty_state("No records match your filters", "Adjust the filters above to explore operational metrics.")
        return

    kpis = compute_kpis(df)
    dept_df = compute_department_summary(df)
    wd_df = compute_weekday_summary(df)
    resolved_count = kpis["completed"] + kpis["no_shows"]
    peak_day = wd_df.sort_values("total_appointments", ascending=False).iloc[0]["weekday"] if not wd_df.empty else "—"
    avg_lead = float(df["lead_days"].mean()) if not df.empty else 0.0
    elig_depts = dept_df[(dept_df["completed"] + dept_df["no_shows"]) >= 20]
    highest_risk_dept = (
        elig_depts.sort_values("no_show_rate", ascending=False).iloc[0]["department"]
        if not elig_depts.empty
        else "—"
    )

    render_kpi_grid(
        [
            {
                "label": "Resolved Visits",
                "value": f"{resolved_count:,}",
                "subtitle": f"{kpis['attendance_rate']:.1f}% attended overall",
                "icon": "check_circle",
                "accent": PALETTE["teal"],
                "icon_bg": PALETTE["teal_soft"],
            },
            {
                "label": "Peak Appointment Day",
                "value": str(peak_day),
                "subtitle": "Highest scheduling volume",
                "icon": "calendar",
                "accent": PALETTE["navy"],
                "icon_bg": "#EEF2F7",
            },
            {
                "label": "Avg Booking Lead Time",
                "value": f"{avg_lead:.1f} days",
                "subtitle": "Booking to visit gap",
                "icon": "clock",
                "accent": PALETTE["cyan"],
                "icon_bg": PALETTE["cyan_soft"],
            },
            {
                "label": "Highest Risk Dept.",
                "value": str(highest_risk_dept),
                "subtitle": "Among depts with ≥20 visits",
                "icon": "building",
                "accent": PALETTE["amber"],
                "icon_bg": PALETTE["amber_soft"],
            },
        ],
        columns=4,
    )

    st.markdown("### Key Business Insights")
    render_insight_cards(generate_business_insights(df))

    tab_wd, tab_lead, tab_dept, tab_month, tab_demo = st.tabs(
        ["Peak Weekdays", "Lead Time Impact", "Department Performance", "Monthly Trends", "Demographics"]
    )

    with tab_wd:
        c1, c2 = st.columns(2)
        with c1:
            fig_wd = px.bar(
                wd_df,
                x="weekday",
                y="total_appointments",
                title="Appointment Volume by Weekday",
                color_discrete_sequence=[PALETTE["navy_soft"]],
                labels={"weekday": "", "total_appointments": "Appointments"},
            )
            fig_wd.update_layout(bargap=0.30)
            st.plotly_chart(style_plotly_chart(fig_wd, height=340, bottom_margin=56, show_legend=False), use_container_width=True)
        with c2:
            fig_wd_ns = px.line(
                wd_df,
                x="weekday",
                y="no_show_rate",
                markers=True,
                title="No-Show Rate by Weekday (%)",
                color_discrete_sequence=[PALETTE["rose"]],
                labels={"weekday": "", "no_show_rate": "No-Show Rate (%)"},
            )
            fig_wd_ns.update_traces(line=dict(width=2.6, shape="spline"), marker=dict(size=7))
            st.plotly_chart(style_plotly_chart(fig_wd_ns, height=340, bottom_margin=56, show_legend=False), use_container_width=True)
        st.dataframe(
            wd_df.rename(
                columns={
                    "weekday": "Weekday",
                    "total_appointments": "Total Appointments",
                    "completed": "Completed",
                    "no_shows": "No-Shows",
                    "no_show_rate": "No-Show Rate (%)",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    with tab_lead:
        resolved = df[df["status"].isin(["Completed", "No-Show"])].copy()
        if resolved.empty:
            render_empty_state("No resolved visits", "Select a wider date range or status filter.")
        else:
            lead_bins = [-1, 0, 3, 7, 14, 30, 365]
            lead_labels = ["Same day", "1–3 days", "4–7 days", "8–14 days", "15–30 days", "31+ days"]
            resolved["lead_bucket"] = pd.cut(resolved["lead_days"], bins=lead_bins, labels=lead_labels)
            lead_summary = (
                resolved.groupby("lead_bucket", observed=False)
                .agg(appointments=("appointment_id", "count"), no_show_rate=("status", lambda s: (s == "No-Show").mean() * 100))
                .reset_index()
            )
            lead_summary["no_show_rate"] = lead_summary["no_show_rate"].round(2)

            fig_lead = px.bar(
                lead_summary,
                x="lead_bucket",
                y="no_show_rate",
                text="no_show_rate",
                title="No-Show Rate by Booking Lead Time (%)",
                color="no_show_rate",
                color_continuous_scale=["#0D9488", "#0891B2", "#D97706", "#DC2626"],
                labels={"lead_bucket": "Lead Time", "no_show_rate": "No-Show %"},
            )
            fig_lead.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_lead.update_layout(coloraxis_showscale=False)
            st.plotly_chart(style_plotly_chart(fig_lead, height=365, bottom_margin=56, show_legend=False), use_container_width=True)
            st.dataframe(
                lead_summary.rename(
                    columns={"lead_bucket": "Lead Time Bucket", "appointments": "Resolved Visits", "no_show_rate": "No-Show Rate (%)"}
                ),
                use_container_width=True,
                hide_index=True,
            )

    with tab_dept:
        fig_d_cmp = px.bar(
            dept_df,
            x="department",
            y=["attendance_rate", "no_show_rate"],
            barmode="group",
            title="Department Attendance vs No-Show Rate (%)",
            color_discrete_map={"attendance_rate": PALETTE["teal"], "no_show_rate": PALETTE["rose"]},
            labels={"value": "Rate (%)", "department": "", "variable": "Metric"},
        )
        st.plotly_chart(style_plotly_chart(fig_d_cmp, height=365, bottom_margin=82, legend_y=-0.28), use_container_width=True)
        st.dataframe(
            dept_df.rename(
                columns={
                    "department": "Department",
                    "total_appointments": "Total",
                    "completed": "Completed",
                    "no_shows": "No-Shows",
                    "cancelled": "Cancelled",
                    "scheduled": "Scheduled",
                    "attendance_rate": "Attendance (%)",
                    "no_show_rate": "No-Show (%)",
                    "avg_lead_days": "Avg Lead Days",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    with tab_month:
        monthly_df = compute_monthly_summary(df)
        trend_df = monthly_df[(monthly_df["completed"] + monthly_df["no_shows"]) > 0]
        fig_m = go.Figure()
        fig_m.add_trace(
            go.Bar(x=monthly_df["month"], y=monthly_df["total_appointments"], name="Total Visits", marker_color="#DBEAFE")
        )
        fig_m.add_trace(
            go.Scatter(
                x=trend_df["month"],
                y=trend_df["no_show_rate"],
                mode="lines+markers",
                name="No-Show Rate (%)",
                yaxis="y2",
                line=dict(color=PALETTE["rose"], width=2.5),
            )
        )
        fig_m.update_layout(
            title="Monthly Volume & No-Show Rate Overlay",
            yaxis=dict(title="Appointments"),
            yaxis2=dict(title="No-Show (%)", overlaying="y", side="right", range=[0, 50], showgrid=False),
        )
        fig_m.update_xaxes(tickangle=-30)
        st.plotly_chart(style_plotly_chart(fig_m, height=375, bottom_margin=88, legend_y=-0.34), use_container_width=True)
        st.dataframe(monthly_df, use_container_width=True, hide_index=True)

    with tab_demo:
        resolved = df[df["status"].isin(["Completed", "No-Show"])].copy()
        if resolved.empty:
            render_empty_state("No resolved visits", "Select a wider filter range to compare demographics.")
        else:
            age_ns = (
                resolved.groupby("age_group", observed=False)
                .agg(appointments=("appointment_id", "count"), no_show_rate=("status", lambda s: (s == "No-Show").mean() * 100))
                .reset_index()
            )
            age_ns["no_show_rate"] = age_ns["no_show_rate"].round(2)
            gen_ns = (
                resolved.groupby("gender")
                .agg(appointments=("appointment_id", "count"), no_show_rate=("status", lambda s: (s == "No-Show").mean() * 100))
                .reset_index()
            )
            gen_ns["no_show_rate"] = gen_ns["no_show_rate"].round(2)

            c1, c2 = st.columns(2)
            with c1:
                fig_an = px.bar(
                    age_ns,
                    x="age_group",
                    y="no_show_rate",
                    title="No-Show Rate by Age Group (%)",
                    color_discrete_sequence=[PALETTE["cyan"]],
                    labels={"age_group": "", "no_show_rate": "No-Show Rate (%)"},
                )
                fig_an.update_xaxes(tickangle=-22)
                st.plotly_chart(style_plotly_chart(fig_an, height=340, bottom_margin=72, show_legend=False), use_container_width=True)
            with c2:
                fig_gn = px.bar(
                    gen_ns,
                    x="gender",
                    y="no_show_rate",
                    title="No-Show Rate by Gender (%)",
                    color_discrete_sequence=[PALETTE["teal"]],
                    labels={"gender": "", "no_show_rate": "No-Show Rate (%)"},
                )
                st.plotly_chart(style_plotly_chart(fig_gn, height=340, bottom_margin=56, show_legend=False), use_container_width=True)
