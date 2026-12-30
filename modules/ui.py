"""Reusable UI design system components for MediTrack (Premium Healthcare SaaS)."""

from datetime import date
from typing import Dict, List, Optional, Tuple

import plotly.graph_objects as go
import streamlit as st

# Premium minimal healthcare SaaS palette (Navy + Teal + Subtle Cyan)
PALETTE = {
    "navy": "#0F2942",
    "navy_soft": "#1E3A5F",
    "teal": "#0D9488",
    "teal_dark": "#0F766E",
    "teal_soft": "#CCFBF1",
    "cyan": "#0891B2",
    "cyan_soft": "#E0F2FE",
    "blue": "#2563EB",
    "blue_soft": "#EFF6FF",
    "emerald": "#059669",
    "emerald_soft": "#ECFDF5",
    "amber": "#D97706",
    "amber_soft": "#FFFBEB",
    "rose": "#DC2626",
    "rose_soft": "#FEF2F2",
    "slate": "#64748B",
    "slate_dark": "#334155",
    "slate_light": "#94A3B8",
    "border": "#E2E8F0",
    "border_soft": "#EDF2F7",
    "bg": "#F4F7FB",
    "surface": "#FFFFFF",
}

# Crisp inline Lucide-style SVG icons (18-20px, zero external icon font failures)
ICONS: Dict[str, str] = {
    "patients": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/>'
        '<circle cx="9" cy="7" r="4"/>'
        '<path d="M22 21v-2a4 4 0 0 0-3-3.87"/>'
        '<path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>'
    ),
    "calendar": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="3" y="4" width="18" height="18" rx="2" ry="2"/>'
        '<line x1="16" y1="2" x2="16" y2="6"/>'
        '<line x1="8" y1="2" x2="8" y2="6"/>'
        '<line x1="3" y1="10" x2="21" y2="10"/></svg>'
    ),
    "check_circle": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>'
        '<polyline points="22 4 12 14.01 9 11.01"/></svg>'
    ),
    "alert_circle": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/>'
        '<line x1="12" y1="8" x2="12" y2="12"/>'
        '<line x1="12" y1="16" x2="12.01" y2="16"/></svg>'
    ),
    "clock": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/>'
        '<polyline points="12 6 12 12 16 14"/></svg>'
    ),
    "activity": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>'
    ),
    "building": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="4" y="2" width="16" height="20" rx="2" ry="2"/>'
        '<path d="M9 22v-4h6v4"/><path d="M8 6h.01"/><path d="M16 6h.01"/>'
        '<path d="M12 6h.01"/><path d="M12 10h.01"/><path d="M16 10h.01"/>'
        '<path d="M8 10h.01"/><path d="M8 14h.01"/><path d="M16 14h.01"/><path d="M12 14h.01"/></svg>'
    ),
    "cpu": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="4" y="4" width="16" height="16" rx="2"/>'
        '<rect x="9" y="9" width="6" height="6"/>'
        '<path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>'
    ),
    "file_text": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
        '<polyline points="14 2 14 8 20 8"/>'
        '<line x1="16" y1="13" x2="8" y2="13"/>'
        '<line x1="16" y1="17" x2="8" y2="17"/></svg>'
    ),
    "trending_up": (
        '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/>'
        '<polyline points="17 6 23 6 23 12"/></svg>'
    ),
    "trending_down": (
        '<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="23 18 13.5 8.5 8.5 13.5 1 6"/>'
        '<polyline points="17 18 23 18 23 12"/></svg>'
    ),
    "logo": (
        '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" '
        'stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>'
    ),
    "lightbulb": (
        '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M9 18h6M10 22h4M12 2a7 7 0 0 0-4 12.7c.7.5 1 1.3 1 2.1V17h6v-.2c0-.8.3-1.6 1-2.1A7 7 0 0 0 12 2z"/></svg>'
    ),
    "info": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/>'
        '<line x1="12" y1="8" x2="12.01" y2="8"/></svg>'
    ),
}


def inject_global_css() -> None:
    """Inject MediTrack's unified Healthcare SaaS stylesheet once per run."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"], .stApp {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: #0F2942;
        }
        .stApp {
            background-color: #F4F7FB;
        }

        /* Clean main container spacing */
        .block-container {
            padding: 1.5rem 2rem 3rem 2rem !important;
            max-width: 1420px !important;
        }

        /* Hide noisy Streamlit chrome while preserving mobile sidebar toggle */
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        [data-testid="stDeployButton"] { display: none; }
        [data-testid="stHeader"] {
            background: rgba(244, 247, 251, 0.85);
            backdrop-filter: blur(8px);
        }

        /* Sidebar redesign */
        section[data-testid="stSidebar"] {
            background: #FFFFFF !important;
            border-right: 1px solid #E2E8F0 !important;
            width: 268px !important;
            min-width: 248px !important;
        }
        section[data-testid="stSidebar"] > div:first-child {
            padding: 1.15rem 0.9rem 1rem 0.9rem;
        }

        .mt-brand {
            display: flex;
            align-items: center;
            gap: 0.72rem;
            padding: 0.25rem 0.35rem 1rem 0.35rem;
            margin-bottom: 0.75rem;
            border-bottom: 1px solid #EDF2F7;
        }
        .mt-brand-icon {
            width: 40px;
            height: 40px;
            border-radius: 11px;
            background: #0F2942;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            box-shadow: 0 3px 10px rgba(15, 41, 66, 0.18);
        }
        .mt-brand-name {
            font-size: 1.2rem;
            font-weight: 800;
            color: #0F2942;
            letter-spacing: -0.025em;
            line-height: 1.1;
        }
        .mt-brand-tag {
            font-size: 0.7rem;
            font-weight: 600;
            color: #0D9488;
            letter-spacing: 0.03em;
            text-transform: uppercase;
            margin-top: 2px;
        }
        .mt-nav-section-label {
            font-size: 0.67rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94A3B8;
            padding: 0.15rem 0.55rem 0.4rem 0.55rem;
        }

        /* Sidebar navigation radio -> clean SaaS nav pills */
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 0.2rem !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            display: flex !important;
            align-items: center !important;
            padding: 0.56rem 0.78rem !important;
            border-radius: 9px !important;
            margin: 0 !important;
            border: 1px solid transparent !important;
            transition: background-color 0.16s ease, color 0.16s ease, border-color 0.16s ease !important;
            cursor: pointer !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
            display: none !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label p {
            font-size: 0.89rem !important;
            font-weight: 500 !important;
            color: #475569 !important;
            margin: 0 !important;
            letter-spacing: -0.005em;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background-color: #F1F5F9 !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover p {
            color: #0F2942 !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
            background-color: #E6F7F5 !important;
            border-color: #B8EAE4 !important;
            box-shadow: inset 3px 0 0 #0D9488 !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
            color: #0F2942 !important;
            font-weight: 650 !important;
        }

        /* Sidebar bottom profile card */
        .mt-profile-card {
            margin-top: 1.6rem;
            padding: 0.8rem;
            border-radius: 12px;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
        }
        .mt-profile-row {
            display: flex;
            align-items: center;
            gap: 0.65rem;
        }
        .mt-avatar {
            width: 34px;
            height: 34px;
            border-radius: 999px;
            background: #0F2942;
            color: #FFFFFF;
            font-size: 0.78rem;
            font-weight: 700;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .mt-profile-name {
            font-size: 0.83rem;
            font-weight: 650;
            color: #0F2942;
            line-height: 1.2;
        }
        .mt-profile-role {
            font-size: 0.72rem;
            color: #64748B;
            line-height: 1.2;
        }
        .mt-db-status {
            margin-top: 0.65rem;
            padding-top: 0.55rem;
            border-top: 1px solid #E2E8F0;
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 0.72rem;
            color: #475569;
        }
        .mt-status-dot {
            display: inline-block;
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: #10B981;
            margin-right: 5px;
        }

        /* Page Header */
        .mt-page-header {
            margin-bottom: 1.05rem;
        }
        .mt-page-title {
            font-size: 1.6rem;
            font-weight: 750;
            color: #0F2942;
            letter-spacing: -0.025em;
            line-height: 1.2;
            margin: 0;
        }
        .mt-page-subtitle {
            font-size: 0.9rem;
            color: #64748B;
            margin: 0.25rem 0 0 0;
            line-height: 1.4;
        }
        .mt-date-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 9px;
            padding: 0.45rem 0.85rem;
            font-size: 0.8rem;
            font-weight: 600;
            color: #334155;
            white-space: nowrap;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }

        /* KPI Card Grid */
        .mt-kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 1rem;
            margin-bottom: 1.15rem;
        }
        .mt-kpi-grid-3 {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
            margin-bottom: 1.15rem;
        }
        .mt-kpi-card {
            background: #FFFFFF;
            border: 1px solid #E5ECF3;
            border-radius: 14px;
            padding: 1.15rem 1.2rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03), 0 4px 12px rgba(15, 23, 42, 0.025);
            transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            min-height: 132px;
        }
        .mt-kpi-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(15, 41, 66, 0.08);
            border-color: #CBD5E1;
        }
        .mt-kpi-top {
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            gap: 0.5rem;
            margin-bottom: 0.65rem;
        }
        .mt-kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            color: #64748B;
            line-height: 1.3;
        }
        .mt-kpi-icon {
            width: 38px;
            height: 38px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .mt-kpi-value {
            font-size: 1.82rem;
            font-weight: 800;
            color: #0F2942;
            letter-spacing: -0.025em;
            line-height: 1.15;
            font-variant-numeric: tabular-nums;
            margin-bottom: 0.4rem;
            white-space: nowrap;
        }
        .mt-kpi-footer {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.4rem;
            flex-wrap: wrap;
        }
        .mt-kpi-sub {
            font-size: 0.76rem;
            color: #64748B;
        }
        .mt-trend-pill {
            display: inline-flex;
            align-items: center;
            gap: 3px;
            font-size: 0.71rem;
            font-weight: 650;
            padding: 2px 7px;
            border-radius: 999px;
            white-space: nowrap;
        }

        /* Secondary compact stat strip */
        .mt-stat-strip {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.75rem;
            background: #FFFFFF;
            border: 1px solid #E5ECF3;
            border-radius: 12px;
            padding: 0.85rem 1.15rem;
            margin-bottom: 1.25rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.025);
        }
        .mt-strip-item {
            display: flex;
            flex-direction: column;
            border-right: 1px solid #EDF2F7;
            padding-right: 0.75rem;
        }
        .mt-strip-item:last-child {
            border-right: none;
            padding-right: 0;
        }
        .mt-strip-label {
            font-size: 0.72rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .mt-strip-value {
            font-size: 1.18rem;
            font-weight: 750;
            color: #0F2942;
            font-variant-numeric: tabular-nums;
            margin-top: 2px;
        }

        /* Insights cards grid */
        .mt-insights-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 0.8rem;
            margin-bottom: 1.1rem;
        }
        .mt-insight-card {
            display: flex;
            align-items: flex-start;
            gap: 0.7rem;
            background: #FFFFFF;
            border: 1px solid #E5ECF3;
            border-left: 3px solid #0D9488;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            font-size: 0.85rem;
            color: #334155;
            line-height: 1.45;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.025);
        }
        .mt-insight-icon {
            color: #0D9488;
            flex-shrink: 0;
            margin-top: 2px;
        }

        /* Prediction Result Card */
        .mt-pred-card {
            background: #FFFFFF;
            border: 1px solid #E5ECF3;
            border-radius: 14px;
            padding: 1.25rem 1.35rem;
            box-shadow: 0 4px 16px rgba(15, 41, 66, 0.05);
            margin-bottom: 0.85rem;
        }
        .mt-pred-badge {
            display: inline-flex;
            align-items: center;
            padding: 0.25rem 0.72rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.02em;
        }
        .mt-prob-bar-wrap {
            margin: 0.8rem 0;
        }
        .mt-prob-bar-head {
            display: flex;
            justify-content: space-between;
            font-size: 0.8rem;
            font-weight: 600;
            color: #334155;
            margin-bottom: 0.3rem;
        }
        .mt-prob-track {
            width: 100%;
            height: 10px;
            background: #E2E8F0;
            border-radius: 999px;
            overflow: hidden;
        }
        .mt-prob-fill {
            height: 100%;
            border-radius: 999px;
        }

        /* Empty state card */
        .mt-empty-state {
            background: #FFFFFF;
            border: 1px dashed #CBD5E1;
            border-radius: 12px;
            padding: 2.2rem 1.5rem;
            text-align: center;
            color: #64748B;
            margin: 0.75rem 0;
        }
        .mt-empty-title {
            font-size: 1rem;
            font-weight: 650;
            color: #0F2942;
            margin-bottom: 0.25rem;
        }

        /* Card containers around forms, expanders, tabs, metrics */
        div[data-testid="stForm"] {
            background: #FFFFFF;
            border: 1px solid #E5ECF3;
            border-radius: 14px;
            padding: 1.25rem 1.35rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03), 0 4px 12px rgba(15, 23, 42, 0.02);
        }
        div[data-testid="stExpander"] {
            background: #FFFFFF;
            border: 1px solid #E5ECF3 !important;
            border-radius: 12px !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
            margin-bottom: 0.9rem;
        }
        div[data-testid="stPlotlyChart"] {
            background: #FFFFFF;
            border: 1px solid #E5ECF3;
            border-radius: 14px;
            padding: 0.35rem 0.5rem 0.25rem 0.5rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03), 0 4px 12px rgba(15, 23, 42, 0.025);
            overflow: hidden;
        }
        div[data-testid="stDataFrame"] {
            background: #FFFFFF;
            border: 1px solid #E5ECF3;
            border-radius: 12px;
            overflow: hidden;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.025);
        }
        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E5ECF3;
            border-radius: 12px;
            padding: 0.85rem 1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.4rem !important;
            font-weight: 750 !important;
            color: #0F2942 !important;
            font-variant-numeric: tabular-nums;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.78rem !important;
            font-weight: 600 !important;
            color: #64748B !important;
        }

        /* Clean Tabs */
        button[data-baseweb="tab"] {
            font-weight: 600 !important;
            font-size: 0.87rem !important;
            color: #64748B !important;
            padding: 0.55rem 0.9rem !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #0D9488 !important;
        }

        /* Buttons */
        .stButton > button, .stDownloadButton > button, div[data-testid="stFormSubmitButton"] > button {
            border-radius: 9px !important;
            font-weight: 600 !important;
            font-size: 0.86rem !important;
            padding: 0.48rem 1.05rem !important;
            transition: all 0.16s ease !important;
        }
        .stButton > button[kind="primary"],
        .stDownloadButton > button[kind="primary"],
        div[data-testid="stFormSubmitButton"] > button[kind="primary"] {
            background-color: #0D9488 !important;
            border-color: #0D9488 !important;
            color: #FFFFFF !important;
        }
        .stButton > button[kind="primary"]:hover,
        .stDownloadButton > button[kind="primary"]:hover,
        div[data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
            background-color: #0F766E !important;
            border-color: #0F766E !important;
            box-shadow: 0 4px 12px rgba(13, 148, 136, 0.25) !important;
        }
        .stButton > button[kind="secondary"] {
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            color: #0F2942 !important;
        }
        .stButton > button[kind="secondary"]:hover {
            border-color: #0D9488 !important;
            color: #0D9488 !important;
            background-color: #F0FDFA !important;
        }

        /* Section Headings */
        h3 {
            color: #0F2942 !important;
            font-size: 1.08rem !important;
            font-weight: 700 !important;
            letter-spacing: -0.01em !important;
            margin-top: 0.4rem !important;
        }
        h4 {
            color: #0F2942 !important;
            font-size: 0.96rem !important;
            font-weight: 650 !important;
            margin-top: 0.25rem !important;
        }

        /* Feature / Architecture Info Card */
        .mt-info-card {
            background: #FFFFFF;
            border: 1px solid #E5ECF3;
            border-radius: 14px;
            padding: 1.2rem 1.35rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.025);
            height: 100%;
            font-size: 0.88rem;
            line-height: 1.55;
            color: #334155;
        }
        .mt-info-card h4 {
            margin: 0 0 0.5rem 0;
            color: #0F2942;
            font-size: 0.98rem;
            font-weight: 700;
        }

        /* Responsive Breakpoints */
        @media (max-width: 1180px) {
            .mt-kpi-grid {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
            .mt-stat-strip {
                grid-template-columns: repeat(2, minmax(0, 1fr));
                gap: 0.9rem;
            }
            .mt-strip-item {
                border-right: none;
                padding-right: 0;
            }
        }
        @media (max-width: 900px) {
            .block-container {
                padding: 1rem 1rem 2rem 1rem !important;
            }
            .mt-insights-grid {
                grid-template-columns: 1fr;
            }
            .mt-kpi-grid-3 {
                grid-template-columns: 1fr;
            }
        }
        @media (max-width: 640px) {
            .mt-kpi-grid {
                grid-template-columns: 1fr;
            }
            .mt-page-title {
                font-size: 1.35rem;
            }
            .mt-kpi-value {
                font-size: 1.55rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, show_date_and_refresh: bool = False) -> bool:
    """Render a consistent SaaS page header. Returns True if Refresh button was clicked."""
    if not show_date_and_refresh:
        st.markdown(
            f"""
            <div class="mt-page-header">
                <h1 class="mt-page-title">{title}</h1>
                <p class="mt-page-subtitle">{subtitle}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return False

    col_title, col_date, col_refresh = st.columns([3.2, 1.15, 0.85], vertical_alignment="center")
    with col_title:
        st.markdown(
            f"""
            <div class="mt-page-header" style="margin-bottom: 0;">
                <h1 class="mt-page-title">{title}</h1>
                <p class="mt-page-subtitle">{subtitle}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_date:
        today_str = date.today().strftime("%b %d, %Y")
        st.markdown(
            f'<div style="text-align:right;"><span class="mt-date-pill">{ICONS["calendar"].replace("20", "14")} {today_str}</span></div>',
            unsafe_allow_html=True,
        )
    with col_refresh:
        clicked = st.button("Refresh", key="global_refresh_btn", use_container_width=True, type="secondary")
    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)
    return clicked


def render_kpi_grid(cards: List[dict], columns: int = 4) -> None:
    """Render premium SaaS KPI cards with SVG icons and optional real trend pills.

    Each card dict supports:
      label, value, subtitle, icon (key in ICONS), accent, icon_bg,
      trend_text (optional str), trend_positive (optional bool)
    """
    grid_class = "mt-kpi-grid" if columns == 4 else "mt-kpi-grid-3"
    html_parts: List[str] = []
    for c in cards:
        icon_svg = ICONS.get(c.get("icon", "activity"), ICONS["activity"])
        accent = c.get("accent", PALETTE["teal"])
        icon_bg = c.get("icon_bg", PALETTE["teal_soft"])
        trend_html = ""
        if c.get("trend_text"):
            is_pos = c.get("trend_positive", True)
            is_up = c.get("trend_up", str(c["trend_text"]).lstrip().startswith("+"))
            bg = "#ECFDF5" if is_pos else "#FEF2F2"
            fg = "#047857" if is_pos else "#B91C1C"
            t_icon = ICONS["trending_up"] if is_up else ICONS["trending_down"]
            trend_html = (
                f'<span class="mt-trend-pill" style="background:{bg};color:{fg};">'
                f'{t_icon} {c["trend_text"]}</span>'
            )
        html_parts.append(
            f'<div class="mt-kpi-card" style="border-top: 3px solid {accent};">'
            f'<div class="mt-kpi-top">'
            f'<div class="mt-kpi-label">{c["label"]}</div>'
            f'<div class="mt-kpi-icon" style="background:{icon_bg};color:{accent};">{icon_svg}</div>'
            f'</div>'
            f'<div class="mt-kpi-value">{c["value"]}</div>'
            f'<div class="mt-kpi-footer">'
            f'<span class="mt-kpi-sub">{c.get("subtitle", "")}</span>'
            f'{trend_html}'
            f'</div>'
            f'</div>'
        )
    st.markdown(f'<div class="{grid_class}">{"".join(html_parts)}</div>', unsafe_allow_html=True)


def render_stat_strip(items: List[Tuple[str, str]]) -> None:
    """Render a compact horizontal secondary metrics strip."""
    parts = [
        f'<div class="mt-strip-item">'
        f'<span class="mt-strip-label">{label}</span>'
        f'<span class="mt-strip-value">{value}</span>'
        f'</div>'
        for label, value in items
    ]
    st.markdown(f'<div class="mt-stat-strip">{"".join(parts)}</div>', unsafe_allow_html=True)


def render_insight_cards(insights: List[str]) -> None:
    """Render automated operational insights inside a clean 2-column SaaS grid."""
    cards = [
        f'<div class="mt-insight-card">'
        f'<span class="mt-insight-icon">{ICONS["lightbulb"]}</span>'
        f'<span>{item}</span>'
        f'</div>'
        for item in insights
    ]
    st.markdown(f'<div class="mt-insights-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_empty_state(title: str, description: str) -> None:
    """Render a polished dashed empty-state card."""
    st.markdown(
        f"""
        <div class="mt-empty-state">
            <div class="mt-empty-title">{title}</div>
            <div>{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_chart(
    fig: go.Figure,
    height: int = 360,
    bottom_margin: int = 76,
    legend_y: float = -0.26,
    show_legend: bool = True,
) -> go.Figure:
    """Apply consistent premium healthcare SaaS styling to any Plotly figure."""
    fig.update_layout(
        height=height,
        margin=dict(l=18, r=20, t=50, b=bottom_margin),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, -apple-system, Segoe UI, sans-serif", color=PALETTE["navy"], size=12),
        title=dict(
            font=dict(size=14, color=PALETTE["navy"], family="Inter, Segoe UI, sans-serif"),
            x=0.02,
            xanchor="left",
            y=0.96,
            yanchor="top",
        ),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=legend_y,
            xanchor="center",
            x=0.5,
            font=dict(size=11, color=PALETTE["slate_dark"]),
            bgcolor="rgba(255,255,255,0)",
        ),
        hoverlabel=dict(
            bgcolor=PALETTE["navy"],
            bordercolor=PALETTE["navy"],
            font=dict(color="#FFFFFF", size=12, family="Inter, Segoe UI, sans-serif"),
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor=PALETTE["border"], tickfont=dict(size=11, color=PALETTE["slate"]), automargin=True)
    fig.update_yaxes(gridcolor="#EEF2F6", linecolor="rgba(0,0,0,0)", tickfont=dict(size=11, color=PALETTE["slate"]), automargin=True)
    return fig
