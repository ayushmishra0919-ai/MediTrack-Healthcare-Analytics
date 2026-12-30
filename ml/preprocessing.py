"""Data loading, cleaning, deduplication, and leak-free feature engineering."""

from pathlib import Path
import sys
from typing import Tuple

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import (
    ALL_MODEL_FEATURES,
    CLEANED_DATA_PATH,
    RANDOM_STATE,
    RAW_DATA_PATH,
    SAMPLE_DATA_PATH,
    WEEKDAY_NAMES,
)


def _compute_prior_history_no_leak(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly prior-day appointment history per patient (zero same-day leakage).

    For each (patient_id, appointment_date), we aggregate how many appointments and
    no-shows occurred on *strictly earlier* calendar days before merging back.
    """
    daily = (
        df.groupby(["patient_id", "appt_date_only"], as_index=False)
        .agg(day_appts=("no_show", "count"), day_no_shows=("no_show", "sum"))
        .sort_values(["patient_id", "appt_date_only"])
    )
    daily["prev_appointments"] = (
        daily.groupby("patient_id")["day_appts"].cumsum() - daily["day_appts"]
    ).astype(int)
    daily["prev_no_shows"] = (
        daily.groupby("patient_id")["day_no_shows"].cumsum() - daily["day_no_shows"]
    ).astype(int)
    daily["prior_no_show_rate"] = np.where(
        daily["prev_appointments"] > 0,
        daily["prev_no_shows"] / daily["prev_appointments"],
        0.0,
    )

    merged = df.merge(
        daily[["patient_id", "appt_date_only", "prev_appointments", "prev_no_shows", "prior_no_show_rate"]],
        on=["patient_id", "appt_date_only"],
        how="left",
    )
    return merged


def clean_raw_dataset(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Clean raw Brazil Medical Appointment No-Shows data and engineer features.

    Returns:
        cleaned_df: Cleaned dataframe with leak-free pre-appointment features.
        stats: Dictionary summarizing data quality steps performed.
    """
    stats = {"raw_rows": int(len(raw_df))}
    df = raw_df.copy()

    # Standardize column names & fix source spelling typos
    rename_map = {
        "PatientId": "patient_id",
        "AppointmentID": "appointment_id",
        "Gender": "gender",
        "ScheduledDay": "scheduled_day",
        "AppointmentDay": "appointment_day",
        "Age": "age",
        "Neighbourhood": "neighbourhood",
        "Scholarship": "scholarship",
        "Hipertension": "hypertension",
        "Diabetes": "diabetes",
        "Alcoholism": "alcoholism",
        "Handcap": "handicap",
        "SMS_received": "sms_received",
        "No-show": "no_show_raw",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # Track missing values before cleaning
    stats["missing_values_before"] = int(df.isna().sum().sum())

    # Remove exact duplicates and duplicate appointment IDs
    before_dedup = len(df)
    df = df.drop_duplicates()
    if "appointment_id" in df.columns:
        df = df.drop_duplicates(subset=["appointment_id"], keep="first")
    stats["duplicates_removed"] = int(before_dedup - len(df))

    # Normalize patient_id to string to avoid floating-point scientific notation issues
    df["patient_id"] = df["patient_id"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()

    # Parse timestamps
    df["scheduled_day"] = pd.to_datetime(df["scheduled_day"], errors="coerce", utc=True)
    df["appointment_day"] = pd.to_datetime(df["appointment_day"], errors="coerce", utc=True)

    # Drop rows missing critical identifiers, dates, or target
    before_nulls = len(df)
    required_cols = ["patient_id", "scheduled_day", "appointment_day", "age", "no_show_raw"]
    df = df.dropna(subset=[c for c in required_cols if c in df.columns])
    stats["rows_dropped_missing_critical"] = int(before_nulls - len(df))

    # Normalize gender
    df["gender"] = df["gender"].astype(str).str.strip().str.upper().map(
        {"F": "Female", "FEMALE": "Female", "M": "Male", "MALE": "Male"}
    ).fillna("Other")

    # Clean age (remove impossible negative ages or extreme outliers > 100)
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    before_age = len(df)
    df = df[(df["age"] >= 0) & (df["age"] <= 100)].copy()
    df["age"] = df["age"].astype(int)
    stats["invalid_age_rows_removed"] = int(before_age - len(df))

    # Compute lead_days using calendar dates (both normalized to midnight UTC)
    df["sched_date_only"] = df["scheduled_day"].dt.normalize()
    df["appt_date_only"] = df["appointment_day"].dt.normalize()
    df["lead_days"] = (df["appt_date_only"] - df["sched_date_only"]).dt.days

    # Drop negative lead times (data entry errors where scheduled after appointment)
    before_lead = len(df)
    df = df[df["lead_days"] >= 0].copy()
    df["lead_days"] = df["lead_days"].astype(int)
    stats["negative_lead_days_removed"] = int(before_lead - len(df))

    # Encode target: 0 = Attended, 1 = No-Show
    df["no_show"] = df["no_show_raw"].astype(str).str.strip().str.lower().map(
        {"no": 0, "0": 0, "attended": 0, "yes": 1, "1": 1, "no-show": 1}
    )
    df = df.dropna(subset=["no_show"]).copy()
    df["no_show"] = df["no_show"].astype(int)

    # Ensure binary flags are clean 0/1 ints
    for col in ["scholarship", "hypertension", "diabetes", "alcoholism", "sms_received"]:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(0, 1).astype(int)

    # Handicap in source dataset has values 0..4; binarize for stability & interpretability
    if "handicap" not in df.columns:
        df["handicap"] = 0
    df["handicap"] = (pd.to_numeric(df["handicap"], errors="coerce").fillna(0) > 0).astype(int)

    # Fill missing neighbourhood if any
    if "neighbourhood" not in df.columns:
        df["neighbourhood"] = "Unknown"
    df["neighbourhood"] = df["neighbourhood"].fillna("Unknown").astype(str).str.strip()

    # Pre-appointment temporal features
    df["scheduled_hour"] = df["scheduled_day"].dt.hour.astype(int)
    df["appointment_weekday"] = df["appointment_day"].dt.day_name()
    df["appointment_weekday"] = pd.Categorical(
        df["appointment_weekday"], categories=WEEKDAY_NAMES, ordered=False
    ).astype(str)
    df["is_same_day"] = (df["lead_days"] == 0).astype(int)

    # Leak-free prior history features
    df = _compute_prior_history_no_leak(df)

    # Format dates as ISO strings for clean CSV storage
    df["scheduled_date"] = df["scheduled_day"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df["appointment_date"] = df["appointment_day"].dt.strftime("%Y-%m-%d")

    output_cols = [
        "patient_id",
        "appointment_id",
        "neighbourhood",
        "scheduled_date",
        "appointment_date",
        "age",
        "gender",
        "lead_days",
        "scheduled_hour",
        "appointment_weekday",
        "is_same_day",
        "sms_received",
        "scholarship",
        "hypertension",
        "diabetes",
        "alcoholism",
        "handicap",
        "prev_appointments",
        "prev_no_shows",
        "prior_no_show_rate",
        "no_show",
    ]
    cleaned = df[[c for c in output_cols if c in df.columns]].reset_index(drop=True)

    stats["cleaned_rows"] = int(len(cleaned))
    stats["missing_values_after"] = int(cleaned.isna().sum().sum())
    stats["no_show_rate"] = round(float(cleaned["no_show"].mean()), 4)
    stats["unique_patients"] = int(cleaned["patient_id"].nunique())
    return cleaned, stats


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Select strictly pre-appointment model input features (guarantees no target leakage)."""
    missing = [col for col in ALL_MODEL_FEATURES if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required model feature columns: {missing}")
    return df[ALL_MODEL_FEATURES].copy()


def prepare_datasets(
    raw_path: Path = RAW_DATA_PATH,
    cleaned_path: Path = CLEANED_DATA_PATH,
    sample_path: Path = SAMPLE_DATA_PATH,
    sample_size: int = 2500,
) -> dict:
    """Load raw CSV, clean, save cleaned dataset and committed stratified sample."""
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_path}. Run scripts/download_data.py first."
        )
    raw_df = pd.read_csv(raw_path)
    cleaned_df, stats = clean_raw_dataset(raw_df)

    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(cleaned_path, index=False)

    # Create a representative stratified sample committed to Git for out-of-the-box clones
    if len(cleaned_df) > sample_size:
        sample_0 = cleaned_df[cleaned_df["no_show"] == 0]
        sample_1 = cleaned_df[cleaned_df["no_show"] == 1]
        n_1 = int(round(sample_size * len(sample_1) / len(cleaned_df)))
        n_0 = sample_size - n_1
        sample_df = pd.concat(
            [
                sample_0.sample(n=n_0, random_state=RANDOM_STATE),
                sample_1.sample(n=n_1, random_state=RANDOM_STATE),
            ],
            ignore_index=True,
        ).sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)
    else:
        sample_df = cleaned_df.copy()

    sample_path.parent.mkdir(parents=True, exist_ok=True)
    sample_df.to_csv(sample_path, index=False)
    stats["sample_rows"] = int(len(sample_df))
    return stats


if __name__ == "__main__":
    summary = prepare_datasets()
    print("Dataset preparation complete:")
    for key, val in summary.items():
        print(f"  {key}: {val}")
