"""Central configuration and constants for MediTrack."""

from pathlib import Path

# Base project directories
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "noshowappointments-kagglev2-may-2016.csv"
CLEANED_DATA_PATH = DATA_DIR / "cleaned" / "noshow_cleaned.csv"
SAMPLE_DATA_PATH = DATA_DIR / "sample_data.csv"

DATABASE_DIR = BASE_DIR / "database"
DB_PATH = DATABASE_DIR / "meditrack.db"
DATABASE_URL = f"sqlite:///{DB_PATH.as_posix()}"

ML_DIR = BASE_DIR / "ml"
SAVED_MODEL_DIR = ML_DIR / "saved_model"
MODEL_PATH = SAVED_MODEL_DIR / "noshow_model.joblib"
MODEL_METADATA_PATH = SAVED_MODEL_DIR / "model_metadata.json"
EVAL_RESULTS_PATH = SAVED_MODEL_DIR / "evaluation_results.json"
EVAL_REPORT_CSV_PATH = SAVED_MODEL_DIR / "evaluation_report.csv"

ASSETS_DIR = BASE_DIR / "assets"
SCREENSHOTS_DIR = ASSETS_DIR / "screenshots"

# Public dataset mirror (Brazil Medical Appointment No-Shows, Kaggle / CC BY-NC-SA 4.0)
DATASET_URLS = [
    "https://raw.githubusercontent.com/ksatola/Medical-Appointments-No-Shows/master/noshowappointments-kagglev2-may-2016.csv",
    "https://raw.githubusercontent.com/mostafa-rezk/Medical-Appointment-No-Shows/main/noshowappointments-kagglev2-may-2016.csv",
    "https://raw.githubusercontent.com/AbiolaBajo10/Medical-Appointments-No-Show-Data/master/noshowappointments-kagglev2-may-2016.csv",
]

# Reproducible random seed used across ML & demo seeding
RANDOM_STATE = 42

# Hospital departments (used for operational management & scheduling context)
DEPARTMENTS = [
    "General Medicine",
    "Cardiology",
    "Pediatrics",
    "Orthopedics",
    "Dermatology",
    "Neurology",
    "Gynecology",
    "ENT",
]

# Appointment statuses
APPOINTMENT_STATUSES = [
    "Scheduled",
    "Completed",
    "No-Show",
    "Cancelled",
]

# Supported genders
GENDERS = ["Female", "Male", "Other"]

# Age group bins for analytics
AGE_BINS = [-1, 12, 18, 35, 50, 65, 120]
AGE_LABELS = ["0-12 (Child)", "13-18 (Teen)", "19-35 (Young Adult)", "36-50 (Adult)", "51-65 (Senior)", "66+ (Elderly)"]

# Pre-appointment feature configuration (strictly no post-appointment leakage)
NUMERIC_FEATURES = [
    "age",
    "lead_days",
    "scheduled_hour",
    "prev_appointments",
    "prev_no_shows",
    "prior_no_show_rate",
]

BINARY_FEATURES = [
    "sms_received",
    "scholarship",
    "hypertension",
    "diabetes",
    "alcoholism",
    "handicap",
    "is_same_day",
]

CATEGORICAL_FEATURES = [
    "gender",
    "appointment_weekday",
]

ALL_MODEL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

WEEKDAY_NAMES = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

# Theme palette (clean healthcare blue & teal)
COLORS = {
    "primary": "#0D6EFD",
    "primary_dark": "#084298",
    "teal": "#0D9488",
    "teal_light": "#CCFBF1",
    "success": "#10B981",
    "warning": "#F59E0B",
    "danger": "#EF4444",
    "slate": "#64748B",
    "navy": "#1B2A41",
    "bg": "#F4F7FA",
    "card": "#FFFFFF",
    "border": "#E2E8F0",
}

# App metadata
APP_TITLE = "MediTrack"
APP_SUBTITLE = "Smart Healthcare Analytics & Prediction System"
APP_VERSION = "1.0.0"
