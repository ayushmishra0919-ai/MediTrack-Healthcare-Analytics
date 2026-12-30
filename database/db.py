"""SQLite + SQLAlchemy engine setup, session helpers, and idempotent seeding."""

from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
import random
from typing import Generator, Optional

import pandas as pd
from sqlalchemy import create_engine, event, func, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from config import (
    CLEANED_DATA_PATH,
    DATABASE_DIR,
    DATABASE_URL,
    DEPARTMENTS,
    RANDOM_STATE,
    SAMPLE_DATA_PATH,
)
from database.models import Appointment, Base, Patient

# Fictional names strictly for demo display (no real PII)
_FIRST_NAMES_F = [
    "Aarohi", "Ananya", "Diya", "Isha", "Kavya", "Meera", "Neha", "Pooja",
    "Priya", "Riya", "Sanya", "Shruti", "Sneha", "Tanvi", "Aditi", "Nisha",
    "Aisha", "Maya", "Elena", "Sofia", "Clara", "Hannah", "Grace", "Camila",
]
_FIRST_NAMES_M = [
    "Aarav", "Aditya", "Arjun", "Dev", "Harsh", "Kabir", "Karan", "Manav",
    "Nikhil", "Pranav", "Rahul", "Rohan", "Sahil", "Siddharth", "Varun", "Vikram",
    "Lucas", "Mateo", "Daniel", "Noah", "Leo", "Ethan", "Rafael", "David",
]
_LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Mehta", "Nair", "Iyer", "Reddy", "Gupta",
    "Kulkarni", "Joshi", "Rao", "Singh", "Mishra", "Kapoor", "Malhotra", "Desai",
    "Silva", "Santos", "Oliveira", "Souza", "Pereira", "Costa", "Almeida", "Gomes",
]

# Deterministic department weights simulating a typical multi-specialty hospital
_DEPT_WEIGHTS = [0.24, 0.14, 0.14, 0.12, 0.10, 0.08, 0.10, 0.08]


def _enable_sqlite_foreign_keys(dbapi_connection, _connection_record) -> None:
    """Enforce foreign key constraints on every SQLite connection."""
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def create_engine_for_url(database_url: str) -> Engine:
    """Create a SQLAlchemy engine with SQLite foreign keys enabled."""
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    eng = create_engine(database_url, connect_args=connect_args, future=True)
    if database_url.startswith("sqlite"):
        event.listen(eng, "connect", _enable_sqlite_foreign_keys)
    return eng


DATABASE_DIR.mkdir(parents=True, exist_ok=True)
engine = create_engine_for_url(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(target_engine: Optional[Engine] = None) -> None:
    """Create all database tables if they do not already exist."""
    eng = target_engine or engine
    Base.metadata.create_all(bind=eng)
    # Ensure foreign keys pragma works cleanly
    with eng.connect() as conn:
        if eng.dialect.name == "sqlite":
            conn.execute(text("PRAGMA foreign_keys=ON"))


@contextmanager
def get_session(session_factory=None) -> Generator[Session, None, None]:
    """Provide a transactional SQLAlchemy session scope."""
    factory = session_factory or SessionLocal
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _generate_fictional_name(gender: str, rng: random.Random) -> str:
    if gender == "Female":
        first = rng.choice(_FIRST_NAMES_F)
    elif gender == "Male":
        first = rng.choice(_FIRST_NAMES_M)
    else:
        first = rng.choice(_FIRST_NAMES_F + _FIRST_NAMES_M)
    return f"{first} {rng.choice(_LAST_NAMES)}"


def _generate_fictional_contact(index: int) -> str:
    """Generate a clearly fictional phone contact (555-style dummy range)."""
    area = 555
    line = 1000 + (index % 9000)
    return f"+1-{area}-01{(index // 100) % 10}{index % 10}-{line:04d}"


def _pick_department(age: int, gender: str, rng: random.Random) -> str:
    """Assign a realistic hospital department consistent with patient demographics."""
    if age <= 12:
        return rng.choices(["Pediatrics", "General Medicine", "ENT", "Dermatology"], weights=[0.60, 0.20, 0.12, 0.08])[0]
    if gender == "Male":
        depts = [d for d in DEPARTMENTS if d != "Gynecology"]
        weights = [0.26, 0.16, 0.03, 0.15, 0.12, 0.12, 0.16]
        return rng.choices(depts, weights=weights)[0]
    return rng.choices(DEPARTMENTS, weights=_DEPT_WEIGHTS)[0]


def _load_seed_source_dataframe() -> pd.DataFrame:
    """Load real cleaned dataset if available, otherwise committed sample_data.csv."""
    if CLEANED_DATA_PATH.exists():
        return pd.read_csv(CLEANED_DATA_PATH)
    if SAMPLE_DATA_PATH.exists():
        return pd.read_csv(SAMPLE_DATA_PATH)
    raise FileNotFoundError(
        "No dataset found to seed the database. Run scripts/download_data.py and "
        "ml/preprocessing.py, or ensure data/sample_data.csv exists."
    )


def seed_database_if_empty(
    session_factory=None,
    max_patients: int = 800,
    max_appointments: int = 2400,
    anchor_date: Optional[date] = None,
) -> dict:
    """Seed SQLite with realistic patients & appointments derived from the real dataset.

    Idempotent: if patients already exist, does nothing and returns counts.
    Important transparency note:
    - Patient names & contacts are fictional (zero PII).
    - Departments are mapped deterministically because the public Brazil dataset
      records clinic `Neighbourhood` rather than medical specialty.
    - Appointment dates span a 12-month window ending near `anchor_date` so
      monthly trends and upcoming 'Scheduled' appointments work naturally.
    """
    factory = session_factory or SessionLocal
    rng = random.Random(RANDOM_STATE)
    today = anchor_date or date.today()

    with get_session(factory) as session:
        existing_patients = session.query(func.count(Patient.id)).scalar() or 0
        existing_appts = session.query(func.count(Appointment.id)).scalar() or 0
        if existing_patients > 0:
            return {
                "seeded": False,
                "patients": existing_patients,
                "appointments": existing_appts,
            }

        df = _load_seed_source_dataframe()
        if len(df) > max_appointments:
            df = df.sample(n=max_appointments, random_state=RANDOM_STATE).reset_index(drop=True)

        # Sample unique patient records so each patient can have multiple appointments
        num_patients = min(max_patients, max(100, len(df) // 3))
        unique_patients = df.drop_duplicates(subset=["patient_id"]).head(num_patients).reset_index(drop=True)
        if len(unique_patients) < num_patients:
            unique_patients = df.sample(n=min(num_patients, len(df)), random_state=RANDOM_STATE).reset_index(drop=True)

        patients_to_add = []
        for idx, row in unique_patients.iterrows():
            gender_raw = str(row.get("gender", "F")).upper()
            gender = "Female" if gender_raw.startswith("F") else ("Male" if gender_raw.startswith("M") else "Other")
            age = int(max(0, min(110, round(float(row.get("age", 30))))))
            reg_offset = rng.randint(180, 540)
            reg_date = today - timedelta(days=reg_offset)
            patients_to_add.append(
                Patient(
                    patient_code=f"PT-{idx + 1:05d}",
                    name=_generate_fictional_name(gender, rng),
                    age=age,
                    gender=gender,
                    contact=_generate_fictional_contact(idx + 1),
                    neighbourhood=str(row.get("neighbourhood", "Central Clinic"))[:80],
                    scholarship=int(row.get("scholarship", 0)) if pd.notna(row.get("scholarship")) else 0,
                    hypertension=int(row.get("hypertension", 0)) if pd.notna(row.get("hypertension")) else 0,
                    diabetes=int(row.get("diabetes", 0)) if pd.notna(row.get("diabetes")) else 0,
                    alcoholism=int(row.get("alcoholism", 0)) if pd.notna(row.get("alcoholism")) else 0,
                    handicap=int(min(1, max(0, int(row.get("handicap", 0))))) if pd.notna(row.get("handicap")) else 0,
                    registration_date=reg_date,
                )
            )

        session.add_all(patients_to_add)
        session.flush()  # Populate primary keys

        # Create realistic appointment timeline spanning past 11 months + next 3 weeks
        total_appts = len(df)
        appointments_to_add = []
        for idx, row in df.iterrows():
            patient = patients_to_add[idx % len(patients_to_add)]
            lead_days = int(max(0, min(90, round(float(row.get("lead_days", 7))))))
            sched_hour = int(max(7, min(19, round(float(row.get("scheduled_hour", 9))))))
            sms_received = int(row.get("sms_received", 0)) if pd.notna(row.get("sms_received")) else 0
            no_show_target = int(row.get("no_show", 0)) if pd.notna(row.get("no_show")) else 0

            # ~6% upcoming scheduled, ~4% historical cancelled, rest completed / no-show matching real ratios
            roll = rng.random()
            if roll < 0.06:
                appt_date = today + timedelta(days=rng.randint(1, 21))
                status = "Scheduled"
            else:
                # Spread across last 330 days with slight weekday preference (Mon-Fri busier)
                days_ago = rng.randint(1, 330)
                appt_date = today - timedelta(days=days_ago)
                if appt_date.weekday() == 6 and rng.random() < 0.8:
                    appt_date -= timedelta(days=rng.randint(2, 6))
                if roll < 0.10:
                    status = "Cancelled"
                else:
                    status = "No-Show" if no_show_target == 1 else "Completed"

            sched_dt = datetime.combine(
                appt_date - timedelta(days=lead_days),
                datetime.min.time(),
            ) + timedelta(hours=sched_hour, minutes=rng.randint(0, 59))

            # Ensure registration date isn't later than scheduled date
            if patient.registration_date > sched_dt.date():
                patient.registration_date = sched_dt.date()

            dept = _pick_department(patient.age, patient.gender, rng)
            appointments_to_add.append(
                Appointment(
                    appointment_code=f"AP-{idx + 1:06d}",
                    patient_id=patient.id,
                    department=dept,
                    scheduled_date=sched_dt,
                    appointment_date=appt_date,
                    sms_received=1 if sms_received else 0,
                    status=status,
                    predicted_no_show=None,
                    no_show_probability=None,
                    notes="Seeded from cleaned public dataset distribution." if idx < 10 else "",
                )
            )

        session.add_all(appointments_to_add)
        session.flush()

        return {
            "seeded": True,
            "patients": len(patients_to_add),
            "appointments": total_appts,
        }
