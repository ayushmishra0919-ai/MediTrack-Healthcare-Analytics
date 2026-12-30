"""SQLAlchemy ORM models for Patients and Appointments."""

from datetime import datetime, timezone

from sqlalchemy import (
    CheckConstraint,
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
)
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Patient(Base):
    """Represents a registered patient with fictionalized display contact details."""

    __tablename__ = "patients"
    __table_args__ = (
        CheckConstraint("age >= 0 AND age <= 120", name="ck_patients_age_range"),
        CheckConstraint("gender IN ('Female', 'Male', 'Other')", name="ck_patients_gender"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    patient_code = Column(String(24), unique=True, nullable=False, index=True)
    name = Column(String(120), nullable=False)
    age = Column(Integer, nullable=False)
    gender = Column(String(16), nullable=False)
    contact = Column(String(64), nullable=False)
    neighbourhood = Column(String(80), nullable=True, default="Central Clinic")
    scholarship = Column(Integer, nullable=False, default=0)
    hypertension = Column(Integer, nullable=False, default=0)
    diabetes = Column(Integer, nullable=False, default=0)
    alcoholism = Column(Integer, nullable=False, default=0)
    handicap = Column(Integer, nullable=False, default=0)
    registration_date = Column(Date, nullable=False)
    created_at = Column(DateTime, nullable=False, default=_utc_now)

    appointments = relationship(
        "Appointment",
        back_populates="patient",
        cascade="all, delete-orphan",
        order_by="Appointment.appointment_date.desc()",
    )

    def __repr__(self) -> str:
        return f"<Patient(code={self.patient_code!r}, name={self.name!r}, age={self.age})>"


class Appointment(Base):
    """Represents a scheduled hospital appointment linked to a Patient."""

    __tablename__ = "appointments"
    __table_args__ = (
        CheckConstraint(
            "status IN ('Scheduled', 'Completed', 'No-Show', 'Cancelled')",
            name="ck_appointments_status",
        ),
        CheckConstraint(
            "no_show_probability IS NULL OR (no_show_probability >= 0.0 AND no_show_probability <= 1.0)",
            name="ck_appointments_prob_range",
        ),
        CheckConstraint("sms_received IN (0, 1)", name="ck_appointments_sms"),
    )

    id = Column(Integer, primary_key=True, autoincrement=True)
    appointment_code = Column(String(24), unique=True, nullable=False, index=True)
    patient_id = Column(
        Integer,
        ForeignKey("patients.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    department = Column(String(60), nullable=False, index=True)
    scheduled_date = Column(DateTime, nullable=False)
    appointment_date = Column(Date, nullable=False, index=True)
    sms_received = Column(Integer, nullable=False, default=0)
    status = Column(String(20), nullable=False, default="Scheduled", index=True)
    predicted_no_show = Column(Integer, nullable=True)
    no_show_probability = Column(Float, nullable=True)
    notes = Column(String(255), nullable=True, default="")
    created_at = Column(DateTime, nullable=False, default=_utc_now)

    patient = relationship("Patient", back_populates="appointments")

    def __repr__(self) -> str:
        return (
            f"<Appointment(code={self.appointment_code!r}, patient_id={self.patient_id}, "
            f"dept={self.department!r}, date={self.appointment_date}, status={self.status!r})>"
        )
