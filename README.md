# 🏥 MediTrack – Smart Healthcare Analytics & Prediction System

**MediTrack** is an end-to-end healthcare operations analytics platform that helps hospital administrators track appointment trends, manage patient & scheduling records in a relational SQLite database, uncover operational insights, and estimate appointment no-show risk using trained machine learning models.

> **Scope Note:** MediTrack is strictly a *healthcare operations & management analytics* application. It is **not** a medical diagnosis or treatment system, and no-show predictions must **never** be used to deny, delay, or restrict healthcare services.

---

## 📋 Table of Contents

- [Real-World Problem Statement](#-real-world-problem-statement)
- [Key Features](#-key-features)
- [Application Screenshots](#-application-screenshots)
- [Technology Stack](#-technology-stack)
- [Architecture Overview](#-architecture-overview)
- [Dataset Information & Attribution](#-dataset-information--attribution)
- [Database Design](#-database-design)
- [Machine Learning Workflow & Evaluation](#-machine-learning-workflow--evaluation)
- [Project Structure](#-project-structure)
- [Installation & Quick Start](#-installation--quick-start)
- [Running Automated Tests](#-running-automated-tests)
- [Limitations & Future Improvements](#-limitations--future-improvements)

---

## 🎯 Real-World Problem Statement

Outpatient appointment **no-shows** cost hospitals significant revenue, leave clinicians and diagnostic rooms idle, and delay timely care for other patients. Hospital administrators need practical tools to answer:

- How many appointments are scheduled, attended, missed, or cancelled?
- Which departments experience the highest appointment volume or missed-visit rates?
- How do booking lead times, weekdays, and patient age groups affect attendance?
- Which upcoming bookings carry a higher statistical risk of a no-show so staff can prioritize reminder outreach?

MediTrack addresses all of these questions through an interactive, database-backed web application.

---

## ✨ Key Features

| Module | Capabilities |
| :--- | :--- |
| **Dashboard** | Live KPI cards (Total Patients, Total Appointments, Completed, No-Shows, Attendance Rate, No-Show Rate), interactive filters, monthly volume & attendance rate trends, department breakdown, status & gender donuts, and age-group distribution. |
| **Patient Management** | Full CRUD (Add, Directory + Search, Update, Delete with confirmation), fictionalized contact fields, optional health/welfare profile flags, and strict input validation. |
| **Appointment Management** | Book, view, update, and cancel appointments with enforced foreign keys, multi-filter search (Patient ID/Code, Department, Status, Date range), and automatic ML no-show risk scoring on booking. |
| **Data Analytics** | SQL + Pandas analysis for peak weekdays, booking lead-time impact, department comparisons, demographics, and automated plain-English operational insights strictly derived from live data. |
| **ML Prediction** | Interactive single-appointment no-show risk estimator displaying predicted outcome, no-show & attendance probabilities, risk tier gauge, recommended operational action, and full model comparison tab (ROC curve, Confusion Matrix, Feature Importances). |
| **Reports** | Preview and export four CSV reports: Appointment Summary, Department-wise Report, Monthly Analytics Report, and ML Model Evaluation Report. |
| **About Project** | Clear documentation of architecture, dataset attribution, transparency notes, and active model summary. |

---

## 📸 Application Screenshots

### Hospital Operations Dashboard
![MediTrack Dashboard](assets/screenshots/01_dashboard.png)

### Interactive No-Show Prediction
![MediTrack ML Prediction](assets/screenshots/02_ml_prediction.png)

### Data Analytics & Operational Insights
![MediTrack Data Analytics](assets/screenshots/03_data_analytics.png)

### ML Model Comparison & Evaluation
![MediTrack Model Evaluation](assets/screenshots/04_model_evaluation.png)

---

## 🛠️ Technology Stack

- **Programming & Data:** Python 3.12, Pandas, NumPy
- **Machine Learning:** Scikit-learn (`LogisticRegression`, `RandomForestClassifier`, `ColumnTransformer`, `Pipeline`), `joblib`
- **Database:** SQLite + SQLAlchemy 2.x ORM (with `PRAGMA foreign_keys=ON` enforced on every connection)
- **Visualization & UI:** Streamlit, Plotly, Custom CSS (responsive healthcare blue & teal theme)
- **QA & Testing:** Pytest (unit, validation, DB constraint, persistence, leak-free preprocessing, ML inference, and CSV export tests)
- **Version Control:** Git & GitHub

---

## 🏗️ Architecture Overview

```mermaid
flowchart LR
    RAW["Public Kaggle CSV<br/>(110,527 records)"] --> PREP["ml/preprocessing.py<br/>Clean + Leak-Free Features"]
    PREP --> TRAIN["ml/train_model.py<br/>LogReg vs Random Forest"]
    TRAIN --> MODEL["ml/saved_model/<br/>noshow_model.joblib + JSON/CSV"]
    PREP --> SEED["database/db.py<br/>Idempotent Seeder"]
    SEED --> SQLITE[("SQLite DB<br/>patients & appointments")]
    SQLITE --> MOD["modules/<br/>patients · appointments · analytics · reports"]
    MODEL --> PRED["modules/prediction.py<br/>Risk Scoring Engine"]
    MOD --> UI["app.py (Streamlit + Plotly)"]
    PRED --> UI
```

---

## 📊 Dataset Information & Attribution

- **Source:** *Medical Appointment No Shows* dataset (Vitória, Espírito Santo, Brazil; April 29 – June 8, 2016) originally published on Kaggle by **Joni Hoppen & Aquarela Analytics**.
- **License:** [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (Attribution-NonCommercial-ShareAlike 4.0 International).
- **Raw Records:** `110,527` → **Cleaned Records:** `110,514` (`8` invalid-age rows removed, `5` negative lead-time rows removed, `0` duplicates, `0` remaining missing values).
- **Class Distribution:** `20.19%` no-show (`1`), `79.81%` attended (`0`) across `62,294` unique anonymized patients.
- **Included Sample:** `data/sample_data.csv` (2,500 stratified cleaned rows) is committed to GitHub so fresh clones work immediately without downloading the full raw CSV.

### Transparency Notes (Operational DB vs. ML Dataset)
1. **No PII:** Patient names and `555`-series phone contacts stored in the demo SQLite DB are fictional.
2. **Department Mapping:** Because the source dataset records clinic `Neighbourhood` rather than clinical specialty, departments are deterministically mapped solely for hospital scheduling simulation. **Department is intentionally excluded from the ML model** so no fabricated features affect predictions.
3. **Rolling Timeline:** Seeded demo appointments span a ~12-month window ending near today (with ~6% upcoming `Scheduled` and ~4% `Cancelled`) so monthly trends and booking filters work realistically. All ML metrics come strictly from the unmodified cleaned Kaggle dataset.

See [`data/README.md`](data/README.md) for the complete column dictionary.

---

## 🗄️ Database Design

SQLite database (`database/meditrack.db`) managed with SQLAlchemy ORM and `PRAGMA foreign_keys=ON`:

```mermaid
erDiagram
    PATIENTS ||--o{ APPOINTMENTS : books
    PATIENTS {
        int id PK
        string patient_code UK
        string name
        int age "CHECK 0..120"
        string gender "CHECK Female/Male/Other"
        string contact
        string neighbourhood
        int scholarship
        int hypertension
        int diabetes
        int alcoholism
        int handicap
        date registration_date
        datetime created_at
    }
    APPOINTMENTS {
        int id PK
        string appointment_code UK
        int patient_id FK "ON DELETE CASCADE"
        string department
        datetime scheduled_date
        date appointment_date
        int sms_received "CHECK 0/1"
        string status "CHECK Scheduled/Completed/No-Show/Cancelled"
        int predicted_no_show
        float no_show_probability "CHECK 0.0..1.0"
        string notes
        datetime created_at
    }
```

---

## 🤖 Machine Learning Workflow & Evaluation

### Strictly Leak-Free Pipeline
1. Clean raw CSV (normalize names, fix source typos `Hipertension`/`Handcap`, remove negative/extreme ages `>100` and negative `lead_days`).
2. Engineer strictly **pre-appointment** features: `age`, `gender`, `lead_days`, `scheduled_hour`, `appointment_weekday`, `is_same_day`, `sms_received`, `scholarship`, `hypertension`, `diabetes`, `alcoholism`, `handicap`, and **prior-day patient history** (`prev_appointments`, `prev_no_shows`, `prior_no_show_rate` aggregated strictly across *earlier calendar days* to prevent same-day target leakage).
3. Stratified 80% / 20% train-test split (`88,411` train / `22,103` test, `random_state=42`).
4. Class imbalance handled with `class_weight="balanced"` (avoiding the ~80% majority-class accuracy trap).
5. Train and evaluate both **Logistic Regression** and **Random Forest Classifier** inside scikit-learn `Pipeline` + `ColumnTransformer` objects.
6. Select best model by **ROC-AUC** (tie-broken by F1-score) and save with `joblib.dump(..., compress=3)`.

### Actual Hold-Out Test Results (`22,103` appointments)

| Model | Selected | Accuracy | Precision | Recall | F1-Score | ROC-AUC | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | No | 0.5687 | 0.3020 | **0.8667** | 0.4479 | 0.7269 | 8,703 | 8,938 | 595 | 3,867 |
| **Random Forest Classifier** | **Yes** | **0.5819** | **0.3064** | 0.8474 | **0.4500** | **0.7387** | 9,080 | 8,561 | 681 | 3,781 |

> **Why is Recall ~85% while Accuracy is ~58%?** With `class_weight="balanced"`, the model deliberately trades some precision (more false-positive reminder flags) to catch ~85% of actual missed appointments—often far better operationally than predicting "everyone attends" (which gets ~80% accuracy but **0% recall**).

### Top Predictive Drivers (Random Forest)
1. `lead_days` (0.3885) — Days between booking and appointment
2. `is_same_day` (0.3371) — Same-day bookings rarely no-show
3. `age` (0.0883)
4. `sms_received` (0.0322)
5. `scheduled_hour` (0.0315)
6. `prior_no_show_rate` (0.0272)

---

## 📁 Project Structure

```text
MediTrack-Healthcare-Analytics/
├── app.py                        # Streamlit entry point, CSS theme, sidebar nav
├── config.py                     # Paths, constants, palette, model feature lists
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
├── .gitignore
├── .streamlit/config.toml        # Light healthcare theme config
│
├── database/
│   ├── __init__.py
│   ├── db.py                     # SQLAlchemy engine, PRAGMA FK listener, seeder
│   └── models.py                 # Patient & Appointment ORM models
│
├── modules/
│   ├── __init__.py
│   ├── ui.py                     # Shared Healthcare SaaS design system (CSS, SVG icons, Plotly theme)
│   ├── validators.py             # Shared input validation functions
│   ├── patients.py               # Patient CRUD + UI (with delete confirmation dialog)
│   ├── appointments.py           # Appointment CRUD/filtering/auto-scoring + UI
│   ├── analytics.py              # SQL + Pandas KPIs/MoM trends/insights + Dashboard & BI UI
│   ├── prediction.py             # Model loader/inference + Risk Estimator & Eval UI
│   └── reports.py                # CSV export builders + Reports & About UI
│
├── ml/
│   ├── __init__.py
│   ├── preprocessing.py          # Cleaning + leak-free feature engineering
│   ├── train_model.py            # Training & model selection
│   ├── evaluate_model.py         # Metrics, ROC curves, feature importances
│   └── saved_model/              # Compressed joblib pipeline, metadata, eval report
│
├── data/
│   ├── README.md                 # Dataset source, license, column dictionary
│   └── sample_data.csv           # Committed 2,500-row stratified sample
│
├── scripts/
│   ├── download_data.py          # Downloads full public Kaggle CSV mirror
│   └── seed_database.py          # Initializes & seeds local SQLite DB
│
├── tests/
│   ├── conftest.py               # Isolated temporary SQLite fixtures
│   ├── test_database.py
│   ├── test_patients.py
│   ├── test_appointments.py
│   ├── test_analytics.py
│   └── test_prediction.py
│
└── assets/screenshots/           # Verified live app screenshots
```

---

## 🚀 Installation & Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/ayushmishra0919-ai/MediTrack-Healthcare-Analytics.git
cd MediTrack-Healthcare-Analytics

# 2. Create and activate a virtual environment (Python 3.10–3.12 recommended)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Download full 110K dataset and retrain ML models
python scripts/download_data.py
python ml/preprocessing.py
python ml/train_model.py

# 5. Initialize & seed local SQLite database (also runs automatically on app launch)
python scripts/seed_database.py

# 6. Start the Streamlit web application
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## ✅ Running Automated Tests

```bash
pytest -v
```

Latest verified test run: **`20 passed in 6.85s`** covering:
- Database initialization, foreign key enforcement, CHECK constraints, and file persistence across connections
- Patient CRUD, search, age bounds, and missing/invalid input rejection
- Appointment booking, invalid patient FK rejection, invalid date ordering, updates, cancellation, and multi-filters
- Dashboard KPI math, monthly/department aggregations, data-driven insights, and CSV export generation
- Data cleaning, duplicate & invalid-row removal, zero same-day leakage verification, model loading, probability bounds `[0, 1]`, and inconsistent input handling

---

## ⚠️ Limitations & Future Improvements

### Known Limitations
- Attendance depends on unrecorded factors such as transportation, weather, clinic wait times, and urgent health events.
- The public dataset represents outpatient visits in Vitória, Brazil (April–June 2016) and would need local retraining before real hospital deployment.
- Predictions are probabilistic scheduling aids, not clinical recommendations.

### Future Improvements
- Add probability calibration (Platt scaling / isotonic regression) and threshold tuning sliders for hospital reminder budgets.
- Add clinic `Neighbourhood` encoding and temporal cross-validation (`TimeSeriesSplit`).
- Add role-based authentication and audit logs for multi-user hospital environments.
- Add automated SMS/email reminder export queues for high-risk upcoming appointments.
- Deploy via Streamlit Community Cloud or Docker with CI running Pytest on GitHub Actions.

---

*Built as a B.Tech Computer Science portfolio project demonstrating Data Analytics, SQL, Machine Learning, Full-Stack Python UI, and Software QA.*
