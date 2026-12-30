"""Initialize and seed the local SQLite database idempotently."""

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from database.db import init_db, seed_database_if_empty


if __name__ == "__main__":
    init_db()
    result = seed_database_if_empty()
    print(f"Database ready: {result}")
