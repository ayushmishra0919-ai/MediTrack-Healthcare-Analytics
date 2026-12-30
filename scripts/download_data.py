"""Download the public Brazil Medical Appointment No-Shows dataset."""

from pathlib import Path
import sys
import urllib.request

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config import DATASET_URLS, RAW_DATA_PATH


def download_dataset(target_path: Path = RAW_DATA_PATH) -> Path:
    """Download the dataset from the first reachable verified public mirror."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists() and target_path.stat().st_size > 1_000_000:
        print(f"Dataset already exists at {target_path} ({target_path.stat().st_size:,} bytes).")
        return target_path

    last_error = None
    for url in DATASET_URLS:
        try:
            print(f"Attempting download from: {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "MediTrack-Setup/1.0"})
            with urllib.request.urlopen(req, timeout=60) as response:
                data = response.read()
            if len(data) < 1_000_000 or b"PatientId" not in data[:500]:
                raise ValueError("Downloaded file does not match expected Medical Appointment No-Shows CSV.")
            target_path.write_bytes(data)
            print(f"Successfully downloaded {len(data):,} bytes to {target_path}")
            return target_path
        except Exception as exc:
            print(f"Failed from {url}: {exc}")
            last_error = exc

    raise RuntimeError(f"Could not download dataset from any mirror. Last error: {last_error}")


if __name__ == "__main__":
    download_dataset()
