"""Download a pinned snapshot and validate every record before splitting."""

import hashlib
import io
import unicodedata
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

from .config import ARCHIVE

URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
SHA256 = "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3"


def acquire(path=ARCHIVE):
    """Verify downloads and cached bytes before opening any archive member."""
    cached = path.exists()
    if cached:
        data = path.read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            data = response.read(1_000_000)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("UCI checksum mismatch. Inspect the archive before retrying.")
    with ZipFile(io.BytesIO(data)) as archive:
        payload = archive.read("SMSSpamCollection")
    if not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return payload


def normalize(text):
    """Use the same deterministic key for deduplication and vectorization."""
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def validate(payload):
    try:
        lines = payload.decode("utf-8-sig").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError("Expected UTF-8 SMS data.") from exc

    records = []
    for number, line in enumerate(lines, 1):
        parts = line.split("\t")
        if len(parts) != 2 or parts[0] not in {"ham", "spam"}:
            raise ValueError(f"Invalid structure or label at line {number}.")
        key = normalize(parts[1])
        if not key or "\x00" in key:
            raise ValueError(f"Empty or invalid message at line {number}.")
        records.append((parts[0], parts[1], key))

    frame = pd.DataFrame(records, columns=["label", "message", "key"])
    conflicts = (frame.groupby("key").label.nunique() > 1).sum()
    if conflicts:
        raise ValueError(f"Conflicting labels for {conflicts} normalized messages.")
    if frame.label.nunique() != 2:
        raise ValueError("Both ham and spam are required.")

    unique = frame.drop_duplicates("key").reset_index(drop=True)
    audit = {
        "rows": len(frame),
        "missing": int(frame.isna().sum().sum()),
        "conflicting_keys": int(conflicts),
        "raw_counts": frame.label.value_counts().to_dict(),
        "exact_repeats": int(frame.message.duplicated().sum()),
        "removed_including_normalized": len(frame) - len(unique),
        "unique_counts": unique.label.value_counts().to_dict(),
    }
    return unique.drop(columns="key"), audit


if __name__ == "__main__":
    try:
        print(validate(acquire())[1])
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Data error: {exc}") from exc
