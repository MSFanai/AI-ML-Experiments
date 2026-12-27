"""Validate the source table before publishing a local cache."""
import csv
import hashlib
import io
import json
import sys

import numpy as np
import pandas as pd

from .config import RAW
from .schema import FEATURES, LABELS, NUMERIC, TARGET, check_columns, encode, validate
from .source import MEMBER, TABLE_LIMIT, URL, ZIP_LIMIT, download, unpack

TABLE_SHA256 = "956956c09c1764584fa08acd0f6876475626bcedcd6a6b1f8c492c2e9a2089ea"


def parse(table):
    if not table or len(table) > TABLE_LIMIT or table.lstrip().startswith(b"<"):
        raise ValueError("Expected a CSV table, not HTML or empty/oversized data")
    header = next(csv.reader([table.split(b"\n", 1)[0].decode("utf-8-sig")]))
    if header and header[0] in ("", "Unnamed: 0"):
        header = header[1:]
    check_columns(header, FEATURES + [TARGET])
    frame = pd.read_csv(io.BytesIO(table), float_precision="round_trip")
    encode(frame[TARGET])
    validate(frame[FEATURES])
    return frame


def load(raw=RAW, *, fetch=False):
    path, archive = raw / MEMBER, raw / "rt-iot2022.zip"
    fresh = False
    if path.is_file():
        with path.open("rb") as stream:
            table = stream.read(TABLE_LIMIT + 1)
    else:
        if archive.is_file():
            with archive.open("rb") as stream:
                blob = stream.read(ZIP_LIMIT + 1)
        elif fetch:
            blob = download()
            fresh = True
        else:
            raise FileNotFoundError("Missing RT-IoT2022. Run python -m src.data first.")
        table = unpack(blob)
    frame = parse(table)
    digest = hashlib.sha256(table).hexdigest()
    if digest != TABLE_SHA256:
        raise ValueError("Unexpected table SHA-256. Verify the UCI release and original bytes.")
    if fresh:
        raw.mkdir(parents=True, exist_ok=True)
        temporary = archive.with_suffix(".tmp")
        temporary.write_bytes(blob)
        temporary.replace(archive)
    return frame, {"url": URL, "member": MEMBER, "table_sha256": digest}


def audit(frame):
    y = encode(frame[TARGET])
    return {
        "shape": list(frame.shape), "predictors": len(FEATURES),
        "labels": LABELS, "categories": frame[TARGET].value_counts().to_dict(),
        "classes": np.bincount(y).tolist(), "dtypes": frame.dtypes.astype(str).to_dict(),
        "missing": frame.isna().sum().to_dict(),
        "infinite": int(np.isinf(frame[NUMERIC]).sum().sum()),
        "repeated_raw": int(frame.duplicated().sum()),
        "repeated_without_index": int(frame.duplicated(FEATURES + [TARGET]).sum()),
    }


if __name__ == "__main__":
    try:
        data, source = load(fetch=True)
        print(json.dumps(source | audit(data), indent=2))
    except (OSError, ValueError, csv.Error) as error:
        sys.exit(f"{error}\nProvide data/raw/rt-iot2022.zip or data/raw/RT_IOT2022 (data/README.md).")
