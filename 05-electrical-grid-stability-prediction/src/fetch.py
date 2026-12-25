"""Get the original simulation CSV without extracting other archive members."""

import argparse
from hashlib import sha256
from http.client import HTTPException
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
NAME = "Data_for_UCI_named.csv"
CACHE = ROOT / "data" / "raw" / NAME
URL = "https://archive.ics.uci.edu/static/public/471/electrical+grid+stability+simulated+data.zip"


def source_bytes(csv: Path | None = None) -> bytes:
    """An explicit CSV takes precedence and never triggers a download."""
    if csv is not None:
        return csv.read_bytes()
    if CACHE.is_file():
        return CACHE.read_bytes()
    try:
        with urlopen(URL, timeout=30) as response:
            archive = response.read()
        with ZipFile(BytesIO(archive)) as bundle:
            data = bundle.read(NAME)
    except (OSError, HTTPException, BadZipFile, KeyError) as exc:
        raise ValueError(
            f"UCI download failed ({exc}). Extract {NAME} from {URL} "
            f"to data/raw/{NAME} or pass --csv PATH."
        ) from exc

    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=CACHE.parent, delete=False, suffix=".tmp") as tmp:
        tmp.write(data)
    Path(tmp.name).replace(CACHE)
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Read this original CSV offline.")
    args = parser.parse_args()
    try:
        data = source_bytes(args.csv)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"{len(data)} bytes, SHA-256 {sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
