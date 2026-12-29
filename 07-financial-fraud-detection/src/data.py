"""Acquire and verify the pinned Worldline / ULB mirror."""
import hashlib
import http.client
import os
import ssl
import tempfile
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from .config import COUNTS, RAW, SHA256, URL
from .schema import read_csv

LIMIT = 180 * 1024**2


def verify(path):
    if path.stat().st_size > LIMIT:
        raise ValueError("CSV exceeds the size limit.")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != SHA256:
        raise ValueError("SHA-256 mismatch. Check the original mirror file.")
    frame = read_csv(path, source=True)
    if frame["Class"].value_counts().to_dict() != COUNTS:
        raise ValueError("Unexpected source class counts.")
    return frame


def download(stream):
    with urlopen(URL, timeout=45, context=ssl.create_default_context()) as response:
        if response.geturl() != URL or response.status != 200:
            raise ValueError("Unexpected download source or response.")
        if response.headers.get_content_type() == "text/html":
            raise ValueError("Expected CSV, received HTML.")
        while chunk := response.read(1024**2):
            if stream.tell() + len(chunk) > LIMIT:
                raise ValueError("Download exceeds the size limit.")
            stream.write(chunk)
        size = response.headers.get("Content-Length")
        if size and stream.tell() != int(size):
            raise http.client.IncompleteRead(b"")


def acquire(path=RAW):
    if path.exists():
        return verify(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as f:
            temp = Path(f.name)
        try:
            with temp.open("wb") as stream:
                download(stream)
            frame = verify(temp)
            # Publish atomically without replacing a file created during download.
            os.link(temp, path)
            return frame
        except (URLError, TimeoutError, ConnectionError, http.client.IncompleteRead) as exc:
            if isinstance(exc, HTTPError) and exc.code not in (408, 429, 500, 502, 503, 504):
                raise
            if attempt == 2 or isinstance(getattr(exc, "reason", None), ssl.SSLError):
                raise
            time.sleep(2 ** attempt)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        data = acquire()
        print("Verified SHA-256", SHA256, data.shape, data["Class"].value_counts().to_dict())
    except (OSError, ValueError, http.client.HTTPException) as error:
        raise SystemExit(f"Source verification failed: {error}") from None
