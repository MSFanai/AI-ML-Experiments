"""Bounded HTTPS acquisition and in-memory archive handling."""
import http.client
import io
import ssl
import time
import urllib.request
import zipfile
import zlib

URL = "https://archive.ics.uci.edu/static/public/942/rt-iot2022.zip"
MEMBER = "RT_IOT2022"
ZIP_LIMIT = 12 * 1024**2
TABLE_LIMIT = 100 * 1024**2


def unpack(blob):
    if len(blob) > ZIP_LIMIT:
        raise ValueError("Oversized UCI archive")
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            matches = [m for m in archive.infolist() if m.filename in (MEMBER, MEMBER + ".csv")]
            if len(matches) != 1 or not 0 < matches[0].file_size <= TABLE_LIMIT:
                raise ValueError("Expected exactly one bounded RT_IOT2022 table")
            return archive.read(matches[0])
    except (zipfile.BadZipFile, RuntimeError, EOFError, zlib.error) as exc:
        raise ValueError("Invalid UCI ZIP or corrupt table") from exc


def download():
    context = ssl.create_default_context()
    for attempt in range(3):
        try:
            with urllib.request.urlopen(URL, timeout=45, context=context) as response:
                if (response.status != 200 or not response.url.startswith("https://")
                        or response.headers.get_content_type() == "text/html"):
                    raise ValueError("Expected HTTPS 200 ZIP from UCI")
                blob = response.read(ZIP_LIMIT + 1)
                if not blob.startswith(b"PK") or len(blob) > ZIP_LIMIT:
                    raise ValueError("Invalid or oversized UCI response")
                return blob
        except (OSError, http.client.HTTPException) as exc:
            if attempt == 2:
                raise OSError(f"UCI download failed after 3 attempts: {exc}") from exc
            time.sleep(2 ** attempt)
