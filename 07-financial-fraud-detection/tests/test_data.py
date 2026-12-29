import hashlib
from email.message import Message
from io import BytesIO
from urllib.error import HTTPError

import pytest

from src import data
from src.config import COLUMNS
from src.schema import read_csv


@pytest.fixture
def mirror(monkeypatch, frame):
    blob = frame.to_csv(index=False).encode()
    monkeypatch.setattr(data, "SHA256", hashlib.sha256(blob).hexdigest())
    monkeypatch.setattr(data, "COUNTS", frame["Class"].value_counts().to_dict())
    monkeypatch.setattr(data.time, "sleep", lambda _: None)
    return blob


class Response(BytesIO):
    def __init__(self, content, mime="text/csv"):
        super().__init__(content)
        self.status = 200
        self.headers = Message()
        self.headers["Content-Type"] = mime
        self.headers["Content-Length"] = str(len(content))

    def geturl(self):
        return data.URL


def test_retry_verify_and_reuse(tmp_path, monkeypatch, mirror):
    calls = []

    def fetch(url, timeout, context):
        assert url == data.URL and timeout > 0 and context.check_hostname
        calls.append(url)
        if len(calls) == 1:
            raise HTTPError(url, 503, "busy", {}, None)
        return Response(mirror)

    monkeypatch.setattr(data, "urlopen", fetch)
    path = tmp_path / "raw" / "creditcard.csv"
    assert data.acquire(path).shape == (400, 31)
    assert path.read_bytes() == mirror
    data.acquire(path)
    path.write_bytes(b"user file")
    with pytest.raises(ValueError, match="SHA-256"):
        data.acquire(path)
    assert path.read_bytes() == b"user file"
    assert len(calls) == 2


@pytest.mark.parametrize("failure", ["html", "digest", "large", "schema", "counts", "network"])
def test_fail_closed(monkeypatch, mirror, tmp_path, failure):
    calls = []

    def fetch(*args, **kwargs):
        calls.append(1)
        if failure == "network":
            raise TimeoutError
        if failure == "html":
            return Response(b"<html>", "text/html")
        return Response(b"not csv" if failure in ("digest", "schema") else mirror)

    if failure == "large":
        monkeypatch.setattr(data, "LIMIT", 50)
    if failure == "schema":
        monkeypatch.setattr(data, "SHA256", hashlib.sha256(b"not csv").hexdigest())
    if failure == "counts":
        monkeypatch.setattr(data, "COUNTS", {})
    monkeypatch.setattr(data, "urlopen", fetch)
    with pytest.raises((ValueError, TimeoutError)):
        data.acquire(tmp_path / "raw.csv")
    assert not list(tmp_path.iterdir())
    assert len(calls) == (3 if failure == "network" else 1)


@pytest.mark.parametrize(("column", "value"), [
    (0, "-1"), (1, "NaN"), (2, ""), (3, "inf"), (-2, "-0.1"),
    (-1, "0.5"), (-1, "2"), (-1, "1.00000000000000001"), (-1, "True"), (-2, "-1e-400"),
])
def test_source_numbers(tmp_path, column, value):
    row = ["0"] * len(COLUMNS)
    row[column] = value
    path = tmp_path / "test.csv"
    path.write_text(",".join(COLUMNS) + "\n" + ",".join(row))
    with pytest.raises(ValueError):
        read_csv(path, source=True)


def test_header_order_and_row_length(tmp_path):
    path = tmp_path / "test.csv"
    for header, size in [(COLUMNS[::-1], 31), (COLUMNS[:-1] + ["Time"], 31),
                         (COLUMNS, 32), (COLUMNS, 30)]:
        path.write_text(",".join(header) + "\n" + ",".join(["0"] * size))
        with pytest.raises(ValueError):
            read_csv(path, source=True)
