import hashlib
import io
from zipfile import BadZipFile, ZipFile

import pytest

from src import data

ROW = b"1\t1\t4\t1\n"


def item(movie=1, flag="0"):
    return (f"{movie}|Caf\xe9|||url|{flag}" + "|0" * 18 + "\n").encode("latin-1")


def archive(path, names=("u.data", "u.item")):
    with ZipFile(path, "w") as z:
        for name in names:
            z.writestr("ml-100k/" + name, ROW if name == "u.data" else item())
        z.writestr("../ignored", b"never extracted")


def test_audit():
    d = data.parse(ROW, item() + item(2, "1"))
    assert d.audit["repeated_titles"] == d.audit["zero_genre"] == 1
    assert d.audit["unknown_flag"] == 1 and d.audit["no_known_genre"] == 2


@pytest.mark.parametrize("row", [b"", ROW*2, b"1\t1\t4", b"1\t1\t4.0\t1",
                                 b"0\t1\t4\t1", b"944\t1\t4\t1", b"1\t2\t4\t1",
                                 b"1\t1\t0\t1", b"1\t1\t6\t1", b"1\t1\t4\t0"])
def test_bad_ratings(row):
    with pytest.raises(ValueError):
        data.parse(row, item())


@pytest.mark.parametrize("items", [item(0), item(1683), item()*2, item(flag="2"),
                                   item(flag="x"), b"1|short"])
def test_bad_metadata(items):
    with pytest.raises(ValueError):
        data.parse(ROW, items)


def test_only_expected_members(tmp_path, monkeypatch):
    path = tmp_path / "tiny.zip"
    archive(path)
    assert data.read_members(path).audit["movies"] == 1
    assert list(tmp_path.iterdir()) == [path]
    with pytest.raises(ValueError, match="MD5"):
        data.validate(path)
    monkeypatch.setattr(data, "PUBLISHER_MD5", hashlib.md5(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="SHA-256"):
        data.validate(path)
    monkeypatch.setattr(data, "SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="dimensions"):
        data.validate(path)
    monkeypatch.setitem(data.LIMITS, "u.item", 1)
    with pytest.raises(ValueError, match="oversized"):
        data.read_members(path)


def test_missing_duplicate_and_corrupt(tmp_path):
    path = tmp_path / "tiny.zip"
    archive(path, ["u.item"])
    with pytest.raises(ValueError):
        data.read_members(path)
    with pytest.warns(UserWarning):
        archive(path, ["u.data", "u.data", "u.item"])
    with pytest.raises(ValueError):
        data.read_members(path)
    archive(path)
    path.write_bytes(path.read_bytes().replace(ROW, ROW.replace(b"4", b"3")))
    with pytest.raises(BadZipFile):
        data.read_members(path)


def test_cache_and_atomic_placement(tmp_path, monkeypatch):
    path = tmp_path / "raw" / "tiny.zip"
    monkeypatch.setattr(data, "download", lambda stream: archive(stream))
    monkeypatch.setattr(data, "validate", data.read_members)
    original = data.load(path)
    monkeypatch.setattr(data, "download", lambda _: pytest.fail("network"))
    assert data.load(path).audit == original.audit
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="preserved"):
        data.load(path)
    assert path.read_bytes() == b"broken"


def test_failed_download_retries_and_cleanup(tmp_path, monkeypatch):
    attempts = []

    def fail(stream):
        attempts.append(1)
        stream.write(b"partial")
        raise TimeoutError

    monkeypatch.setattr(data, "download", fail)
    monkeypatch.setattr(data.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="README"):
        data.load(tmp_path / "bad.zip")
    assert len(attempts) == 3 and not list(tmp_path.iterdir())


def test_download_limit(tmp_path, monkeypatch):
    class FakeOpener:
        def open(self, url, timeout):
            assert url.startswith("https://") and timeout > 0
            return io.BytesIO(b"large")

    monkeypatch.setattr(data, "build_opener", lambda *_: FakeOpener())
    monkeypatch.setattr(data, "MAX_BYTES", 4)
    with pytest.raises(ValueError, match="limit"):
        data.download(io.BytesIO())
