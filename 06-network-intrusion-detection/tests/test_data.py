import hashlib
import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from src import data, source
from src.schema import FEATURES, LABELS, TARGET, encode
from src.source import MEMBER, unpack


def test_explicit_mapping():
    benign = ["MQTT_Publish", "Thing_Speak", "Wipro_bulb"]
    attacks = ["ARP_poisioning", "DOS_SYN_Hping", "DDOS_Slowloris", "NMAP_TCP_scan",
               "NMAP_OS_DETECTION", "NMAP_XMAS_TREE_SCAN", "NMAP_UDP_SCAN",
               "NMAP_FIN_SCAN", "Metasploit_Brute_Force_SSH"]
    assert set(LABELS) == set(benign + attacks)
    assert encode(pd.Series(benign + attacks)).tolist() == [0] * 3 + [1] * 9


@pytest.mark.parametrize("label", ["", None, np.nan, "unverified", "Thing_speak"])
def test_unresolved_labels_stop(label):
    with pytest.raises(ValueError, match="Attack_type"):
        encode(pd.Series(["Wipro_bulb", label]))


def zipped(members):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        for name, table in members.items():
            archive.writestr(name, table)
    return stream.getvalue()


@pytest.mark.parametrize("blob", [b"<html>", b"PK", zipped({"../RT_IOT2022": b"x"}),
                                  zipped({MEMBER: b"x", MEMBER + ".csv": b"y"})])
def test_bad_archives(blob):
    with pytest.raises(ValueError):
        unpack(blob)


def test_download_is_bounded_and_verified(monkeypatch):
    attempts = []

    def offline(url, *, timeout, context):
        assert url.startswith("https://") and 0 < timeout <= 45
        assert context.check_hostname and context.verify_mode == source.ssl.CERT_REQUIRED
        attempts.append(url)
        raise TimeoutError("fixture timeout")

    monkeypatch.setattr(source.urllib.request, "urlopen", offline)
    monkeypatch.setattr(source.time, "sleep", lambda _: None)
    with pytest.raises(OSError, match="3 attempts"):
        source.download()
    assert attempts == [source.URL] * 3


def test_cache_only_validated_table(flows, tmp_path, monkeypatch):
    table = flows.to_csv().encode()
    monkeypatch.setattr(data, "download", lambda: zipped({MEMBER: b"<html>"}))
    with pytest.raises(ValueError, match="HTML"):
        data.load(tmp_path, fetch=True)
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(data, "download", lambda: zipped({MEMBER: table, "../other": b"unused"}))
    with pytest.raises(ValueError, match="SHA-256"):
        data.load(tmp_path, fetch=True)
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(data, "TABLE_SHA256", hashlib.sha256(table).hexdigest())
    cached, _ = data.load(tmp_path, fetch=True)
    assert len(list(tmp_path.iterdir())) == 1
    monkeypatch.setattr(data, "download", lambda: pytest.fail("unexpected download"))
    pd.testing.assert_frame_equal(cached, data.load(tmp_path, fetch=True)[0])
    (tmp_path / MEMBER).write_bytes(table)
    pd.testing.assert_frame_equal(cached, data.load(tmp_path)[0])


def test_schema_and_leakage(flows):
    assert len(set(FEATURES)) == 83
    assert not set(FEATURES).intersection([TARGET, "Unnamed: 0", "split", "binary", "filename"])
    for bad in (flows.drop(columns=TARGET), flows.assign(split=1), flows.assign(binary=0),
                flows.assign(flow_duration=np.inf), flows.assign(flow_duration="invalid"),
                flows.rename(columns={"proto": "service"}), flows.assign(Attack_type=None)):
        with pytest.raises(ValueError):
            data.parse(bad.to_csv(index=False).encode())
