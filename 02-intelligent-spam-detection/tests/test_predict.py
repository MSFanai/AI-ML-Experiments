import csv
import json

import pytest

from src import predict


@pytest.mark.parametrize(
    "bad", [None, 1, "", "\n ", "\x00", "abc\x01", "\u200b", "x" * 10001]
)
def test_input_validation(bad):
    with pytest.raises(ValueError):
        predict.validate_message(bad)


def test_unusual_inputs(model):
    assert len(predict.predict(model, ["你好 🙂", "x" * 10000, "£50!!!", "a\nb"])) == 4
    assert "spam_probability" not in predict.predict((model[0], None), ["hey"])[0]
    with pytest.raises(ValueError):
        predict.predict(model, [])


def test_cli(monkeypatch, model, capsys):
    monkeypatch.setattr(predict, "load", lambda: model)
    predict.main(["--message", "WIN free cash"])
    response = json.loads(capsys.readouterr().out)
    assert response["classification"] == "spam"
    assert 0.5 < response["spam_probability"] <= 1
    with pytest.raises(SystemExit) as err:
        predict.main(["--message", " "])
    assert err.value.code == 2
    assert "non-empty" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        predict.main(["--csv", "file.csv"])


def test_batch(tmp_path, model, monkeypatch):
    source, output = tmp_path / "in.csv", tmp_path / "out.csv"
    source.write_text(
        'message,id\n"lunch, at home",a\nwin free cash!,b\n=1+1,c', encoding="utf-8-sig"
    )
    monkeypatch.setattr(predict, "load", lambda: model)
    predict.main(["--csv", str(source), "--output", str(output)])
    rows = list(csv.DictReader(output.read_text().splitlines()))
    assert [r["record"] for r in rows] == ["1", "2", "3"]
    assert [r["classification"] for r in rows[:2]] == ["legitimate", "spam"]
    assert "=1+1" not in output.read_text()
    with pytest.raises(FileExistsError):
        predict.batch(model, source, source)


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"text\nhi",
        b"message\n",
        b"message\n  ",
        b"message\nabc,def",
        b"message,message\n1,2",
        b"message\n\xff",
        b'message\n"broken',
    ],
)
def test_batch_fails_before_writing(payload, tmp_path, model):
    path = tmp_path / "in.csv"
    path.write_bytes(payload)
    output = tmp_path / "out.csv"
    with pytest.raises((ValueError, csv.Error)):
        predict.batch(model, path, output)
    assert not output.exists()
