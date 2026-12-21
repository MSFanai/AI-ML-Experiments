import csv

import pytest

from src.predict import batch, predict, predict_one


@pytest.mark.parametrize("body", [
    "", "message\n", "body\nhello", "message,message\nhi,hi", "message\n   ",
    'message\n"unfinished', "message\nfoo,bar", "message\n\n", "message\n" + "a" * 2001,
])
def test_invalid_csv(tmp_path, body, bundle):
    source, target = tmp_path / "input.csv", tmp_path / "out.csv"
    source.write_text(body, encoding="utf-8")
    with pytest.raises((ValueError, csv.Error)):
        batch(source, target, bundle)
    assert not target.exists()


def test_batch_order_privacy_and_overwrite(tmp_path, bundle):
    source, target = tmp_path / "input.csv", tmp_path / "out.csv"
    source.write_text('id,message\n=1+2,"please, cancel my order"\n2,recover my password',
                      encoding="utf-8-sig")
    assert batch(source, target, bundle) == 2
    with target.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["row"] for row in rows] == ["1", "2"]
    assert [row["category"] for row in rows] == ["ORDER", "ACCOUNT"]
    assert "message" not in rows[0] and "id" not in rows[0]
    with pytest.raises(FileExistsError):
        batch(source, target, bundle)


@pytest.mark.parametrize("item", ["", " ", None, {}, 55, "x" * 2001])
def test_prediction_validation(item, bundle):
    with pytest.raises(ValueError):
        predict_one(item, bundle)


def test_empty_batch(bundle):
    with pytest.raises(ValueError):
        predict([], bundle)
