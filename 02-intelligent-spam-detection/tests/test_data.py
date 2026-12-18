import pytest

from src.data_loader import acquire, normalize, validate
from src.preprocessing import features


def test_normalization_and_duplicates():
    text = "  ＷＩＮ\t £50!  https://example.invalid  "
    assert normalize(text) == "win £50! https://example.invalid"
    raw = b"\xef\xbb\xbfham\tHi\r\nham\tHi\nham\t HI \nspam\tWin"
    data, audit = validate(raw)
    assert data.message.tolist() == ["Hi", "Win"]
    assert audit["exact_repeats"] == 1
    assert audit["removed_including_normalized"] == 2
    assert audit["unique_counts"] == {"ham": 1, "spam": 1}


@pytest.mark.parametrize(
    "bad",
    [
        b"spam hi",
        b"invalid\thi",
        b"\thi",
        b"spam\t  ",
        b"spam\t\x00",
        b"ham\t\xff",
        b"spam\ta\tb",
        b"",
    ],
)
def test_bad_record_rejected(bad):
    with pytest.raises(ValueError):
        validate(b"ham\tHi\nspam\tWin\n" + bad + b"\n")


def test_conflicts_and_missing_class():
    with pytest.raises(ValueError, match="Conflicting"):
        validate(b"ham\tbuy  now\nspam\t BUY NOW")
    with pytest.raises(ValueError, match="Both"):
        validate(b"ham\tHi")


def test_cache_tampering(tmp_path):
    path = tmp_path / "sms.zip"
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="checksum"):
        acquire(path)


def test_train_only_vocabulary():
    texts = ["FREE £50! https://example.invalid", "Free £50! https://example.invalid"]
    transform = features("words+chars").fit(texts)
    names = set(transform.get_feature_names_out())
    assert {
        "word__!",
        "word__£",
        "word__50",
        "word__https",
        "word__free £",
        "char__fre",
    } <= names
    assert (transform.transform(texts[:1]) != transform.transform(texts[1:])).nnz == 0
    transform.transform(["unseen", "unseen"])
    assert "word__unseen" not in transform.get_feature_names_out()
    with pytest.raises(ValueError):
        features("unknown")
