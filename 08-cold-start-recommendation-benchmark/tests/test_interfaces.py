import json

import numpy as np
import pytest

from src import artifact
from src.recommend import recommend, run
from src.train import benchmark, publish

PROFILE = {"ratings": [{"movie_id": 1, "rating": 5}, {"movie_id": 2, "rating": 1}]}


@pytest.mark.parametrize("policy", ["popularity", "content", "hybrid_80_popular", "cf_20"])
def test_model_parity(tmp_path, model, policy):
    path = tmp_path / "model.npz"
    artifact.save(model, policy, path)
    restored, name = artifact.restore(path)
    assert name == policy
    response = recommend(restored, name, PROFILE, 10)
    assert response == recommend(model, policy, PROFILE, 10)
    ids = {r["movie_id"] for r in response["recommendations"]}
    assert len(ids) == 10 and not ids.intersection([1, 2])


@pytest.mark.parametrize("error", ["missing", "broken", "version", "array", "pickle", "field"])
def test_bad_artifacts(tmp_path, model, error):
    path = tmp_path / "model.npz"
    if error == "broken":
        path.write_bytes(b"broken")
    elif error != "missing":
        artifact.save(model, "popularity", path)
        with np.load(path, allow_pickle=False) as archive:
            data = dict(archive)
        if error == "version":
            info = json.loads(data["metadata"].tobytes())
            info["version"] = -1
            data["metadata"] = np.frombuffer(json.dumps(info).encode(), dtype="u1")
        elif error == "array":
            data["popularity"][0] += 1
        elif error == "pickle":
            data["ids"] = np.array([{}], dtype=object)
        else:
            del data["tie"]
        np.savez(path, **data)
    with pytest.raises(ValueError, match="src.train"):
        artifact.restore(path)


@pytest.mark.parametrize("movie,stars", [(True, 5), (1, False), (1, 5.0), ("1", 1), (0, 3),
                                         (121, 4), (1, -1), (2, 6), (1, None)])
def test_invalid_entry(model, movie, stars):
    with pytest.raises(ValueError):
        recommend(model, "content", {"ratings": [{"movie_id": movie, "rating": stars}]}, 5)


@pytest.mark.parametrize("k", [True, 0, -1, 119, 2.5])
def test_invalid_k(model, k):
    with pytest.raises(ValueError):
        recommend(model, "content", PROFILE, k)


@pytest.mark.parametrize("request_text", ["{", "null", "[]", '{"ratings":[],"ratings":[]}',
                                          '{"ratings":{}}', '{"ratings":[{}]}',
                                          json.dumps({"ratings": PROFILE["ratings"] * 2})])
def test_bad_json(tmp_path, model, request_text):
    path = tmp_path / "input.json"
    path.write_text(request_text)
    with pytest.raises(ValueError):
        run(model, "content", path, 5)


def test_batch_and_protected_output(tmp_path, model):
    single = tmp_path / "single.json"
    batch = tmp_path / "batch.json"
    output = tmp_path / "new.json"
    single.write_text(json.dumps(PROFILE))
    batch.write_text(json.dumps([{"ratings": []}, PROFILE]))
    expected = run(model, "content", single, 10)
    run(model, "content", batch, 10, True, output, tmp_path)
    first, second = json.loads(output.read_text())
    assert first["fallback"] and second == expected
    for path in [output, batch, single]:
        before = path.read_bytes()
        with pytest.raises(FileExistsError):
            run(model, "content", batch, 10, True, path, tmp_path)
        assert path.read_bytes() == before
    for path in [None, tmp_path / "data.json", tmp_path / "file.txt", tmp_path / "sub/x.json"]:
        with pytest.raises(ValueError):
            run(model, "content", batch, 10, True, path, tmp_path)


def test_no_eligible_users(dataset):
    dataset.ratings[:, 2] = 2
    report, _ = benchmark(dataset)
    for task, budget in [("users", "5"), ("movies", "all")]:
        section = report[task]
        assert section["test_support"]["eligible"] == 0
        assert section["test"][budget]["random"]["reason"] == "No eligible users"
        assert section["differences"][budget]["delta"] is None


def test_end_to_end(tmp_path, dataset):
    report, model = benchmark(dataset)
    assert report == benchmark(dataset)[0]
    results, path = tmp_path / "results", tmp_path / "models/model.npz"
    publish(report, model, results, path)
    assert len(list((results / "figures").glob("*.png"))) == 4
    saved = json.loads((results / "data.json").read_text())
    assert saved["movies"]["test_support"]["catalog"] == 12
    assert saved["users"]["test_support"]["eligible"] == 2
    fitted, method = artifact.restore(path)
    assert method == saved["users"]["selected"]
    assert recommend(fitted, method, PROFILE, 10) == recommend(model, method, PROFILE, 10)
