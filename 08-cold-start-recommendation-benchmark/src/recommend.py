"""Local single and batch recommendations for synthetic or private profiles."""

import argparse
import json
from pathlib import Path

import numpy as np

from .artifact import restore
from .config import RESULTS
from .ranking import top_indices, user_scores


def recommend(model, method, profile, k):
    if type(k) is not int or k <= 0:
        raise ValueError("top-k must be a positive integer")
    if not isinstance(profile, dict) or profile.keys() != {"ratings"}:
        raise ValueError("Expected a profile containing only ratings")
    ratings = profile["ratings"]
    if not isinstance(ratings, list):
        raise ValueError("ratings must be a list")
    seen, rows = set(), []
    for row in ratings:
        if not isinstance(row, dict) or row.keys() != {"movie_id", "rating"}:
            raise ValueError("Each entry needs movie_id and rating")
        movie, stars = row["movie_id"], row["rating"]
        if type(movie) is not int or not 1 <= movie <= 1682 or movie in seen:
            raise ValueError("Invalid or duplicate movie ID")
        if type(stars) is not int or not 1 <= stars <= 5:
            raise ValueError("Ratings must be integers from 1 to 5")
        seen.add(movie)
        rows.append((movie, stars))
    if k > len(model.ids) - len(rows):
        raise ValueError("Insufficient unseen candidates")
    history = np.array(rows, dtype=np.int64).reshape(-1, 2)
    available, signals = user_scores(model, history, [method])
    scores, fallback = signals[method]
    order = top_indices(scores, model.tie[available], k)
    return dict(method=method, fallback=bool(fallback), recommendations=[
        dict(movie_id=int(model.ids[available[i]]), score=float(scores[i])) for i in order
    ])


def unique_fields(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return dict(pairs)


def run(model, method, source, k, batch=False, output=None, results=RESULTS):
    with source.open("rb") as stream:
        data = stream.read(1_048_577)
    if len(data) > 1_048_576:
        raise ValueError("Request exceeds 1 MiB")
    request = json.loads(data.decode("utf-8"), object_pairs_hook=unique_fields)
    if not batch:
        if output is not None:
            raise ValueError("--output is for batches only")
        return recommend(model, method, request, k)
    if not isinstance(request, list) or not request:
        raise ValueError("Batch must be a nonempty array of profiles")
    if output is None or output.resolve().parent != results.resolve() or (
            output.suffix != ".json" or output.name.lower() == "data.json"
            or ":" in output.name or output.is_symlink()):
        raise ValueError("Choose a fresh .json file directly under results, excluding data.json")
    if len(request) * k > 100_000:
        raise ValueError("Batch exceeds 100,000 recommendations")
    responses = [recommend(model, method, profile, k) for profile in request]
    results.mkdir(exist_ok=True, parents=True)
    encoded = json.dumps(responses, indent=2, allow_nan=False)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(encoded)
    return responses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--json", type=Path)
    group.add_argument("--batch", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()
    try:
        model, method = restore()
        response = run(model, method, args.json or args.batch, args.top_k,
                       args.batch is not None, args.output)
        if args.batch:
            print(f"Saved {len(response)} profiles")
        else:
            print(json.dumps(response, indent=2, allow_nan=False))
    except (ValueError, OSError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
