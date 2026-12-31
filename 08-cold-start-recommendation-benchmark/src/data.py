"""Fetch a fixed MovieLens release, validating bytes and records before caching."""

import hashlib
import json
import ssl
import time
from collections import Counter
from dataclasses import dataclass
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import HTTPRedirectHandler, HTTPSHandler, build_opener
from zipfile import BadZipFile, ZipFile

import certifi
import numpy as np

from .config import ARCHIVE

URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
PUBLISHER_MD5 = "0e33842e24a9c977be4e0107933c0723"
SHA256 = "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"
MAX_BYTES = 8 * 1024**2
LIMITS = {"u.data": 4 * 1024**2, "u.item": 512 * 1024}


@dataclass(frozen=True)
class Dataset:
    ratings: np.ndarray  # user, movie, rating, timestamp
    genres: np.ndarray   # indexed by movie ID, column 0 is "unknown"
    movies: np.ndarray
    audit: dict


def integers(fields):
    if not all(f.isascii() and f.isdecimal() and len(f) <= 18 for f in fields):
        raise ValueError("Expected unsigned integer fields")
    return [int(f) for f in fields]


def parse(ratings, items):
    """Structural checks shared by small fixtures and the full release."""
    flags = np.zeros((1683, 19), dtype=np.uint8)
    movies, titles = set(), Counter()
    for line in items.decode("latin-1").splitlines():
        fields = line.split("|")
        if len(fields) != 24:
            raise ValueError("Expected 24 movie fields")
        movie, = integers(fields[:1])
        if not 1 <= movie <= 1682 or movie in movies:
            raise ValueError("Invalid or duplicate movie key")
        if any(f not in ("0", "1") for f in fields[5:]):
            raise ValueError("Invalid genre flag")
        flags[movie] = integers(fields[5:])
        movies.add(movie)
        titles[fields[1]] += 1

    rows, pairs = [], set()
    for line in ratings.decode("ascii").splitlines():
        fields = line.split("\t")
        if len(fields) != 4:
            raise ValueError("Expected four rating fields")
        u, m, r, t = integers(fields)
        if not (1 <= u <= 943 and m in movies and 1 <= r <= 5 and t > 0):
            raise ValueError("Invalid rating or unknown movie")
        if (u, m) in pairs:
            raise ValueError("Duplicate user/movie pair")
        pairs.add((u, m))
        rows.append((u, m, r, t))
    if not rows:
        raise ValueError("Empty ratings")
    ids = np.array(sorted(movies))
    rows = np.array(rows, dtype=np.int64)
    audit = dict(ratings=len(rows), users=len(np.unique(rows[:, 0])), movies=len(ids),
                 rated_movies=len(np.unique(rows[:, 1])),
                 zero_genre=int((flags[ids].sum(axis=1) == 0).sum()),
                 unknown_flag=int(flags[ids, 0].sum()),
                 no_known_genre=int((flags[ids, 1:].sum(axis=1) == 0).sum()),
                 repeated_titles=sum(n > 1 for n in titles.values()),
                 extra_title_rows=len(ids) - len(titles))
    return Dataset(rows, flags, ids, audit)


def read_members(path):
    """Read only the two required files. ZipFile checks CRC on full reads."""
    contents = {}
    with ZipFile(path) as archive:
        for name, limit in LIMITS.items():
            matches = [i for i in archive.infolist() if i.filename == "ml-100k/" + name]
            if len(matches) != 1 or matches[0].file_size > limit:
                raise ValueError(f"Missing, duplicate or oversized {name}")
            with archive.open(matches[0]) as member:
                data = member.read(limit + 1)
            if len(data) != matches[0].file_size:
                raise ValueError(f"Unexpected size for {name}")
            contents[name] = data
    return parse(contents["u.data"], contents["u.item"])


def validate(path):
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("Archive exceeds size limit")
    if hashlib.md5(data, usedforsecurity=False).hexdigest() != PUBLISHER_MD5:
        raise ValueError("GroupLens MD5 mismatch")
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise ValueError("Pinned SHA-256 mismatch")
    dataset = read_members(path)
    expected = dict(ratings=100000, users=943, movies=1682, rated_movies=1682)
    if any(dataset.audit[k] != n for k, n in expected.items()):
        raise ValueError("Unexpected MovieLens 100K dimensions")
    return dataset


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def download(stream):
    context = ssl.create_default_context(cafile=certifi.where())
    opener = build_opener(NoRedirect(), HTTPSHandler(context=context))
    with opener.open(URL, timeout=30) as response:
        while chunk := response.read(65536):
            if stream.tell() + len(chunk) > MAX_BYTES:
                raise ValueError("Download exceeds size limit")
            stream.write(chunk)


def load(path=ARCHIVE):
    if path.exists():
        try:
            return validate(path)
        except (OSError, ValueError, BadZipFile) as exc:
            raise ValueError(f"Cache preserved ({exc}). Move {path.name} aside and "
                             "rerun python -m src.data") from exc

    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        temp = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                temp = Path(stream.name)
                download(stream)
            dataset = validate(temp)
            # Atomic, same-volume publication. Never replace a concurrent cache.
            path.hardlink_to(temp)
            return dataset
        except (OSError, HTTPException, ValueError, BadZipFile) as exc:
            if attempt == 2 or path.exists():
                raise RuntimeError(f"Could not cache {URL}: {exc}. See data/README.md") from exc
            time.sleep(2**attempt)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)


if __name__ == "__main__":
    print(json.dumps(dict(load().audit, sha256=SHA256, publisher_md5=PUBLISHER_MD5), indent=2))
