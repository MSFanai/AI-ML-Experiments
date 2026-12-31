"""One local, versioned numeric artifact. No training histories or pickles."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile

import numpy as np

from .config import MODEL, SEED, USER_GRID
from .data import SHA256
from .ranking import UserModel

VERSION = 1
MAX_SIZE = 26 * 1024**2
FIELDS = ("ids", "genres", "popularity", "tie", "similarity")


def metadata(method, arrays):
    digest = hashlib.sha256()
    for name in FIELDS:
        digest.update(arrays[name].tobytes())
    n, weights = USER_GRID[method]
    return dict(version=VERSION, seed=SEED, release=SHA256, method=method,
                neighbors=n, weights=list(weights), checksum=digest.hexdigest())


def save(model, method, path=MODEL):
    n = USER_GRID[method][0]
    arrays = dict(ids=model.ids.astype("<i8"), genres=model.genres.astype("<f8"),
                  popularity=model.popularity.astype("<i8"), tie=model.tie.astype("<i8"),
                  similarity=model.similarities[n] if n else np.empty((0, 0)))
    encoded = json.dumps(metadata(method, arrays), allow_nan=False).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        with temp.open("wb") as stream:
            np.savez(stream, **arrays, metadata=np.frombuffer(encoded, dtype="u1"))
        restore(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def read_arrays(path):
    expected = {f"{name}.npy" for name in (*FIELDS, "metadata")}
    if path.stat().st_size > MAX_SIZE:
        raise ValueError("Oversized model")
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(expected):
            raise ValueError("Unexpected model fields")
        for member in archive.infolist():
            if member.file_size > MAX_SIZE or member.compress_type != 0:
                raise ValueError("Invalid model member")
            # Reject oversized shapes before NumPy allocates any array.
            with archive.open(member) as stream:
                if np.lib.format.read_magic(stream) != (1, 0):
                    raise ValueError("Unsupported NPY version")
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                if (len(shape) > 2 or any(d < 0 or d > 1682 for d in shape)
                        or dtype.str not in ("<i8", "<f8", "|u1")):
                    raise ValueError("Invalid array header")
    with np.load(path, allow_pickle=False) as bundle:
        return dict(bundle)


def restore(path=MODEL):
    try:
        arrays = read_arrays(path)
        raw = arrays.pop("metadata")
        if raw.dtype != np.uint8 or raw.ndim != 1:
            raise ValueError("Invalid metadata encoding")
        info = json.loads(raw.tobytes())
        method = info["method"]
        if info != metadata(method, arrays):
            raise ValueError("Metadata or checksum mismatch")
        ids, genres, pop, tie, sim = (arrays[name] for name in FIELDS)
        size = len(ids)
        n = USER_GRID[method][0]
        if (not size or ids.shape != (size,) or pop.shape != ids.shape or tie.shape != ids.shape
                or genres.shape != (size, 18) or sim.shape != ((size, size) if n else (0, 0))
                or any(x.dtype != np.int64 for x in (ids, pop, tie))
                or any(x.dtype != np.float64 for x in (genres, sim))
                or ids[0] < 1 or ids[-1] > 1682 or np.any(np.diff(ids) <= 0)
                or not np.array_equal(np.sort(tie), np.arange(size))
                or np.any((pop < 0) | (pop > 943))
                or not all(np.all((x >= 0) & (x <= 1)) for x in (genres, sim))
                or np.any(sim.diagonal()) or np.any(np.count_nonzero(sim, axis=1) > n)):
            raise ValueError("Invalid model contents")
        return UserModel(ids, genres, pop, tie, {n: sim} if n else {}), method
    except (OSError, BadZipFile, ValueError, EOFError, TypeError, KeyError,
            IndexError, OverflowError, RuntimeError, RecursionError) as exc:
        raise ValueError("Missing, corrupt or incompatible model. Run python -m src.train") from exc
