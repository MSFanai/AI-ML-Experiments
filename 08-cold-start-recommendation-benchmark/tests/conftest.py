import numpy as np
import pytest

from src.data import Dataset
from src.ranking import fit_users


@pytest.fixture
def dataset():
    movies = np.arange(1, 121)
    flags = np.zeros((121, 19), dtype=np.uint8)
    flags[movies, 1 + movies % 6] = 1
    flags[10] = 0
    rows = np.array([(u, m, 1 + (u + m) % 5, 10 + m // 3)
                     for u in range(1, 21) for m in movies])
    return Dataset(rows, flags, movies, {"ratings": len(rows)})


@pytest.fixture
def model(dataset):
    return fit_users(dataset.ratings, dataset.genres)
