from __future__ import annotations

import numpy as np
import pytest
from numpy.polynomial.legendre import legval
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from topogeoml import AlgebraicRelationFeatures


def _curves() -> tuple[np.ndarray, np.ndarray]:
    theta = (np.arange(257) + 0.3) * 2 * np.pi / 257
    u = np.column_stack((np.cos(theta), np.sin(theta)))
    return 0.55 * u, 0.55 * np.sign(u) * np.sqrt(np.abs(u))


def test_circle_quartic_onset() -> None:
    ring, square = _curves()
    f = AlgebraicRelationFeatures(max_degree=4, squared_tolerances=(1e-12,))
    np.testing.assert_array_equal(f.fit_transform([ring, square]), [[0, 1, 3, 6], [0, 0, 0, 1]])


@pytest.mark.parametrize("n", [5, 60])
def test_direct_svd_reference(n: int) -> None:
    x = np.random.default_rng(112).uniform(-1, 1, (n, 2))
    grid = (1e-8, 1e-3, 0.1)
    expected = []
    for degree in range(1, 5):
        cols = []
        for i in range(degree + 1):
            for j in range(degree + 1 - i):
                a = legval(x[:, 0], np.eye(i + 1)[i])
                b = legval(x[:, 1], np.eye(j + 1)[j])
                cols.append(a * b * np.sqrt((2 * i + 1) * (2 * j + 1)) / 2)
        sv = np.linalg.svd(np.column_stack(cols) / np.sqrt(n), compute_uv=False)
        expected.extend(len(cols) - len(sv) + np.count_nonzero(sv**2 <= t) for t in grid)
    f = AlgebraicRelationFeatures(max_degree=4, squared_tolerances=grid)
    np.testing.assert_array_equal(f.fit_transform([x]), [expected])


def test_point_permutation_duplication_and_batch_independence() -> None:
    ring, square = _curves()
    f = AlgebraicRelationFeatures().fit([ring])
    a = f.transform([square, ring])
    b = f.transform([square[::-1], np.tile(ring, (3, 1))])
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a[0], f.transform([square])[0])
    assert a.shape == (2, 174)
    assert a.dtype == np.int64
    assert np.all(np.diff(a.reshape(2, 6, 29), axis=2) >= 0)
    assert f.transform([]).shape == (0, 174)


def test_sklearn_clone_pipeline_and_fit_state() -> None:
    ring, square = _curves()
    f = AlgebraicRelationFeatures()
    with pytest.raises(NotFittedError):
        f.transform([ring])
    pipe = make_pipeline(clone(f), LogisticRegression())
    data = [ring, square, ring * 0.99, square * 0.99]
    pipe.fit(data, [0, 1, 0, 1])
    assert pipe.predict([ring, square]).tolist() == [0, 1]


@pytest.mark.parametrize("degree", [0, 17, True, 2.5])
def test_invalid_degree(degree: int) -> None:
    with pytest.raises(ValueError, match="max_degree"):
        AlgebraicRelationFeatures(max_degree=degree).fit([np.zeros((2, 2))])


@pytest.mark.parametrize("grid", [(), (0.0,), (np.nan,), (np.inf,), (1.0, 1.0), (1.0, 0.1)])
def test_invalid_grid(grid: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="squared_tolerances"):
        AlgebraicRelationFeatures(squared_tolerances=grid).fit([np.zeros((2, 2))])


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((0, 2)),
        np.zeros((2, 3)),
        np.ones(2),
        np.full((1, 2), 2.0),
        np.full((1, 2), np.nan),
        np.full((1, 2), 0.5j),
        np.full((1, 2), "1"),
    ],
)
def test_invalid_cloud(bad: np.ndarray) -> None:
    f = AlgebraicRelationFeatures()
    with pytest.raises(ValueError, match="cloud"):
        f.fit([bad])
    f.fit([np.zeros((2, 2))])
    with pytest.raises(ValueError, match="cloud"):
        f.transform([bad])


def test_fit_rejects_empty_batch() -> None:
    with pytest.raises(ValueError, match="at least one cloud"):
        AlgebraicRelationFeatures().fit([])
