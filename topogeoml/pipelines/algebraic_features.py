"""Optional polynomial-relation features for bounded planar point clouds.

Independent implementation of the empirical count signature in Chan and Ang,
arXiv:2611.26986, §2. It does not compute persistent homology.
"""

from __future__ import annotations

from math import comb
from typing import Any

import numpy as np
from numpy.polynomial.legendre import legvander
from numpy.typing import NDArray
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from topogeoml.pipelines.feature_pipeline import PointCloudBatch

_DEFAULT_GRID = tuple(float(x) for x in np.logspace(-8, -1, 29))


def _points(cloud: NDArray[np.floating[Any]]) -> NDArray[np.float64]:
    x = np.asarray(cloud)
    if x.ndim != 2 or x.shape[1] != 2 or not x.shape[0]:
        raise ValueError("each cloud must have shape (n_points, 2) with at least one point")
    if x.dtype.kind not in "iuf" or not np.isfinite(x).all() or (np.any(x < -1) or np.any(x > 1)):
        raise ValueError("cloud coordinates must be finite real numbers in [-1, 1]")
    return np.asarray(x, dtype=np.float64)


class AlgebraicRelationFeatures(TransformerMixin, BaseEstimator):  # type: ignore[misc]
    """Count approximate polynomial relations over a degree–tolerance grid.

    Each input is a nonempty planar point cloud in a fixed box [-1, 1]².
    Coordinates are not rescaled or clipped. The basis is orthonormal with
    respect to Lebesgue measure on the box. Columns are ordered by degree
    (1 through max_degree), then by ascending squared RMS tolerance. Each
    entry counts Gram eigenvalues at or below that squared tolerance.

    The grid is fixed, not estimated in fit. Each row is computed separately.
    Counts are sensitive to numerical precision near thresholds and can
    include finite-sample null directions when points are fewer than basis
    terms. The extractor is separate from TopologyFeaturePipeline.
    """

    def __init__(
        self,
        max_degree: int = 6,
        squared_tolerances: tuple[float, ...] = _DEFAULT_GRID,
    ) -> None:
        self.max_degree = max_degree
        self.squared_tolerances = squared_tolerances

    def fit(self, X: PointCloudBatch, y: Any = None) -> AlgebraicRelationFeatures:
        """Validate the cloud batch and freeze the configured feature grid."""
        if not isinstance(self.max_degree, int) or isinstance(self.max_degree, bool):
            raise ValueError("max_degree must be an integer from 1 through 16")
        if not 1 <= self.max_degree <= 16:
            raise ValueError("max_degree must be an integer from 1 through 16")
        grid = np.array(self.squared_tolerances, dtype=np.float64, copy=True)
        if (
            grid.ndim != 1
            or not grid.size
            or not np.isfinite(grid).all()
            or np.any(grid <= 0)
            or np.any(grid[1:] <= grid[:-1])
        ):
            raise ValueError("squared_tolerances must be finite, positive and strictly increasing")
        if not len(X):
            raise ValueError("fit requires at least one cloud")
        for cloud in X:
            _points(cloud)
        self.max_degree_ = self.max_degree
        grid.setflags(write=False)
        self.squared_tolerances_ = grid
        return self

    def transform(self, X: PointCloudBatch) -> NDArray[np.int64]:
        """Return one integer signature per cloud; empty batches yield zero rows."""
        check_is_fitted(self, ["max_degree_", "squared_tolerances_"])
        degree = self.max_degree_
        grid = self.squared_tolerances_
        scales = np.sqrt((2 * np.arange(degree + 1) + 1) / 2)
        powers = [(i, d - i) for d in range(degree + 1) for i in range(d + 1)]
        sizes = [comb(d + 2, 2) for d in range(1, degree + 1)]
        result = np.empty((len(X), degree * grid.size), dtype=np.int64)
        for row, cloud in enumerate(X):
            x = _points(cloud)
            a = legvander(x[:, 0], degree) * scales
            b = legvander(x[:, 1], degree) * scales
            design = np.column_stack([a[:, i] * b[:, j] for i, j in powers])
            gram = design.T @ design / len(x)
            for col, size in enumerate(sizes):
                eigenvalues = np.linalg.eigvalsh(gram[:size, :size])
                result[row, col * grid.size : (col + 1) * grid.size] = np.searchsorted(
                    eigenvalues, grid, side="right"
                )
        return result
