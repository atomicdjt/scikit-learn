import numpy as np
import pytest
from numpy.testing import assert_array_equal
from scipy import sparse

from sklearn.ensemble._hist_gradient_boosting.binning import _BinMapper

SPARSE_CONSTRUCTORS = [
    sparse.csr_matrix,
    sparse.csc_matrix,
    sparse.csr_array,
    sparse.csc_array,
]


def test_sparse_bin_mapper_subsampling_and_categorical_rejection():
    X = sparse.csr_matrix(np.arange(40, dtype=np.float64).reshape(-1, 1))
    mapper = _BinMapper(n_bins=8, subsample=10, random_state=0, max_n_threads=1)
    first = mapper.fit_transform(X)
    second = mapper.fit_transform(X)
    assert_array_equal(first.toarray(), second.toarray())

    categorical_mapper = _BinMapper(
        is_categorical=[True], known_categories=[np.arange(40)], max_n_threads=1
    )
    with pytest.raises(ValueError, match="Categorical features are not supported"):
        categorical_mapper.fit(X)


def _decode_sparse_bins(X_binned, zero_bin_idx):
    decoded = np.broadcast_to(zero_bin_idx, X_binned.shape).copy()
    entries = X_binned.tocoo()
    decoded[entries.row, entries.col] = entries.data
    return decoded


@pytest.mark.parametrize("sparse_constructor", SPARSE_CONSTRUCTORS)
@pytest.mark.parametrize("n_bins", [3, 8])
def test_sparse_bin_mapping_preserves_zero_and_missing(sparse_constructor, n_bins):
    X = np.array(
        [
            [0, 0, 0, 2, -3],
            [0, 1, 0, 1, -2],
            [0, 2, 0, 0, -1],
            [0, 0, 0, -1, 0],
            [0, -1, 0, 0, 1],
            [np.nan, 0, 0, 3, 2],
        ],
        dtype=np.float64,
    )
    X_sparse = sparse_constructor(X)
    mapper = _BinMapper(n_bins=n_bins, random_state=0, max_n_threads=1).fit(X_sparse)

    X_binned_sparse = mapper.transform(X_sparse)
    X_binned_dense = mapper.transform(X)
    assert sparse.issparse(X_binned_sparse)
    assert X_binned_sparse.format == "csr"
    assert_array_equal(
        _decode_sparse_bins(X_binned_sparse, mapper.zero_bin_idx_),
        X_binned_dense,
    )
    assert mapper.zero_bin_idx_[0] == 0
    if n_bins > 3:
        assert mapper.zero_bin_idx_[1] > 0
        assert mapper.zero_bin_idx_[4] > 0
    assert X_binned_sparse.data.dtype == np.uint8


def test_sparse_and_dense_bin_mapper_thresholds_match():
    X = np.array(
        [
            [1.0, 0.0, 0.0, -3.0],
            [2.0, 0.0, 0.0, -2.0],
            [3.0, 0.0, 0.0, -1.0],
            [4.0, 0.0, 0.0, 0.0],
            [5.0, 0.0, 0.0, 1.0],
            [6.0, 0.0, np.nan, 2.0],
            [0.0, 0.0, 0.0, 3.0],
            [0.0, 0.0, 0.0, np.nan],
        ],
        dtype=np.float64,
    )
    weights = np.linspace(0.25, 2.0, X.shape[0])

    for sample_weight in (None, weights):
        dense_mapper = _BinMapper(
            n_bins=4, subsample=None, random_state=0, max_n_threads=1
        ).fit(X, sample_weight=sample_weight)
        sparse_mapper = _BinMapper(
            n_bins=4, subsample=None, random_state=0, max_n_threads=1
        ).fit(sparse.csr_matrix(X), sample_weight=sample_weight)

        for dense_thresholds, sparse_thresholds in zip(
            dense_mapper.bin_thresholds_, sparse_mapper.bin_thresholds_
        ):
            assert_array_equal(dense_thresholds, sparse_thresholds)


def test_sparse_bin_mapping_coalesces_duplicates_and_ignores_explicit_zeros():
    X_dense = np.array(
        [[0.0, 0.0], [1.0, -2.0], [-1.0, 0.0], [0.5, 3.0], [np.nan, 0.0]]
    )
    clean = sparse.csr_matrix(X_dense)
    # The first coordinate is an explicit zero and the second has duplicate
    # entries whose sum is the corresponding value in X_dense.
    data = np.array([0.0, 0.25, 0.75, -2.0, -1.0, 0.5, 3.0, np.nan])
    noncanonical = sparse.csr_matrix(
        (
            data,
            np.array([0, 0, 0, 1, 0, 0, 1, 0]),
            np.array([0, 1, 4, 5, 7, 8]),
        ),
        shape=X_dense.shape,
    )
    assert not noncanonical.has_canonical_format

    clean_mapper = _BinMapper(n_bins=8, random_state=0, max_n_threads=1).fit(clean)
    duplicate_mapper = _BinMapper(n_bins=8, random_state=0, max_n_threads=1).fit(
        noncanonical
    )
    assert_array_equal(
        clean_mapper.bin_thresholds_[0], duplicate_mapper.bin_thresholds_[0]
    )
    assert_array_equal(
        clean_mapper.bin_thresholds_[1], duplicate_mapper.bin_thresholds_[1]
    )
    assert_array_equal(
        clean_mapper.transform(clean).toarray(),
        duplicate_mapper.transform(noncanonical).toarray(),
    )
    assert not noncanonical.has_canonical_format


@pytest.mark.parametrize("use_weights", [False, True])
def test_sparse_empty_columns_match_dense(use_weights):
    X = np.array([[0.0, -2.0, 0.0], [0.0, 1.0, 0.0], [0.0, np.nan, 0.0]])
    sample_weight = np.array([1.0, 2.0, 0.0]) if use_weights else None
    params = dict(n_bins=8, random_state=0, max_n_threads=1)
    dense = _BinMapper(**params).fit(X, sample_weight=sample_weight)
    csr = _BinMapper(**params).fit(sparse.csr_matrix(X), sample_weight=sample_weight)
    for dense_thresholds, sparse_thresholds in zip(
        dense.bin_thresholds_, csr.bin_thresholds_
    ):
        assert_array_equal(dense_thresholds, sparse_thresholds)
    assert csr.bin_thresholds_[0].size == 0
    assert csr.bin_thresholds_[2].size == 0
