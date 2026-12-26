import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse

from sklearn.ensemble._hist_gradient_boosting.binning import _BinMapper
from sklearn.ensemble._hist_gradient_boosting.grower import TreeGrower


@pytest.mark.parametrize("index_dtype", [np.int32, np.int64])
def test_sparse_tree_grower_matches_dense(index_dtype):
    X = np.array(
        [[-3, 0, 1], [-2, 0, 0], [-1, 2, 0], [0, 0, 0],
         [0, -1, 1], [1, 0, 2], [2, 1, 0], [3, np.nan, 0]],
        dtype=np.float64,
    )
    mapper = _BinMapper(n_bins=8, random_state=0, max_n_threads=1).fit(X)
    dense = mapper.transform(X)
    csr = mapper.transform(sparse.csr_matrix(X))
    csr.indices = csr.indices.astype(index_dtype)
    csr.indptr = csr.indptr.astype(index_dtype)
    gradients = np.array([4, 3, 1, 0, -1, -2, -3, -4], dtype=np.float32)
    hessians = np.ones(X.shape[0], dtype=np.float32)
    params = dict(
        gradients=gradients,
        hessians=hessians,
        max_leaf_nodes=4,
        min_samples_leaf=1,
        n_bins_non_missing=mapper.n_bins_non_missing_,
        has_missing_values=np.isnan(X).any(axis=0),
        n_threads=1,
    )
    dense_grower = TreeGrower(dense, **params)
    sparse_grower = TreeGrower(csr, zero_bin_idx=mapper.zero_bin_idx_, **params)
    dense_grower.grow()
    sparse_grower.grow()
    dense_predictor = dense_grower.make_predictor(mapper.bin_thresholds_)
    sparse_predictor = sparse_grower.make_predictor(mapper.bin_thresholds_)
    assert_array_equal(sparse_predictor.nodes["count"], dense_predictor.nodes["count"])
    assert_allclose(
        sparse_predictor.predict_binned(csr, 255, 1, zero_bin_idx=mapper.zero_bin_idx_),
        dense_predictor.predict_binned(dense, 255, 1),
    )
