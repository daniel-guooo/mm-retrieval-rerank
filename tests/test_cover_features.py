import numpy as np

from mmrr.cover_features import cover_similarities


def test_cover_similarity_aligns_candidates_and_masks_missing_modalities():
    vectors = np.array([[[1, 0], [0, 1], [1, 0], [0, 0]],
                        [[1, 0], [0, 0], [1, 0], [0, 0]]], dtype=np.float32)
    history = np.array([[-1, 0, 1], [-1, -1, -1]])
    candidates = np.array([[2, 3], [0, 2]])
    columns = cover_similarities(vectors, history, candidates)
    np.testing.assert_allclose(columns[0, 0], [0, 1, np.nan, 1])
    assert np.isnan(columns[0, 1]).all() and np.isnan(columns[1]).all()
    np.testing.assert_allclose(cover_similarities(vectors, history, candidates[:, ::-1]), columns[:, ::-1])
