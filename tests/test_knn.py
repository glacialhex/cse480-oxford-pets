import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier  # reference only, never used in src/

from pets.knn import KNNClassifier, Standardiser, nearest_neighbours, pairwise_distances, vote
from pets.metrics import accuracy, confusion_matrix, macro_f1


def test_standardiser_uses_fit_statistics_and_guards_constant_columns():
    X = np.array([[1.0, 5.0], [3.0, 5.0]])
    s = Standardiser().fit(X)
    np.testing.assert_allclose(s.transform(X), [[-1, 0], [1, 0]])
    np.testing.assert_allclose(s.transform(np.array([[5.0, 7.0]])), [[3, 2]])


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_pairwise_distances_match_definition(metric):
    rng = np.random.default_rng(0)
    Q, X = rng.normal(size=(7, 5)), rng.normal(size=(11, 5))
    D = pairwise_distances(Q, X, metric)
    for i in range(7):
        for j in range(11):
            if metric == "euclidean":
                ref = np.linalg.norm(Q[i] - X[j])
            else:
                ref = 1 - Q[i] @ X[j] / (np.linalg.norm(Q[i]) * np.linalg.norm(X[j]))
            assert D[i, j] == pytest.approx(ref, abs=1e-9)


def test_nearest_neighbours_sorted_and_chunk_independent():
    rng = np.random.default_rng(1)
    Q, X = rng.normal(size=(50, 4)), rng.normal(size=(30, 4))
    i1, d1 = nearest_neighbours(Q, X, 5, "euclidean", chunk=7)
    i2, d2 = nearest_neighbours(Q, X, 5, "euclidean", chunk=1000)
    np.testing.assert_array_equal(i1, i2)
    assert np.all(np.diff(d1, axis=1) >= 0)
    full = np.argsort(pairwise_distances(Q, X, "euclidean"), axis=1, kind="stable")[:, :5]
    np.testing.assert_array_equal(i1, full)


def test_vote_breaks_ties_by_nearest_neighbour():
    # neighbour labels sorted nearest first
    lab = np.array([[2, 1, 1, 2, 0], [1, 2, 0, 2, 1]])
    # K=4: row 0 ties 2-2 between classes 2 and 1 -> nearest (class 2); row 1 has a clear majority (2)
    np.testing.assert_array_equal(vote(lab, 4, 3), [2, 2])
    # K=3: row 0 clear majority (1); row 1 three-way tie -> nearest (class 1)
    np.testing.assert_array_equal(vote(lab, 3, 3), [1, 1])
    np.testing.assert_array_equal(vote(lab, 1, 3), [2, 1])


@pytest.mark.parametrize("k", [1, 3, 5, 9])
@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_matches_sklearn_on_well_separated_data(k, metric):
    rng = np.random.default_rng(k)
    centres = rng.normal(scale=4, size=(4, 6))
    y = rng.integers(0, 4, 300)
    X = centres[y] + rng.normal(size=(300, 6))
    Xtr, ytr, Xte = X[:200], y[:200], X[200:]
    ours = KNNClassifier(k, metric).fit(Xtr, ytr)
    s = Standardiser().fit(Xtr)
    ref = KNeighborsClassifier(n_neighbors=k, metric=metric, algorithm="brute").fit(s.transform(Xtr), ytr)
    agree = np.mean(ours.predict(Xte) == ref.predict(s.transform(Xte)))
    assert agree >= 0.98  # only exact vote ties may be resolved differently


def test_predict_many_k_equals_individual_predictions():
    rng = np.random.default_rng(3)
    X, y = rng.normal(size=(120, 5)), rng.integers(0, 5, 120)
    clf = KNNClassifier(15, "cosine").fit(X[:80], y[:80])
    many = clf.predict_many_k(X[80:], (3, 5, 9, 15))
    for k, pred in many.items():
        np.testing.assert_array_equal(pred, KNNClassifier(k, "cosine").fit(X[:80], y[:80]).predict(X[80:]))


def test_metrics_match_sklearn():
    from sklearn.metrics import confusion_matrix as skcm, f1_score

    rng = np.random.default_rng(4)
    yt, yp = rng.integers(0, 6, 200), rng.integers(0, 6, 200)
    np.testing.assert_array_equal(confusion_matrix(yt, yp, 6), skcm(yt, yp, labels=range(6)))
    assert macro_f1(yt, yp, 6) == pytest.approx(f1_score(yt, yp, average="macro"))
    assert accuracy(yt, yp) == pytest.approx(np.mean(yt == yp))
