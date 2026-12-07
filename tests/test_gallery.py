import numpy as np
from conftest import Identity, unit

from target_tracker.gallery import best_two, duplicate_pairs, mean_vec, rank


def make_gallery(ids_and_counts):
    vecs, owner = [], []
    people = {}
    for pid, n in ids_and_counts:
        people[pid] = Identity(pid)
        for _ in range(n):
            vecs.append(people[pid].sample())
            owner.append(pid)
    return np.stack(vecs), np.array(owner), people


def test_rank_puts_the_right_identity_first():
    M, owner, people = make_gallery([(1, 6), (2, 6), (3, 6)])
    for pid, ident in people.items():
        best, score, margin = best_two(rank(M, owner, ident.sample()))
        assert best == pid
        assert score > 0.45 and margin > 0.2


def test_rank_respects_allowed_set():
    M, owner, people = make_gallery([(1, 4), (2, 4)])
    r = rank(M, owner, people[1].sample(), allowed={2})
    assert [i for i, _ in r] == [2]


def test_top3_mean_is_robust_to_one_wrong_sample():
    M, owner, people = make_gallery([(1, 8), (2, 8)])
    # pollute person 2's gallery with one sample of person 1
    M = np.vstack([M, people[1].sample()])
    owner = np.append(owner, 2)
    best, _, _ = best_two(rank(M, owner, people[1].sample()))
    assert best == 1


def test_best_two_on_empty_gallery():
    assert best_two([]) == (None, 0.0, 1.0)


def test_mean_vec_is_unit_length():
    v = mean_vec([unit([1, 0, 0]), unit([0, 1, 0])])
    assert np.isclose(np.linalg.norm(v), 1.0)


def test_duplicate_pairs_finds_same_identity_saved_twice():
    ident = Identity(7)
    other = Identity(8)
    M = np.stack([ident.sample() for _ in range(6)] + [other.sample() for _ in range(3)])
    owner = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3])   # identities 1 and 2 are the same "person"
    pairs = duplicate_pairs(M, owner, min_score=0.4)
    assert [(a, b) for a, b, _ in pairs] == [(1, 2)]
