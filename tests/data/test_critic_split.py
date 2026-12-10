import pytest

from open_badger.data.critic_split import reserve_episodes, train_episodes, verify_reserved


def records():
    out = {}
    for e in range(12):
        out[e] = {"split": "valid" if e in (3, 4) else "train", "success": True}
    return out


def test_train_episodes_exclude_test_and_validation():
    assert train_episodes(records(), [0, 1]) == [2, 5, 6, 7, 8, 9, 10, 11]


def test_reserved_episodes_in_test_or_validation_stay_and_the_rest_move_to_test():
    test, moved = reserve_episodes(records(), [0, 1], reserved=[1, 3, 6, 7])
    assert test == [0, 1, 6, 7] and moved == [6, 7]


def test_reserved_episodes_never_overlap_the_remaining_training_episodes():
    recs = records()
    test, moved = reserve_episodes(recs, [0, 1], [1, 3, 6, 7])
    assert verify_reserved(recs, test, [1, 3, 6, 7]) == {"reserved": 4, "in_test": 3, "in_validation": 1, "train_overlap": 0}
    assert not set([1, 3, 6, 7]) & set(train_episodes(recs, test))


def test_verification_catches_a_reserved_training_episode():
    with pytest.raises(ValueError, match="critic training episodes"):
        verify_reserved(records(), [0, 1], [1, 6])


def test_unknown_reserved_episode_raises():
    with pytest.raises(ValueError, match="missing"):
        reserve_episodes(records(), [0], [99])
