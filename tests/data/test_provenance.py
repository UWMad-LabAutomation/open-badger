import pytest

from open_badger.data import excluded_episodes

RECORDS = {
    0: {"source": "human", "policy": "human"},
    1: {"source": "rollout", "policy": "gr00tFMPretrainAll"},
    2: {"source": "rollout", "policy": "gr00tMTPretrainHuman"},
    3: {"source": "rollout", "policy": "pi05"},
}
FILTER = {"sources": ["rollout"], "policy_prefixes": ["gr00t"]}


def test_removes_humans_and_other_policies():
    assert excluded_episodes(RECORDS, FILTER, RECORDS) == {0, 3}
    assert excluded_episodes(RECORDS, {"sources": ["rollout"]}, RECORDS) == {0}


def test_no_filter_excludes_nothing():
    assert excluded_episodes(RECORDS, None, RECORDS) == set()
    assert excluded_episodes({}, {}, [1, 2]) == set()


@pytest.mark.parametrize(
    "record", [{}, {"source": "rollout"}, {"policy": "gr00t"}, {"source": "sim", "policy": "gr00t"}]
)
def test_unknown_provenance_raises(record):
    with pytest.raises(ValueError, match="no known source and policy"):
        excluded_episodes({**RECORDS, 4: record}, FILTER, RECORDS | {4: record})


def test_episode_missing_from_records_raises():
    with pytest.raises(ValueError, match="no known source and policy"):
        excluded_episodes(RECORDS, FILTER, [1, 9])


def test_rejects_empty_or_unknown_sources():
    with pytest.raises(ValueError, match="at least one"):
        excluded_episodes(RECORDS, {"policy_prefixes": ["gr00t"]}, RECORDS)
    with pytest.raises(ValueError, match="unknown sources"):
        excluded_episodes(RECORDS, {"sources": ["sim"]}, RECORDS)
