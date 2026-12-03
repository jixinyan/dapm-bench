from collections import Counter

import pytest

from dapm_bench.core.strata import (Stratum, allocate, attempt_of, enumerate_strata, index_of, seed_for, set_of)


def _strata():
    return enumerate_strata(["plate", "basket"], ["desk", "workbench"], ["direct", "indirect"], [0, 1, 2])


def test_enumeration_is_canonical():
    s = _strata()
    assert len(s) == 2 * 2 * 2 * 2 * 3 and s[0] == Stratum("plate", "left", "desk", "direct", 0)
    assert s[1] == Stratum("plate", "left", "desk", "direct", 1) and s[-1].variant == "basket"


def test_allocate_balances_every_dimension_and_is_deterministic():
    picks = allocate(_strata(), 10, "T11/easy/dev")
    assert Counter(p.side for p in picks) == {"left": 5, "right": 5}
    assert sorted(Counter(p.z for p in picks).values()) == [3, 3, 4]
    assert sorted(Counter(p.form for p in picks).values()) == [5, 5]
    assert sorted(Counter(p.context for p in picks).values()) == [5, 5]
    assert picks == allocate(_strata(), 10, "T11/easy/dev")
    assert all(p in _strata() for p in picks)


def test_allocate_small_n_still_mixes_sides():
    picks = allocate(_strata(), 3, "k")
    assert sorted(Counter(p.side for p in picks).values()) == [1, 2]
    assert len({p.z for p in picks}) == 3


def test_weights_cap_a_variant():
    picks = allocate(_strata(), 10, "k", weights={"variant": {"plate": 0.2, "basket": 0.8}})
    assert Counter(p.variant for p in picks) == {"plate": 2, "basket": 8}


def test_stratum_dict_round_trip():
    s = Stratum("plate", "right", "desk", "indirect", None)
    assert Stratum.from_dict(s.as_dict()) == s


def test_seed_encoding_round_trips():
    assert seed_for(37, 4) == 37004 and index_of(37004) == 37 and attempt_of(37004) == 4
    assert set_of(seed_for(2, 1, "test")) == "test" and set_of(2001) == "dev" and attempt_of(seed_for(2, 1, "test")) == 501
    with pytest.raises(ValueError):
        seed_for(1, 500)
