from dapm_bench.core.rng import Rng


def test_rng_stream_is_pinned():
    r = Rng("T11_fetch_from_closed/0.1.0/easy/3000")
    assert [round(r.random(), 12) for _ in range(3)] == [0.710225938775, 0.601937963729, 0.108430555826]


def test_rng_children_are_independent_and_repeatable():
    a, b = Rng("k").child("roles"), Rng("k").child("layout")
    assert Rng("k").child("roles").random() == a.random() and a.random() != b.random()
    assert sorted(Rng("x").permutation(6)) == list(range(6)) and 0 <= Rng("x").integers(3) < 3


def test_rng_helpers_stay_in_range_and_repeat():
    r = Rng("h")
    xs = [r.uniform(-1.0, 2.0) for _ in range(200)]
    assert all(-1.0 <= x < 2.0 for x in xs)
    assert {Rng("h").choice("abc") for _ in range(3)} == {Rng("h").choice("abc")}
    assert Rng("p").permutation(5) == Rng("p").permutation(5)
