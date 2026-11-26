"""Hand-checkable synthetic cases for ample.stats.

Each test is skipped while the function under test raises NotImplementedError.
"""

import math

import pytest

from ample import stats


def _call(fn, *args, **kw):
    try:
        return fn(*args, **kw)
    except NotImplementedError:
        pytest.skip(f"{fn.__name__} not implemented yet")


def test_discordant_counts():
    a = [1, 1, 0, 0, 1, 0]
    b = [1, 0, 1, 0, 0, 0]
    assert _call(stats.discordant_counts, a, b) == (2, 1)


def test_mcnemar_known_values():
    # 7 vs 1 discordant: two-sided binomial p = 2 * P(X <= 1 | n=8, p=.5) = 2 * 9/256
    assert math.isclose(_call(stats.exact_mcnemar_p, 7, 1), 18 / 256)
    assert _call(stats.exact_mcnemar_p, 0, 0) == 1.0
    assert _call(stats.exact_mcnemar_p, 3, 3) == 1.0


def test_bootstrap_identical_arms_gives_zero_interval():
    a = [1, 0, 1, 1, 0] * 10
    lo, hi = _call(stats.paired_bootstrap_ci, a, a, reps=500, seed=1)
    assert lo == hi == 0.0


def test_bootstrap_pairs_questions_not_arms():
    # a and b differ on every question by exactly +1 (a right, b wrong) on half,
    # identical on the other half. Paired resampling: diff is always in [0, 1].
    a = [1] * 20 + [0] * 20
    b = [0] * 20 + [0] * 20
    lo, hi = _call(stats.paired_bootstrap_ci, a, b, reps=2000, seed=0)
    assert 0.3 < lo < 0.5 < hi < 0.7


def test_bootstrap_is_seeded():
    a = [1, 0, 1, 1, 0, 1, 0, 0] * 5
    b = [0, 0, 1, 0, 1, 1, 0, 1] * 5
    assert _call(stats.paired_bootstrap_ci, a, b, reps=300, seed=7) == _call(
        stats.paired_bootstrap_ci, a, b, reps=300, seed=7
    )


def test_recovery_harm_denominators():
    initial = [1, 1, 1, 0, 0, 0, 0]
    after = [1, 0, 1, 1, 0, 1, 0]
    r = _call(stats.recovery_harm, initial, after)
    assert r["recovered"] == 2 and r["initially_wrong"] == 4
    assert r["harmed"] == 1 and r["initially_right"] == 3
    assert math.isclose(r["recovery_rate"], 0.5) and math.isclose(r["harm_rate"], 1 / 3)


def test_recovery_harm_empty_denominator():
    r = _call(stats.recovery_harm, [1, 1], [1, 0])
    assert r["recovery_rate"] is None
