import numpy as np
import pytest

from survey import plan, study, variation


def test_paired_support_and_median():
    a = np.arange(32, dtype=float).reshape(2, 16)
    b = a.copy()
    a[1] = np.nan
    b[0, 0] = np.nan
    b[0, 1:] = a[0, 1:] + np.arange(15)
    pick = np.array([[0, 1], [1, 1], [0, 0], [1, 0]])
    v = variation.compare(a, b, pick)
    assert v[:4] == (15, 14, 1, 0)
    assert v[6:] == ("-7.0000000", "-7.0000000", "-7.0000000", 3)
    assert variation.compare(0 * a + np.nan, b, pick)[-1] == 0


def test_sector_blocks_and_data_order():
    a = np.repeat(np.array([[1.0], [3.0]]), 16, axis=1)
    draws = np.array([[0, 0], [1, 0], [1, 1]])
    lo, hi, n = variation.bootstrap(a, draws)
    assert (float(lo), float(hi), n) == (1.05, 2.95, 3)
    validation = plan.read_csv((plan.RECORDS / "plates-validation.csv").read_bytes(), study.FIELDS)
    groups = variation.ordered(validation, "validation")
    assert len(groups["log"]) == 48
    validation[1]["hip_digest"] = "bad"
    with pytest.raises(ValueError, match="unequal"):
        variation.ordered(validation, "validation")
    with pytest.raises(ValueError, match="count"):
        variation.ordered(validation[1:], "validation")
