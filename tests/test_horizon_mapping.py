import numpy as np
import pytest

from local_forecast.indexing import trajectory_horizon_indices


def test_horizon_mapping_is_exact():
    np.testing.assert_array_equal(trajectory_horizon_indices([1, 6, 24, 48], 144), [0, 5, 23, 47])


def test_horizon_mapping_rejects_out_of_range():
    with pytest.raises(ValueError):
        trajectory_horizon_indices([0, 145], 144)

