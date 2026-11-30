import numpy as np
import pandas as pd

from src.risk_scoring import assign_risk_band, assign_risk_bands
from src.target_creation import weighted_zscore, zscore


def test_zscore_constant_series_returns_zeros():
    result = zscore(pd.Series([5, 5, 5]))
    assert result.tolist() == [0.0, 0.0, 0.0]


def test_weighted_zscore_negative_weight_inverts_direction():
    df = pd.DataFrame({"a": [1, 2, 3]})
    np.testing.assert_allclose(weighted_zscore(df, {"a": -0.5}), -0.5 * zscore(df["a"]))


def test_risk_band_boundaries():
    assert assign_risk_band(0.70) == "High"
    assert assign_risk_band(0.40) == "Medium"
    assert assign_risk_band(0.39) == "Low"


def test_vectorised_risk_bands_match_scalar():
    probs = [0.0, 0.39, 0.40, 0.69, 0.70, 1.0]
    assert list(assign_risk_bands(probs)) == [assign_risk_band(p) for p in probs]
