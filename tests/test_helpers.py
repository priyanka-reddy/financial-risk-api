import pandas as pd
from src.target_creation import zscore
from src.risk_scoring import assign_risk_band

def test_zscore_constant_series_returns_zeros():
    result = zscore(pd.Series([5, 5, 5]))
    assert result.tolist() == [0.0, 0.0, 0.0]

def test_risk_band_boundaries():
    assert assign_risk_band(0.70) == "High"
    assert assign_risk_band(0.40) == "Medium"
    assert assign_risk_band(0.39) == "Low"
