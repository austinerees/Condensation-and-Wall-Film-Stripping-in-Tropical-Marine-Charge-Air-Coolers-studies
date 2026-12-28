import sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cacpost.psychrometrics import humidity_ratio_coolprop, humidity_ratio_sat_hw, dew_point_coolprop, dew_point_hw
from cacpost.properties import D_h2o_air_fuller
from cacpost.reduction import (
    heat_transfer_rates, wet_fin_efficiency_threlkeld,
    colburn_j_sensible, colburn_j_mass, lewis_factor, carryover_metrics
)

def test_psychrometrics_consistency():
    for p_bar in [1.01325, 3.0, 5.0]:
        W_cp = humidity_ratio_coolprop(45.0, 1.0, p_bar * 1e5)
        W_hw = humidity_ratio_sat_hw(45.0, p_bar * 1e5)
        assert abs(W_hw - W_cp) / W_cp < 0.005
    tdp_cp = dew_point_coolprop(0.02598, 4.0e5)
    tdp_hw = dew_point_hw(0.02598, 4.0e5)
    assert abs(tdp_cp - tdp_hw) < 0.15

def test_diffusivity_scaling():
    d1 = D_h2o_air_fuller(298.15, 101325.0)
    d4 = D_h2o_air_fuller(298.15, 405300.0)
    assert abs(d1 / d4 - 4.0) < 1e-6

def test_reduction_balances():
    res = heat_transfer_rates(0.5, 95.0, 45.0, 0.026, 0.016, p_Pa=4.0e5)
    assert res["Q_total_W"] > res["Q_sensible_W"] > 0
    assert abs(res["m_cond_kg_s"] - 0.005) < 1e-9
    eta_w = wet_fin_efficiency_threlkeld(120.0, 2.8, 1006.0, 180.0, 0.0002, 0.006, 0.016)
    assert 0.5 < eta_w < 1.0
    co = carryover_metrics(0.005, 0.004, 0.0006, 0.0004, 0.5)
    assert abs(co["carryover_ratio"] - 0.20) < 1e-9
