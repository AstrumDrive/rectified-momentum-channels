from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))

from critical_scaling import NU, gain_k
from phase_field import drift_velocity
from run_numerical_checks import SimConfig, chiral_case, drift_case


def test_periodic_drift_law_and_budget() -> None:
    config = SimConfig(mode="smoke")
    result = drift_case(config, 64, math.pi / 2.0)
    assert abs(result["mean_uy"] - result["predicted_mean_uy"]) < 1e-12
    assert result["budget_relative_residual"] < 1e-8


def test_phase_field_nulls_and_reversal() -> None:
    positive = drift_velocity(0.02, 0.05, math.pi / 2.0, nx=201, ny=64)[0]
    negative = drift_velocity(0.02, 0.05, -math.pi / 2.0, nx=201, ny=64)[0]
    zero_eps = drift_velocity(0.0, 0.05, math.pi / 2.0, nx=201, ny=64)[0]
    zero_theta = drift_velocity(0.02, 0.0, math.pi / 2.0, nx=201, ny=64)[0]
    assert np.isclose(positive, -negative, rtol=1e-8, atol=1e-12)
    assert abs(zero_eps) < 1e-12
    assert abs(zero_theta) < 1e-12


def test_chiral_selection_rule() -> None:
    main = chiral_case(96, (1, 1), (2, -1))
    mirror = chiral_case(96, (1, -1), (2, 1))
    balanced = chiral_case(96, (1, 1), (1, -1))
    assert np.isclose(main["tan_theta"], 0.25, atol=1e-12)
    assert np.isclose(main["mean_uz"], -mirror["mean_uz"], atol=1e-12)
    assert abs(balanced["mean_uz"]) < 1e-12


def test_bulk_critical_suppression_exponent() -> None:
    temperatures = np.logspace(np.log10(0.005), np.log10(0.1), 12)
    gains = np.array([abs(gain_k(t)[0]) for t in temperatures])
    slope = np.polyfit(np.log(temperatures), np.log(gains), 1)[0]
    assert np.all(np.diff(gains) > 0.0)
    assert abs(slope - (3.0 * NU - 1.0)) < 0.06
