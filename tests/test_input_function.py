import numpy as np
from src.input_function import feng_input

def test_start_at_zero():
    """Cp is exactly zero at t = 0 (tau = 0)."""
    assert feng_input(np.array([0.0]))[0] == 0.0

def test_peak_position():
    """Peak of Cp lies between 0.2 and 0.4 min."""
    t = np.arange(0, 5, 0.01)
    cp = feng_input(t)
    assert 0.2 < t[cp.argmax()] < 0.4  

def test_zero_before_tau():
    """Test that the input function is zero before bolus arrival tau."""
    t = np.array([0.0, 0.2, 0.4])
    assert np.all(feng_input(t, tau=0.5) == 0.0)

