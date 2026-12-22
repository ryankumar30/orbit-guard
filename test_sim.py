from core import simulate

def test_wide_light_system_is_stable():
    assert simulate([1e-4, 1e-4, 0.6, 0, 0, 3.14, 0, 0])

def test_crowded_heavy_system_is_unstable():
    assert not simulate([3e-3, 3e-3, 0.1, 0.08, 0.08, 0.3, 0, 3.14])
