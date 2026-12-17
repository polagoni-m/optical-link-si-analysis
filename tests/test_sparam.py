import numpy as np
import pytest

from olsi import sparam

rf = pytest.importorskip("skrf")


def _random_reciprocal_4port(n_f, rng):
    a = rng.standard_normal((n_f, 4, 4)) + 1j * rng.standard_normal((n_f, 4, 4))
    s = 0.2 * (a + np.transpose(a, (0, 2, 1)))
    return s


def test_skrf_mixed_mode_matches_closed_form(tmp_path):
    rng = np.random.default_rng(4)
    f = np.linspace(1e6, 10e9, 11)
    s = _random_reciprocal_4port(len(f), rng)
    ntw = rf.Network(frequency=rf.Frequency.from_f(f, unit="Hz"), s=s, z0=50)
    path = tmp_path / "rand.s4p"
    ntw.write_touchstone(str(path.with_suffix("")))
    for in_pair, out_pair in [((0, 1), (3, 2)), ((0, 2), (1, 3))]:
        ff, sdd21, _ = sparam.load_sdd21(path, in_pair, out_pair)
        ref = sparam.sdd21_from_se(rf.Network(str(path)).s, in_pair, out_pair)
        assert np.allclose(sdd21, ref, atol=1e-6)


def test_channel_response_interpolation_and_cutoff():
    f = np.array([0.0, 1e9, 2e9])
    h = np.array([1.0, 0.5 * np.exp(-1j), 0.25 * np.exp(-2j)])
    fr = sparam.channel_response(f, h)
    out = fr(np.array([0.0, 1e9, 3e9]))
    assert out[0] == pytest.approx(1.0)
    assert out[1] == pytest.approx(0.5 * np.exp(-1j))
    assert out[2] == 0
