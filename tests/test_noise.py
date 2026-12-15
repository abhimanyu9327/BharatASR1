import numpy as np
import pytest

from bharatasr.noise import add_white_noise


def tone(seconds: float = 5.0) -> np.ndarray:
    time = np.arange(int(16_000 * seconds)) / 16_000
    return (0.3 * np.sin(2 * np.pi * 220 * time)).astype(np.float32)


@pytest.mark.parametrize("snr_db", [20.0, 10.0, 0.0])
def test_noise_hits_target_snr(snr_db):
    clean = tone()
    noise = add_white_noise(clean, snr_db, seed=42, sample_id="a") - clean
    measured = 10 * np.log10(np.mean(clean**2) / np.mean(noise**2))
    assert measured == pytest.approx(snr_db, abs=0.1)


def test_noise_depends_only_on_seed_and_id():
    clean = tone()
    first = add_white_noise(clean, 10.0, seed=42, sample_id="a")
    assert np.array_equal(first, add_white_noise(clean, 10.0, seed=42, sample_id="a"))
    assert not np.array_equal(first, add_white_noise(clean, 10.0, seed=42, sample_id="b"))