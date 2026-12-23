"""The KUL dataset preparation and the check that refuses the unprepared position file."""
import numpy as np
import pytest

from trustworthy_uq.data.nomadic import RAW_GRID_ROWS, NomadicLocalizationDataModule, load_user_positions
from trustworthy_uq.data.prepare_kul import USER_ROWS, prepare


def _raw(tmp_path):
    raw = tmp_path / "raw"
    (raw / "samples").mkdir(parents=True)
    np.save(raw / "user_positions.npy", np.arange(RAW_GRID_ROWS * 3, dtype=float).reshape(-1, 3))
    csi = np.random.default_rng(0).normal(size=(64, 100)).astype(np.complex64)
    for user in range(4):
        np.save(raw / "samples" / f"channel_measurement_{user * 1000:06d}.npy", csi)
    return raw, csi


def test_raw_positions_are_refused_and_prepared_ones_load(tmp_path):
    raw, csi = _raw(tmp_path)
    with pytest.raises(ValueError, match="prepare_kul"):
        NomadicLocalizationDataModule(str(raw), num_samples=1, num_scenarios=1).setup()

    done = tmp_path / "prepared"
    prepare(raw, done)
    assert USER_ROWS == [31500, 94501, 157502, 220503]
    assert np.array_equal(load_user_positions(done), np.load(raw / "user_positions.npy")[USER_ROWS])
    dm = NomadicLocalizationDataModule(str(done), num_samples=1, num_scenarios=1)
    dm.setup()
    x, y = dm.test_dataset[3]
    assert np.allclose(x[0].numpy(), np.roll(csi.real, -16, axis=0))
    assert np.allclose(y.numpy(), np.load(raw / "user_positions.npy")[220503, :2])
