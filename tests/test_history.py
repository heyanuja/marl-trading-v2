"""Parse an invented miniature file. No licensed observations in these tests."""

from zipfile import ZipFile

import numpy as np
import pytest

from src.history import read_industries

HEADER = """Synthetic fixture
  Average Value Weighted Returns -- Daily
,Cnsmr,Manuf,HiTec,Hlth,Other
"""
ROWS = """20000103,10,10,10,10,10
20000104,1,0,0,0,0
20000105,-1,0,0,0,0
20000106,0,0,0,0,2
20000107,0,0,0,0,3
"""


def archive(tmp_path, data):
    path = tmp_path / "example.zip"
    with ZipFile(path, "x") as f:
        f.writestr("demo.csv", data + "\nEqual weighted returns\n20000108,9,9,9,9,9\n")
    return path


def test_blocks_reset_and_omit_only_leading_partial_window(tmp_path):
    tape, meta = read_industries(archive(tmp_path, HEADER + ROWS), start=2000, end=2000, steps=2)
    assert tape.prices.shape == (3, 2, 5)
    assert meta["first_session"] == "2000-01-04"
    assert meta["discarded_leading_sessions"] == 1
    assert meta["blocks"] == 2
    np.testing.assert_allclose(tape.prices[0], 100)
    np.testing.assert_allclose(tape.prices[-1, 0], [99.99, 100, 100, 100, 100])
    np.testing.assert_allclose(tape.prices[-1, 1], [100, 100, 100, 100, 105.06])
    np.testing.assert_allclose(tape.depth, 1)


@pytest.mark.parametrize(
    "old,new",
    [
        ("20000104", "20000105"),
        ("-1,", "-99.99,"),
        ("-1,", "nan,"),
        ("HiTec", "XXX"),
        ("20000106,0,", "20000106,"),
        ("Average Value", "Average Equal"),
    ],
)
def test_reject_wrong_series_malformed_rows_and_sentinels(tmp_path, old, new):
    path = archive(tmp_path, (HEADER + ROWS).replace(old, new))
    with pytest.raises(ValueError):
        read_industries(path, start=2000, end=2000, steps=2)
