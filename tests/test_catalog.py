import csv
import io
import struct
import zlib

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from survey import catalog, sky


def tiny():
    f = io.StringIO()
    w = csv.writer(f)
    w.writerow(catalog.FIELDS)
    w.writerows(
        [
            ("", 0, 0, 0, 0, 1, 1),
            (1, 1.3, 1.56, 0.00001, 0.00002, 6.1235, 1.01),
            (2, 1.2, -1.55, 0, 0, 4.5, ""),
            (4, 1.1, 0.0, 0, 0, -0.01, 0.98),
            (6, 1.5, 0.5, 0.00001, 0.0, 4.5, 0.6),
        ]
    )
    return f.getvalue().encode()


def test_coordinates():
    longitude = np.array([0, np.pi / 2, np.pi - 0.0001])
    lat = np.array([np.pi / 2, 0, -np.pi / 2])
    orig = sky.direction(np.degrees(np.column_stack((longitude, lat))))
    vectors = catalog.propagate(longitude, lat, np.full(3, 1.0 / sky.ARCSEC), np.zeros(3))
    assert_allclose(sky.separation(vectors, orig), 19.5, atol=1e-7)
    assert vectors[0, 1] > 0
    assert vectors[1, 0] < 0
    assert vectors[2, 1] < 0


def test_subset_and_format():
    source = catalog.read(tiny())
    assert len(source) == 4
    assert_array_equal(source.reserved().hip, [4])
    with pytest.raises(ValueError, match="reserved"):
        catalog.pack(source)
    raw = catalog.pack(source.fitting())
    assert len(raw) == 16 + 18 * 3
    out = catalog.unpack(raw)
    assert_array_equal(out.hip, [2, 6, 1])
    assert_allclose(out.mag, [4.02, 4.02, 5.316], atol=0.00051)
    assert_allclose(out.xyz, source.xyz[[1, 3, 0]], atol=1e-9)
    assert catalog.pack(out) == raw


def test_integrity_and_row_policy():
    cat = catalog.read(tiny()).fitting()
    data = catalog.pack(cat)
    for bad in (data[:10], data + b"x", data[1:], data[:-4] + bytes(4)):
        with pytest.raises(ValueError):
            catalog.unpack(bad)
    for off, payload in [
        (12, struct.pack("<I", 4)),
        (16, bytes(12)),
        (28, b"\x80\x7f"),
        (30, struct.pack("<I", 2)),
    ]:
        body = data[:off] + payload + data[off + len(payload) : -4]
        with pytest.raises(ValueError):
            catalog.unpack(body + struct.pack("<I", zlib.crc32(body)))


def test_invalid_measurements_and_files(tmp_path):
    for raw in [
        tiny().replace(b"1.56", b"2.57"),
        tiny().replace(b"1.56", b"nan"),
        tiny().replace(b"6,1.5,", b"2,1.5,"),
    ]:
        with pytest.raises(ValueError):
            catalog.read(raw)
    with pytest.raises(FileNotFoundError):
        catalog.get(tmp_path)
    (tmp_path / catalog.NAME).write_bytes(tiny())
    with pytest.raises(ValueError, match="length"):
        catalog.get(tmp_path)
