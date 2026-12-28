"""Test cohort assignment and FITS boundaries without touching the public archive."""

import io
from collections import Counter
from unittest.mock import patch

import numpy as np
import pytest
from astropy.io import fits

from survey import acquire, ffi, plan


def test_acquisitions_fixed_before_imaging():
    frames = plan.plan()
    assert len({f.key for f in frames}) == 416
    assert Counter(plan.split(f.sector) for f in frames) == dict(train=160, validation=48, test=208)
    assert [f.sensor for f in frames] == list(range(16)) * 26
    assert (
        plan.digest(plan.DATES.read_bytes())
        == "ba55add30210e52674ce78f7bc247818ab9bca4217bbcd5a5e32a7ce1944d4f4"
    )
    for f in frames:
        assert f.stamp[:4] in ("2018", "2019", "2020")
        assert f.key.endswith("-s_ffic.fits")
        assert f.stamp != "2018206192942"


def test_utc_order_and_tie_break():
    keys = [f"tess/public/ffi/s0001/2018/20{d}/" for d in (8, 9, 6, 7)]
    files = [
        keys[-1] + "1-1/tess2018207" + t + "-s0001-1-1-0120-s_ffic.fits"
        for t in ("120007", "115953", "235959")
    ]
    files.append(files[0].replace("ffic", "ffir"))
    expected = plan.choose(1, keys, files)
    assert expected["stamp"] == "2018207115953" and expected["cadences"] == 3
    assert plan.choose(1, sorted(keys), list(reversed(files))) == expected
    with pytest.raises(ValueError):
        plan.choose(1, keys, files + files)
    with pytest.raises(ValueError):
        plan.choose(1, keys, [])


@pytest.mark.parametrize(
    "sector,camera,ccd,stamp,config",
    [
        (27, 1, 1, "2018249111134", "0137"),
        (1, 0, 4, "2018249111134", "0137"),
        (1, 3, 5, "2018249111134", "0137"),
        (1, 2, 3, "2018366111134", "0137"),
        (1, 2, 3, "2018249111134", "../3"),
    ],
)
def test_validate_keys(sector, camera, ccd, stamp, config):
    with pytest.raises(ValueError):
        plan.Frame(sector, camera, ccd, stamp, config)


def test_exclusivity_and_canonical_metadata(tmp_path):
    p = tmp_path / "receipt.csv"
    plan.store(p, b"x\n")
    plan.store(p, b"x\n")
    with pytest.raises(ValueError):
        plan.store(p, b"y\n")
    with pytest.raises(ValueError):
        plan.read_csv(b"x\r\n1\r\n", ("x",))
    with pytest.raises(ValueError):
        plan.plan(plan.DATES.read_bytes().replace(b",train,", b",test,", 1))


@pytest.fixture(scope="module")
def example():
    base = fits.PrimaryHDU()
    base.header["SCCONFIG"] = 120
    a = np.zeros(ffi.SHAPE, dtype=np.float32)
    a[0, 44] = 17.5
    a[2047, 2091] = -5.125
    a[2047, 2092] = 5000
    a[100, 345] = np.nan
    plane = fits.ImageHDU(a)
    plane.header.update(CAMERA=1, CCD=1, DQUALITY=4)
    source = fits.HDUList([base, plane])
    for hdu in source:
        hdu.add_checksum(when="example", override_datasum=True)
    dest = io.BytesIO()
    source.writeto(dest)
    return dest.getvalue()


def test_complete_hdu_checksum_without_datasum(example):
    item = ffi.parse(example, plan.plan()[0])
    assert "DATASUM" not in item.metadata
    assert item.pixels.shape == (2048, 2048)
    assert item.pixels.flags.c_contiguous
    assert item.pixels[0, 0] == 17.5 and item.pixels[-1, -1] == -5.125
    assert np.isnan(item.pixels[100, 301])
    assert item.record()["quality"] == 4 and item.record()["nonfinite"] == 1
    assert item.record()["pixel_sha256"] == plan.digest(item.pixels.astype("<f4").tobytes())


def test_damage_in_padding_and_science_pixels(example):
    for i in (-1, -5000, len(example) // 3):
        broken = bytearray(example)
        broken[i] ^= 1
        with pytest.raises(ValueError, match="checksum"):
            ffi.parse(bytes(broken), plan.plan()[0])
    with pytest.raises(ValueError, match="length"):
        ffi.parse(example + b"\0", plan.plan()[0])
    with pytest.raises(ValueError, match="mismatch"):
        ffi.parse(example, plan.plan()[1])
    with pytest.raises(ValueError):
        ffi.parse(example[:5700], plan.plan()[0])


def test_receipt_checked_on_both_cache_and_new_image(tmp_path, example):
    f = plan.plan()[0]
    with patch.object(acquire, "fetch", return_value=example):
        with pytest.raises(ValueError, match="different image"):
            acquire.check(tmp_path, f, {"bytes": len(example)}, download=True)
        assert not acquire.path(tmp_path, f).exists()
        a = acquire.check(tmp_path, f, download=True)
        ok = {k: str(v) for k, v in a.record().items()}
    with patch.object(acquire, "fetch", side_effect=AssertionError):
        assert acquire.check(tmp_path, f, ok, download=True).sha256 == ok["sha256"]
        with pytest.raises(ValueError, match="different image"):
            acquire.check(tmp_path, f, {**ok, "sha256": "0" * 64})
        with pytest.raises(FileNotFoundError):
            acquire.check(tmp_path, plan.plan()[1])


@pytest.mark.parametrize(
    "status,header,body",
    [
        (200, "bytes 0-3/8", b"all"),
        (206, "bytes 1-4/8", b"1234"),
        (206, "bytes 0-3/3", b"1234"),
        (206, "bytes 0-3/8", b"oversized"),
        (206, "bytes 0-3/8", b"1234"),
    ],
)
def test_bounded_http(status, header, body):
    with patch.object(plan, "urlopen") as client:
        key = plan.plan()[0].key
        response = client.return_value.__enter__.return_value
        response.status = status
        response.headers = {"Content-Range": header}
        response.read.return_value = body
        response.geturl.return_value = plan.BUCKET + key
        if status == 206 and header == "bytes 0-3/8" and body == b"1234":
            assert plan.get(key, 4, last=3) == body
        else:
            with pytest.raises(ValueError):
                plan.get(key, 4, last=3)
        client.assert_called_once()
