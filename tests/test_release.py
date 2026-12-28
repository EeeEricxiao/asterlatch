"""Checks of the distributed research evidence and lab packaging boundaries."""

import json

import numpy as np
import pytest

from lab import assets, build
from survey import atlas, freeze, plan, refit, report, reproduce


def test_report_matches_measured_panels():
    r = report.report()
    assert report.encode(r) == report.SUMMARY.read_bytes()
    assert r["test_images"] == 208
    assert r["hybrid_outside"] == ["s0024-1-2"]
    assert r["plate"]["hybrid"]["correct_sensor"] == 208
    assert r["plate"]["pooled"]["returned"] == 206
    assert r["gaia"]["hybrid/faint"]["peaks"] == 5654
    assert r["post_hoc"]["over_21"]["hybrid/faint"]["nonempty"] == 21
    assert r["freeze_sha256"] == freeze.verify()


@pytest.mark.parametrize(
    "key,value", [("hip_digest", ""), ("sensor", "8"), ("pass", "0"), ("center", "inf")]
)
def test_reject_bad_pairing(key, value):
    entries = report.rows("plates-test")
    entries[1][key] = value
    with pytest.raises(ValueError):
        report.plates(entries)


def test_detector_denominators_count_groups_not_frames():
    scores = report.shape()
    assert len(scores) == 10
    assert scores["spatial-91"]["1"]["groups"] == 208 * 512
    assert scores["blind-93"]["16"]["groups"] == 208 * 32
    assert scores["templates"]["all"]["correct"] == 207


def test_no_silent_duplicate_or_unavailable_panel():
    with pytest.raises(ValueError, match="duplicate"):
        report.keyed([{"i": 1}, {"i": 1}], "i")
    seq = report.rows("faint-test")
    seq[1]["peaks"] = "4"
    with pytest.raises(ValueError, match="unpaired"):
        report.gaia(seq[:2], [seq[0]["frame"]], [("hybrid", "hybrid"), ("geometric", "log")])


def test_tolerance_preserves_counts_and_rejections():
    assert reproduce.differences(b"a,b\n1,2.3\n", b"a,b\n1,2.300001\n") == 0
    assert reproduce.differences(b"a,b\n1,2.3\n", b"a,b\n01,2.3\n") == 1
    assert reproduce.differences(b"a,b\nok,2.3\n", b"a,b\nsupport,\n") == 2
    assert not reproduce.similar("inf", "1.0000000")
    with pytest.raises(ValueError):
        reproduce.differences(b"a,b\nx,1\n", b"a,b\nx,1\nx,2\n")


def test_retraining_receipt_matches_all_expected_files():
    expected = dict(refit.expectations())
    seen = report.rows("replay")
    assert len(seen) == len(expected) == 22
    for r in seen:
        assert expected.pop(r["file"]) == r["expected"] == r["observed"]
        assert r["identical"] == "1"
    assert not expected


def test_atlas_quantization_and_axis_order():
    a = np.arange(1089) / 100
    raw = atlas.encode("a", a)
    assert raw["y00_x02"] == 2 and raw["y02_x00"] == 66
    for case in [a[:-1], a - 1, a * 100, a * np.nan]:
        with pytest.raises(ValueError):
            atlas.encode("x", case)
    for row, estimate in zip(report.rows("atlas"), json.loads(build.evidence())[0], strict=True):
        values = np.array([int(row[k]) / 100 for k in atlas.FIELDS[1:]])
        grid, _, center, worst = estimate[:4]
        assert abs(values.max() - worst) <= 0.005001
        assert abs(values[544] - center) <= 0.005001
        assert abs(np.quantile(values, 0.95) - grid) <= 0.005001


def test_explorer_uses_aggregate_records_and_keeps_missing_entries():
    data = json.loads(build.evidence())
    assert len(data) == 7 and all(len(a) == 208 for a in data)
    assert sum(r[0] is None for r in data[-1]) == 2
    p = json.loads(build.atlas())
    assert len(p["checks"]) == 23
    assert sum(r[-3] for r in p["checks"].values()) == 1590
    assert p["checks"]["161"][-3:] == [178, 174, 0]
    assert assets.receipt()["bytes"] == str(assets.PREFIX_BYTES)
    assert freeze.AUXILIARY["stars.acat"] == assets.CHECKSUM


def test_rendering_has_no_remote_scripts_or_offline_connect():
    fake = {"module": b"wasm", "catalog": b"table", "example": b"pixels"}
    offline = build.page(fake, True)
    split = build.page(fake, False)
    assert b"connect-src 'none'" in offline
    assert b"connect-src 'self'" in split
    assert b"<script src=" not in offline
    assert b"<script src=" not in split
    for raw in fake.values():
        assert plan.digest(raw).encode("ascii") in offline


def test_preview_orientation_dynamic_range_and_bad_pixels():
    pixels = np.full((2048, 2048), 120.0, dtype="<f4")
    pixels[:8, :8] = np.nan
    pixels[0, 7] = 400
    pixels[-1, -1] = 1e7
    pixels[8:16, :8] = np.inf
    sample = pixels.tobytes()
    preview = np.frombuffer(build.thumbnail(sample), dtype=np.uint8).reshape(256, 256)
    assert 0 < preview[-1, 0] < preview[0, -1] == 255
    assert np.count_nonzero(preview) == 2
    with pytest.raises(ValueError, match="thumbnail source"):
        build.thumbnail(sample[:-4])


def test_reject_substituted_demo_input(tmp_path):
    stub = tmp_path / "prefix"
    stub.write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="prefix size"):
        assets.get(stub)
    with pytest.raises(ValueError, match="module"):
        build.pack(stub, stub, stub)
    with pytest.raises(ValueError, match="science plane"):
        assets.unpack(stub.read_bytes())


def test_all_replayed_tables_match_distributed_records():
    receipts = report.rows("measurement-replay")
    assert len(report.keyed(receipts, "file")) == 16
    for row in receipts:
        assert row["different_values"] == "0" and row["identical"] == "1"
        expected = plan.digest((plan.RECORDS / row["file"]).read_bytes())
        assert expected == row["observed"] == row["expected"]


def test_reject_embedded_checkout_paths():
    signature = b"\x00asm\x01\x00\x00\x00"
    build.verify_wasm(signature + b"asterlatch/src/detect.rs")
    with pytest.raises(ValueError, match="build path"):
        build.verify_wasm(signature + str(build.LAB.parent).encode() + b"/src/detect.rs")
