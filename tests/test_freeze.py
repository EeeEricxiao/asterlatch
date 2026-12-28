import hashlib
import json

import pytest

from survey import freeze


def test_strict_manifest(monkeypatch, tmp_path):
    p = tmp_path / "test.json"
    monkeypatch.setattr(freeze, "LOCK", p)
    data = freeze.payload("1" * 40)
    obj = json.loads(data)
    assert "models/centroid.bin" in obj["repo"]
    assert "survey/freeze.py" in obj["repo"]
    assert "src/solve.rs" in obj["repo"]
    assert "survey/records/test-sources.csv" not in obj["repo"]
    p.write_bytes(data)
    assert freeze.verify() == hashlib.sha256(data).hexdigest()
    obj["repo"]["src/solve.rs"] = "0" * 64
    p.write_text(json.dumps(obj), encoding="ascii")
    with pytest.raises(ValueError, match="src/solve.rs"):
        freeze.verify()
    with pytest.raises(ValueError):
        freeze.payload("../../not-a-revision")
    with pytest.raises(ValueError):
        freeze.auxiliary(p)


def test_final_lock_when_present():
    if freeze.LOCK.exists():
        assert len(freeze.verify()) == 64
