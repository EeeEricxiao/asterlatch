import numpy as np
import pytest
import torch
from numpy.testing import assert_allclose

from survey import acquire, fingerprint, native, probes, shape_study, tensors


def matrix(size=512):
    x = np.zeros((size, native.COLUMNS), np.float32)
    cell = np.arange(size) // 8
    x[:, 0] = cell % 8 * 256 + 100
    x[:, 1] = cell // 8 * 256 + 100
    x[:, 8:] = np.random.default_rng(5).uniform(-0.01, 0.1, (size, 81))
    x[:, 8 + 40] = 1
    return x


@pytest.mark.parametrize("kind,n", [("spatial", 16208), ("blind", 16024)])
def test_bag_order_and_location(kind, n):
    tensors.seed(9)
    model = fingerprint.Fingerprint(kind)
    assert sum(p.numel() for p in model.parameters()) == n
    p, v = fingerprint.transform(torch.from_numpy(matrix(73)))
    assert v.max() == 4 and v.min() == 0
    assert p.shape == (73, 2)
    q = model(p, v)
    assert q.shape == (73, 16)
    torch.testing.assert_close(model(p.flip(0), v.flip(0)).mean(0), q.mean(0))
    assert torch.equal(model(-p, v), q) == (kind == "blind")


def test_legendre_order():
    p = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    assert_allclose(
        fingerprint.basis(p),
        [[1, 1.7, 0, 2, 0, -1, 2, 0, -1.7, 0], [1, 0, 1.7, -1, 0, 2, 0, -1.7, 0, 2]],
        atol=1e-6,
    )


def test_native_write_read(tmp_path):
    tensors.seed(41)
    model = fingerprint.Fingerprint()
    file = tmp_path / "f.bin"
    tensors.save(model, file)
    other = tensors.restore(fingerprint.Fingerprint(), file)
    assert tensors.encode(other) == tensors.encode(model)
    first = float(next(model.parameters()).flatten()[0].detach())
    assert np.frombuffer(file.read_bytes(), "<f4")[0] == first
    with pytest.raises(ValueError, match="size"):
        tensors.restore(fingerprint.Fingerprint("blind"), file)
    with torch.no_grad():
        next(model.parameters())[0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        tensors.encode(model)


def test_template_control():
    a = np.stack([matrix() for _ in range(16)])
    a[:, :, 8] = np.arange(16)[:, None] / 16.0
    bank = shape_study.template_fit(a, np.arange(16))
    assert bank.shape == (16, 64, 81)
    assert (shape_study.templates(bank, a[5]).argmax(-1) == 5).all()
    with pytest.raises(ValueError, match="coverage"):
        shape_study.template_fit(a[:, :-1], np.arange(16))


def test_group_budget_accounts_for_empty_and_partial_sets():
    f = acquire.frames("validation")[7]
    v = np.zeros((45, 16))
    v[:, f.sensor] = 9
    result = list(shape_study.scores("model", 1, f, v))
    assert [(r[4], r[5], r[6]) for r in result] == [
        (1, 45, 45),
        (4, 11, 11),
        (16, 2, 2),
        ("all", 1, 1),
    ]
    assert result[-1][-1] == 7
    empty = list(shape_study.scores("model", 1, f, v[:0]))
    assert empty[-1][-3:] == (0, 1, -1)
    with pytest.raises(ValueError, match="predictions"):
        list(shape_study.scores("model", 1, f, v[:, 1:]))
    with pytest.raises(ValueError, match="development"):
        probes.extract(None, "test")
    with pytest.raises(ValueError, match="development"):
        probes.path(None, "test")


def test_wrong_pixel_format():
    with pytest.raises(ValueError, match="float32"):
        native.detect(np.empty((2048, 2048), dtype=np.uint16))
    with pytest.raises(ValueError, match="2048"):
        native.detect(np.zeros((2048, 2047), np.float32))
