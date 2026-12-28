import numpy as np
import pytest
import torch

from survey import backgrounds, faint, injections, scoring, synthetic, tensors


def bank():
    u = torch.arange(-58, 59) / 9.0
    k = torch.exp(-u.square())
    grid = (k[:, None] * k[None, :]).reshape(13, 9, 13, 9).permute(1, 3, 0, 2)
    return grid.expand(16, 5, 5, 9, 9, 13, 13)


def test_same_draw_and_orientation():
    field = np.arange(2048 * 2048, dtype=np.float32).reshape(2048, 2048)
    rows = backgrounds.draw(field, 7, 61)
    assert np.all(rows[:, 0] == 7)
    np.testing.assert_array_equal(rows, backgrounds.draw(field, 7, 61))
    xy = rows[:, 1:3].astype(int)
    p = rows[:, 3:].reshape(-1, 13, 13)
    for i, j in [(0, 0), (1, 0), (-6, -6), (6, -2), (0, 6)]:
        np.testing.assert_array_equal(p[:, 6 + j, 6 + i], field[xy[:, 1] + j, xy[:, 0] + i])
    with pytest.raises(ValueError):
        backgrounds.draw(field, 16, 5)


def test_equal_background_control():
    sky = torch.from_numpy(backgrounds.draw(np.full((2048, 2048), 115, np.float32), 2, 88)[:32])
    renderer = synthetic.Renderer(bank())
    tensors.seed(145)
    real, good = faint.inject(renderer, sky)
    tensors.seed(145)
    blank, valid = faint.inject(renderer, sky, True)
    torch.testing.assert_close(real.truth, blank.truth, rtol=0, atol=0)
    torch.testing.assert_close(real.stamp, blank.stamp, rtol=0, atol=0)
    assert good.all() and valid.all()
    vertex = faint.log_peak(real.stamp)
    assert (vertex - real.truth).abs().max() < 0.03


def test_features_and_masked_loss():
    tensors.seed(56)
    a = torch.rand(60, 89)
    a[:, 48] = 1
    peak = faint.log_peak(a[:, 8:])
    np.testing.assert_allclose(peak.numpy(), scoring.log_peak(a.double().numpy()), atol=1.0e-6)
    ids = torch.arange(60) % 16
    model = faint.Faint()
    p, s = model(ids, a[:, :2], a[:, 8:], a[:, 2:3], a[:, 6:8])
    assert (p - peak).abs().max() <= 0.301
    valid = ids != 3
    p.retain_grad()
    loss = faint.objective(p, s, peak, valid)
    loss.backward()
    assert torch.isfinite(p.grad).all()
    assert not p.grad[~valid].any() and p.grad[valid].abs().sum() > 0
    assert faint.objective(p, s, peak, torch.zeros_like(valid)) == 0


def test_ranked_half_includes_median():
    truth = torch.zeros(6, 2)
    predict = torch.stack([torch.arange(6), torch.zeros(6)], -1)
    valid = torch.arange(6) > 0
    row = injections.row("field", "model", truth, predict, valid, -torch.arange(6))
    assert row["kept"] == 5 and float(row["p50_pixel"]) == 3
    assert float(row["rank_half_p50"]) == 4


def test_frozen_weights(tmp_path):
    from survey import weights

    weights.check(tmp_path, write=True)
    weights.check(tmp_path)
    assert len(list(tmp_path.glob("*.bin"))) == 13
    (tmp_path / "centroid-313.bin").write_bytes(b"")
    with pytest.raises(ValueError, match="mismatch"):
        weights.check(tmp_path)
