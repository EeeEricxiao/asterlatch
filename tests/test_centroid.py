import pytest
import torch

from survey import centroid, synthetic, tensors


def test_spatial_weights_exact_labels():
    a = torch.tensor([0, 512, 1024, 1535, 2047, 255, 1534, 1534.5])
    cell, w = synthetic.weights(a)
    assert cell.tolist() == [0, 1, 2, 3, 3, 0, 2, 2]
    torch.testing.assert_close(
        w, torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 255 / 512, 510 / 511, 510.5 / 511])
    )


@pytest.fixture(scope="module")
def renderer():
    tensors.seed(101)
    return synthetic.Renderer(torch.rand(16, 5, 5, 9, 9, 13, 13))


def test_exact_phase_and_vertical_axis(renderer):
    # Reconstruct the source indexed by [sensor, row, column, dy, dx].
    tensors.seed(101)
    v = torch.rand(16, 5, 5, 9, 9, 13, 13)
    ids = torch.tensor([2, 15, 0, 5])
    positions = torch.tensor([[1024.0, 0.0], [2047.0, 2047.0], [0.0, 0.0], [512.0, 1535.0]])
    shift = torch.tensor([[-4.0, 4.0], [4.0, -4.0], [2.0, -3.0], [-1.0, 2.0]]) / 9
    expected = torch.stack(
        [v[2, 0, 2, 0, 8], v[15, 4, 4, 8, 0], v[0, 0, 0, 7, 2], v[5, 3, 1, 2, 5]]
    )
    torch.testing.assert_close(renderer.render(ids, positions, shift), expected)


def test_interpolate_boundary_and_outer_wing(renderer):
    ids = torch.tensor([0, 0, 0, 15, 15])
    p = torch.tensor([[0.0, 0.0], [512.0, 0.0], [256.0, 0.0], [2047.0, 2047.0], [2047.0, 2047.0]])
    shift = torch.tensor([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.5, 0.5], [-0.5, -0.5]])
    values = renderer.render(ids, p, shift)
    torch.testing.assert_close(values[2], (values[0] + values[1]) / 2.0)
    torch.testing.assert_close(values[3, 1:, 1:], values[4, :-1, :-1])
    assert 0 <= values.min() <= values.max() <= 1
    assert values[3, 0, 0] < 0.25
    assert values[4, -1, -1] < 0.25


def test_exact_integer_recenter(renderer):
    im = torch.full((2, 13, 13), 300.0)
    im[0, 7, 5] += 1450.0
    im[1, 4, 8] += 76000.0
    pos, stamp, peak, m = renderer.observe(im)
    assert pos.tolist() == [[-1.0, 1.0], [2.0, -2.0]]
    assert stamp[:, 40].tolist() == [1.0, 1.0]
    assert peak.flatten().tolist() == [1450.0, 76000.0]
    assert m.abs().max() == 0


def test_student_likelihood_and_limits():
    e = torch.tensor([[0.02, 0.01], [0, 0]], requires_grad=True)
    scale = torch.zeros(2, requires_grad=True)
    loss = centroid.objective(e, scale, torch.zeros_like(e))
    assert loss.item() == pytest.approx(1.25 * torch.log1p(torch.tensor(0.0005 / 3.0)).item())
    loss.backward()
    assert e.grad[0, 0] > e.grad[0, 1] > e.grad[1, 0]
    assert scale.grad[1] > scale.grad[0]
    net = centroid.Centroid()
    p, s = net(
        torch.tensor([1, 5]), torch.zeros((2, 2)), torch.ones((2, 81)), torch.ones((2, 1)), e
    )
    assert (p - e).abs().max() <= 0.4
    assert -5.8 <= s.min() <= s.max() <= -0.5


def test_reproducible_batch(renderer):
    tensors.seed(5)
    a = renderer.draw(32)
    tensors.seed(5)
    b = renderer.draw(32)
    for name in vars(a):
        x, y = getattr(a, name), getattr(b, name)
        assert torch.isfinite(x).all()
        assert torch.equal(x, y)
