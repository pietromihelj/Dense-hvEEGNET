import numpy as np
import pytest
import torch

from dhveegnet.losses import softdtw_cells
from dhveegnet.losses.softdtw import dtw, soft_dtw
from dhveegnet.losses.vae import gaussian_kl, reconstruction_terms
from dhveegnet.metrics import reconstruction as R


def naive_soft_dtw(x, y, gamma):
    """Textbook double loop, differentiated by autograd."""
    t = len(x)
    inf = torch.tensor(float("inf"), dtype=x.dtype)
    r = [[inf] * (t + 1) for _ in range(t + 1)]
    r[0][0] = torch.zeros((), dtype=x.dtype)
    for i in range(1, t + 1):
        for j in range(1, t + 1):
            previous = torch.stack([r[i - 1][j], r[i][j - 1], r[i - 1][j - 1]])
            r[i][j] = (x[i - 1] - y[j - 1]) ** 2 - gamma * torch.logsumexp(-previous / gamma, 0)
    return r[t][t]


@pytest.mark.parametrize("gamma", [0.1, 1.0, 5.0])
@pytest.mark.parametrize("length", [1, 2, 9])
def test_soft_dtw_value_and_gradient_match_reference(gamma, length):
    x, y = torch.randn(3, length) * 2, torch.randn(3, length) * 2
    mine = x.clone().requires_grad_(True)
    value = soft_dtw(mine, y, gamma, chunk=2)       # chunk smaller than the batch
    (value * torch.tensor([1.0, 2.0, 3.0])).sum().backward()
    for i in range(3):
        ref_x = x[i].double().requires_grad_(True)
        ref = naive_soft_dtw(ref_x, y[i].double(), gamma)
        ref.backward()
        assert value[i].item() == pytest.approx(ref.item(), rel=1e-4, abs=1e-4)
        torch.testing.assert_close(mine.grad[i], (i + 1) * ref_x.grad.float(), rtol=1e-3, atol=1e-4)


def test_soft_dtw_gradient_is_stable_on_long_large_signals():
    x = (torch.randn(4, 300) * 50).requires_grad_(True)
    soft_dtw(x, torch.randn(4, 300) * 50).sum().backward()
    assert torch.isfinite(x.grad).all()


def test_dtw_cost_and_path_length():
    x = torch.tensor([[0.0, 1.0, 2.0, 3.0]])
    cost, length = dtw(x, x)
    assert cost.item() == 0 and length.item() == 4
    cost, length = dtw(torch.tensor([[0.0, 0.0, 1.0]]), torch.tensor([[0.0, 1.0, 1.0]]))
    assert cost.item() == 0 and length.item() == 4


def test_kl_is_zero_for_identical_gaussians():
    mu, lv = torch.randn(4, 3), torch.randn(4, 3)
    assert gaussian_kl(mu, lv, mu, lv).abs().max() < 1e-6
    assert gaussian_kl(mu + 1, lv, mu, lv).min() > 0


def test_metrics_on_identical_and_shifted_signals():
    sfreq = 250.0
    t = np.arange(1000) / sfreq
    x = np.stack([np.sin(2 * np.pi * 10 * t), np.cos(2 * np.pi * 6 * t)])[None].astype(np.float32) * 10
    same = R.all_metrics(x, x.copy(), sfreq)
    for key in ("dtw", "nrmse", "corr_mae", "plv_mae", "band_alpha_rel_error"):
        assert np.abs(same[key]).max() < 1e-5, key
    np.testing.assert_allclose(same["pcc"], 1, atol=1e-5)
    flipped = R.all_metrics(x, -x, sfreq)
    np.testing.assert_allclose(flipped["pcc"], -1, atol=1e-5)
    np.testing.assert_allclose(flipped["nrmse"], 2, atol=1e-3)
    power = R.band_power(x, sfreq)
    assert power["alpha"][0, 0] == pytest.approx(50, rel=0.02)   # sine of amplitude 10


def test_reconstruction_terms_and_weights():
    x, y = torch.randn(2, 1, 3, 50), torch.randn(2, 1, 3, 50)
    cfg = {"dtw_weight": 1.0, "mse_weight": 1.0, "gamma": 0.01, "dtw_chunk": 4}
    terms = reconstruction_terms(x, y, cfg)
    torch.testing.assert_close(terms["mse"], ((x - y) ** 2).mean(-1).sum((1, 2)) * 50)
    assert (terms["dtw"] <= terms["mse"] + 1e-3).all()      # the diagonal is one of the paths
    assert set(reconstruction_terms(x, y, {**cfg, "mse_weight": 0.0})) == {"dtw"}
    assert set(reconstruction_terms(x, y, {**cfg, "dtw_weight": 0.0})) == {"mse"}


@pytest.mark.parametrize("gamma,length", [(1.0, 1), (1.0, 17), (0.1, 12)])
def test_cuda_cell_functions_match_the_torch_backend(gamma, length):
    """The GPU kernels run these functions once per cell; here they run in a loop."""
    torch.manual_seed(0)
    pairs = 3
    x, y = torch.randn(pairs, length) * 5, torch.randn(pairs, length) * 5
    mine = x.clone().requires_grad_(True)
    value = soft_dtw(mine, y, gamma, backend="torch")
    value.sum().backward()

    X, Y = x.t().numpy().copy(), y.t().numpy().copy()
    R = np.full((length, length, pairs), np.nan, dtype=np.float32)
    E = np.full((3, length, pairs), np.nan, dtype=np.float32)
    grad = np.zeros((length, pairs), dtype=np.float32)
    g = np.float32(gamma)
    diagonals = [(k, range(max(0, k - length + 1), min(k, length - 1) + 1)) for k in range(2 * length - 1)]
    for k, rows in diagonals:
        for i in rows:
            for b in range(pairs):
                softdtw_cells.forward_cell(R, X, Y, b, i, k, g)
    for k, rows in reversed(diagonals):
        for i in rows:
            for b in range(pairs):
                softdtw_cells.backward_cell(R, E, grad, X, Y, b, i, k, g)
    torch.testing.assert_close(torch.from_numpy(R[-1, -1]), value.detach(), rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(torch.from_numpy(grad.T), mine.grad, rtol=1e-3, atol=1e-3)


def test_plv_is_reported_per_band():
    sfreq = 250.0
    x = np.random.default_rng(0).standard_normal((2, 3, 1000)).astype(np.float32) * 10
    plv = R.plv_mae(x, x.copy(), sfreq)
    assert set(plv) == {"plv_mae", *(f"plv_mae_{b}" for b in R.PLV_BANDS)}
    assert all(v.shape == (2,) and np.abs(v).max() < 1e-6 for v in plv.values())


def test_plv_matches_the_scipy_reference():
    """Same filter, edge extension and Hilbert transform done with scipy."""
    from scipy.signal import butter, hilbert, sosfiltfilt

    sfreq, rng = 250.0, np.random.default_rng(1)
    common = rng.standard_normal((4, 1, 1000))
    x = (common + rng.standard_normal((4, 5, 1000))).astype(np.float32) * 10
    y = x + rng.standard_normal(x.shape).astype(np.float32) * 5
    mine = R.plv_mae(x, y, sfreq)
    off = ~np.eye(5, dtype=bool)

    def matrix(a, band):
        sos = butter(4, band, btype="bandpass", fs=sfreq, output="sos")
        # odd extension of a whole window on both sides, filtered forwards and backwards
        left = 2 * a[..., :1] - a[..., 1:][..., ::-1]
        right = 2 * a[..., -1:] - a[..., :-1][..., ::-1]
        filtered = sosfiltfilt(sos, np.concatenate([left, a, right], -1), axis=-1, padlen=0)
        u = np.exp(1j * np.angle(hilbert(filtered, axis=-1)[..., a.shape[-1] - 1:2 * a.shape[-1] - 1]))
        return np.abs(u @ u.conj().transpose(0, 2, 1)) / a.shape[-1]

    for name, band in R.PLV_BANDS.items():
        ref = np.abs(matrix(x, band) - matrix(y, band))[:, off].mean(-1)
        np.testing.assert_allclose(mine[f"plv_mae_{name}"], ref, atol=0.002, err_msg=name)


@pytest.mark.parametrize("length", [1, 2, 17])
def test_dtw_cuda_cell_matches_the_torch_backend(length):
    torch.manual_seed(0)
    pairs = 3
    x, y = torch.randn(pairs, length) * 5, torch.randn(pairs, length) * 5
    ref_cost, ref_steps = dtw(x, y, backend="torch")
    X, Y = x.t().numpy().copy(), y.t().numpy().copy()
    cost = np.full((3, length, pairs), np.nan, dtype=np.float32)
    steps = np.full((3, length, pairs), np.nan, dtype=np.float32)
    for k in range(2 * length - 1):
        for i in range(max(0, k - length + 1), min(k, length - 1) + 1):
            for b in range(pairs):
                softdtw_cells.dtw_cell(cost, steps, X, Y, b, i, k)
    last = (2 * length - 2) % 3
    torch.testing.assert_close(torch.from_numpy(cost[last, -1]), ref_cost, rtol=1e-4, atol=1e-3)
    assert torch.equal(torch.from_numpy(steps[last, -1]), ref_steps.float())
