"""Cross-checks between the C++ trainer, the PyTorch trainer and the data format."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from phragmosis.training.data import open_records, record_to_fen, features  # noqa: E402
from phragmosis.training.torch_trainer import build_model, decode_batch, load_pfw_into, save_pfw  # noqa: E402


@pytest.fixture(scope="module")
def dataset(tmp_path_factory, engine_path):
    d = tmp_path_factory.mktemp("data")
    out = d / "games.bin"
    subprocess.run(
        [str(engine_path), "datagen", "games=8", "threads=2", "nodes=1500", "eval=hce", "seed=99", f"out={out}"],
        check=True,
        capture_output=True,
        timeout=300,
    )
    return out


def test_records_are_legal_quiet_positions(dataset):
    chess = pytest.importorskip("chess")
    recs = open_records(dataset)
    assert len(recs) > 50
    for r in recs:
        board = chess.Board(record_to_fen(r))
        assert board.king(chess.WHITE) is not None and board.king(chess.BLACK) is not None
        assert not board.is_check(), "positions in check must not be recorded"
        assert r["result"] in (0, 1, 2)
        # the side not to move must not be in check either (legal position)
        assert not board.was_into_check()


def test_vectorised_decoder_matches_reference(dataset):
    recs = np.array(open_records(dataset))
    us, them, _, _ = decode_batch(recs)
    for i in range(len(recs)):
        fu, ft = features(recs[i])
        assert sorted(x for x in us[i] if x != 768) == sorted(fu)
        assert sorted(x for x in them[i] if x != 768) == sorted(ft)


def _read_train_loss(text: str) -> float:
    for line in text.splitlines():
        if line.startswith("train epoch="):
            return float(line.split("train_loss=")[1].split()[0])
    raise AssertionError("no epoch line in trainer output:\n" + text)


@pytest.mark.parametrize("wdl_scale", ["400", "174.3"])
def test_cpp_and_torch_trainers_agree(dataset, tmp_path, engine_path, wdl_scale):
    """Same start network, one full-batch Adam step: same loss, same update directions."""
    torch.manual_seed(5)
    model = build_model(64)
    with torch.no_grad():  # larger activations so that many neurons are in the active SCReLU range
        model.ft.weight.mul_(4.0)
        model.ft.weight[768].zero_()
        model.ft_bias.uniform_(0.0, 0.5)
    init = tmp_path / "init.pfw"
    save_pfw(model, init)

    common = dict(lr="0.0001", batch="1000000")
    cpp_out = tmp_path / "cpp"
    res_c = subprocess.run(
        [str(engine_path), "train", f"data={dataset}", f"out={cpp_out}", f"init={init}", "epochs=1", "val=0",
         f"lr={common['lr']}", "lr_final=1", f"batch={common['batch']}", "threads=2", f"wdl_scale={wdl_scale}"],
        check=True, capture_output=True, text=True, timeout=300,
    )
    py_out = tmp_path / "py"
    res_p = subprocess.run(
        [sys.executable, "-m", "phragmosis.training.torch_trainer", "--data", str(dataset), "--out", str(py_out),
         "--init", str(init), "--hidden", "64", "--epochs", "1", "--val", "0", "--lr", common["lr"], "--lr-final", "1",
         "--batch", common["batch"], "--threads", "2", "--device", "cpu", "--wdl-scale", wdl_scale],
        check=True, capture_output=True, text=True, timeout=300,
    )
    loss_c, loss_p = _read_train_loss(res_c.stdout), _read_train_loss(res_p.stdout)
    assert loss_c == pytest.approx(loss_p, rel=1e-4)

    before = build_model(64)
    load_pfw_into(before, init)
    after_c, after_p = build_model(64), build_model(64)
    load_pfw_into(after_c, cpp_out / "epoch_1.pfw")
    load_pfw_into(after_p, py_out / "epoch_1.pfw")

    def deltas(m):
        return torch.cat([
            (m.ft.weight[:768] - before.ft.weight[:768]).flatten(),
            (m.ft_bias - before.ft_bias).flatten(),
            (m.out.weight - before.out.weight).flatten(),
            (m.out.bias - before.out.bias).flatten(),
        ]).detach()

    dc, dp = deltas(after_c), deltas(after_p)
    lr = float(common["lr"])
    clear = (dc.abs() > 0.5 * lr) & (dp.abs() > 0.5 * lr)
    assert int(clear.sum()) > 1000, "too few parameters received a clear update"
    agree = (torch.sign(dc[clear]) == torch.sign(dp[clear])).float().mean().item()
    assert agree > 0.995, f"update directions agree only for {agree:.3%} of parameters"


def test_wdl_scale_fit_recovers_a_known_scale(tmp_path):
    from phragmosis.training.data import RECORD_DTYPE, fit_wdl_scale

    rng = np.random.default_rng(3)
    n = 400_000
    rec = np.zeros(n, dtype=RECORD_DTYPE)
    score = rng.normal(0, 250, n).clip(-1999, 1999).astype(np.int16)
    p_white = 1 / (1 + np.exp(-score / 210.0))  # results drawn at a known scale (no draws)
    rec["score"] = score
    rec["result"] = np.where(rng.random(n) < p_white, 2, 0)
    rec["stm"] = rng.integers(0, 2, n)
    path = tmp_path / "synthetic.bin"
    rec.tofile(path)
    scale, used = fit_wdl_scale([path])
    assert used == n and scale == pytest.approx(210.0, rel=0.03)
    scale_half, used_half = fit_wdl_scale([path], max_positions=n // 2)
    assert used_half == n // 2 and scale_half == pytest.approx(210.0, rel=0.05)
