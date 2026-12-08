"""PyTorch trainer for the phragmosis NNUE (GPU when available, CPU otherwise).

Implements exactly the model, loss and file formats of the C++ trainer
(engine/src/trainer.cpp), so either trainer can produce a candidate network:

    model   768 -> H (shared weights, two perspectives) -> SCReLU -> 2H -> 1
    target  lambda * result + (1 - lambda) * sigmoid(score / wdl_scale)
    loss    mean squared error between sigmoid(output_cp / wdl_scale) and target
            (output_cp: the network output in centipawns, 400 per unit)

Usage:
    python -m phragmosis.training.torch_trainer --data data/gen0 --out runs/r1 \
        --hidden 256 --epochs 20 --device auto

Every epoch prints a line starting with "train epoch=" (the same key=value
format as the C++ trainer), appends to metrics.jsonl, writes a float network
(.pfw) and a resumable checkpoint. SIGINT/SIGTERM stop after the current
batch (exit code 3).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import struct
import sys
import time
from pathlib import Path

import numpy as np

from .data import RECORD_DTYPE, data_files, open_records

INPUTS = 768
QA, QB = 255, 64
SCALE = 400.0
PFW_MAGIC = b"PHRF"
PFW_VERSION = 1

_stop = False


def _handle_stop(signum, frame):  # noqa: ARG001
    global _stop
    _stop = True


def select_device(requested: str = "auto"):
    """Returns (torch.device, description). Never fails: falls back to CPU."""
    import torch

    if requested.startswith("rocm"):  # ROCm builds of PyTorch address AMD GPUs as "cuda"
        requested = "cuda" + requested[4:]
    if requested not in ("auto", "cpu"):
        try:
            dev = torch.device(requested)
            torch.zeros(1, device=dev)
            return dev, requested
        except Exception as exc:  # pragma: no cover - depends on hardware
            print(f"train note: device {requested} unavailable ({exc}); using CPU", flush=True)
            return torch.device("cpu"), "cpu"
    if requested == "auto":
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            backend = "rocm" if getattr(torch.version, "hip", None) else "cuda"
            return torch.device("cuda:0"), f"{backend}:{name}"
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps"), "mps"
    return torch.device("cpu"), "cpu"


def decode_batch(recs: np.ndarray):
    """Vectorised record decoding.

    Returns (us_idx, them_idx, stm_score, stm_result) where the index arrays
    have shape (N, 32) and use 768 as padding.
    """
    n = len(recs)
    occ = recs["occ"].astype("<u8")
    bits = np.unpackbits(occ.view(np.uint8).reshape(n, 8), axis=1, bitorder="little").astype(bool)  # (N, 64)
    nib = recs["pieces"]
    codes = np.empty((n, 32), dtype=np.int64)
    codes[:, 0::2] = nib & 0xF
    codes[:, 1::2] = nib >> 4
    order = np.cumsum(bits, axis=1) - 1  # k-th piece for every occupied square
    rows, sqs = np.nonzero(bits)
    piece = codes[rows, order[rows, sqs]]
    colour, ptype = piece // 6, piece % 6
    stm = recs["stm"].astype(np.int64)[rows]

    us_side = (colour != stm).astype(np.int64)
    us_sq = np.where(stm == 0, sqs, sqs ^ 56)
    them_side = (colour == stm).astype(np.int64)
    them_sq = np.where(stm == 0, sqs ^ 56, sqs)
    us_feat = us_side * 384 + ptype * 64 + us_sq
    them_feat = them_side * 384 + ptype * 64 + them_sq

    slot = order[rows, sqs]
    us_idx = np.full((n, 32), INPUTS, dtype=np.int64)
    them_idx = np.full((n, 32), INPUTS, dtype=np.int64)
    us_idx[rows, slot] = us_feat
    them_idx[rows, slot] = them_feat

    white = recs["stm"] == 0
    score = recs["score"].astype(np.float32)
    result = recs["result"].astype(np.float32) / 2.0
    stm_score = np.where(white, score, -score)
    stm_result = np.where(white, result, 1.0 - result)
    return us_idx, them_idx, stm_score, stm_result


def build_model(hidden: int):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self, h: int):
            super().__init__()
            self.hidden = h
            self.ft = nn.EmbeddingBag(INPUTS + 1, h, mode="sum", padding_idx=INPUTS)
            self.ft_bias = nn.Parameter(torch.zeros(h))
            self.out = nn.Linear(2 * h, 1)
            a = 1.0 / math.sqrt(INPUTS)
            b = 1.0 / math.sqrt(2 * h)
            with torch.no_grad():
                self.ft.weight.uniform_(-a, a)
                self.ft.weight[INPUTS].zero_()
                self.out.weight.uniform_(-b, b)
                self.out.bias.zero_()

        def forward(self, us, them):
            acc_us = self.ft(us) + self.ft_bias
            acc_them = self.ft(them) + self.ft_bias
            x = torch.cat([acc_us, acc_them], dim=1).clamp(0.0, 1.0).pow(2)
            return self.out(x).squeeze(1)

        def clip(self):
            with torch.no_grad():
                self.ft.weight.clamp_(-127.0, 127.0)
                self.ft_bias.clamp_(-127.0, 127.0)
                self.out.weight.clamp_(-127.0 / QB, 127.0 / QB)

    return Net(hidden)


def save_pfw(model, path: Path) -> None:
    """Writes the float network in the engine's .pfw format (atomic)."""
    h = model.hidden
    ftw = model.ft.weight.detach().cpu().numpy()[:INPUTS].astype("<f4")
    ftb = model.ft_bias.detach().cpu().numpy().astype("<f4")
    ow = model.out.weight.detach().cpu().numpy().reshape(-1).astype("<f4")
    ob = np.float32(model.out.bias.detach().cpu().numpy()[0])
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(PFW_MAGIC)
        f.write(struct.pack("<3I", PFW_VERSION, INPUTS, h))
        f.write(ftw.tobytes())
        f.write(ftb.tobytes())
        f.write(ow.tobytes())
        f.write(struct.pack("<f", float(ob)))
    os.replace(tmp, path)


def load_pfw_into(model, path: Path) -> None:
    import torch

    with open(path, "rb") as f:
        magic = f.read(4)
        version, inputs, h = struct.unpack("<3I", f.read(12))
        if magic != PFW_MAGIC or version != PFW_VERSION or inputs != INPUTS or h != model.hidden:
            raise ValueError(f"incompatible float network {path}")
        ftw = np.frombuffer(f.read(4 * INPUTS * h), dtype="<f4").reshape(INPUTS, h)
        ftb = np.frombuffer(f.read(4 * h), dtype="<f4")
        ow = np.frombuffer(f.read(8 * h), dtype="<f4")
        (ob,) = struct.unpack("<f", f.read(4))
    with torch.no_grad():
        model.ft.weight[:INPUTS] = torch.from_numpy(ftw.copy())
        model.ft_bias.copy_(torch.from_numpy(ftb.copy()))
        model.out.weight.copy_(torch.from_numpy(ow.copy()).view(1, -1))
        model.out.bias.fill_(ob)


def _mix64(x: np.ndarray) -> np.ndarray:
    x = (x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def load_dataset(paths, max_positions: int = 0, max_memory_mb: int = 0) -> np.ndarray:
    files = data_files(paths)
    if not files:
        raise FileNotFoundError("no training data files (*.bin)")
    total = sum(f.stat().st_size // RECORD_DTYPE.itemsize for f in files)
    if max_positions:
        total = min(total, max_positions)
    need_mb = total * RECORD_DTYPE.itemsize // (1 << 20) + 64
    if max_memory_mb and need_mb > max_memory_mb:
        raise MemoryError(f"training data needs about {need_mb} MB but the memory budget is {max_memory_mb} MB")
    parts, have = [], 0
    for f in files:
        recs = open_records(f)
        take = min(len(recs), total - have)
        if take <= 0:
            break
        parts.append(np.array(recs[:take]))
        have += take
    data = np.concatenate(parts) if len(parts) > 1 else parts[0]
    ok = (data["result"] <= 2) & (data["stm"] <= 1)
    return data[ok]


def train(args) -> int:
    import torch

    args.wdl_scale = min(max(float(args.wdl_scale), 50.0), 2000.0)

    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)
    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device, dev_name = select_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    data = load_dataset(args.data, args.maxpos, args.maxmem)
    game_hash = _mix64(data["game"].astype(np.uint64) ^ (np.uint64(args.seed) << np.uint64(32)))
    is_val = (game_hash % np.uint64(10000)) < np.uint64(int(args.val * 10000))
    if not is_val.any() and args.val > 0 and len(data):
        # Small data sets: hold out at least one whole game (the one with the smallest hash)
        held_game = data["game"][int(np.argmin(game_hash % np.uint64(10000)))]
        candidate = data["game"] == held_game
        if not candidate.all():
            is_val = candidate
    train_idx = np.nonzero(~is_val)[0]
    val_idx = np.nonzero(is_val)[0]
    if len(train_idx) == 0:
        print("train error: no training positions after the validation split", flush=True)
        return 1
    if len(val_idx) == 0:
        print("train note: no held-out games (the data holds a single game or val=0); "
              "validation loss is not available and the best epoch is chosen by training loss", flush=True)

    def val_text(v: float) -> str:
        return "n/a" if len(val_idx) == 0 else f"{v:.6g}"

    model = build_model(args.hidden)
    if args.init:
        load_pfw_into(model, Path(args.init))
        print(f"train init network={args.init} hidden={args.hidden}", flush=True)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    start_epoch, step = 0, 0
    ckpt_path = out / "checkpoint.pt"
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=False)
        if state.get("hidden") != args.hidden:
            print(f"train error: checkpoint hidden size {state.get('hidden')} != {args.hidden}", flush=True)
            return 1
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        start_epoch, step = int(state["epoch"]), int(state["step"])
        print(f"train resume checkpoint={args.resume} completed_epochs={start_epoch} step={step}", flush=True)

    batches_per_epoch = math.ceil(len(train_idx) / args.batch)
    total_steps = batches_per_epoch * args.epochs

    def lr_at(s: int) -> float:
        progress = min(1.0, s / max(1, total_steps))
        return args.lr * (args.lr_final + (1 - args.lr_final) * 0.5 * (1 + math.cos(math.pi * progress)))

    k = SCALE / args.wdl_scale  # network output unit -> logit

    def targets(score, result):
        return args.lam * result + (1 - args.lam) * torch.sigmoid(score / args.wdl_scale)

    def to_tensors(recs):
        us, them, score, result = decode_batch(recs)
        return (
            torch.from_numpy(us).to(device, non_blocking=True),
            torch.from_numpy(them).to(device, non_blocking=True),
            torch.from_numpy(score).to(device),
            torch.from_numpy(result).to(device),
        )

    def evaluate(idx) -> float:
        if len(idx) == 0:
            return 0.0
        model.eval()
        total, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(idx), args.batch):
                us, them, score, result = to_tensors(data[idx[i : i + args.batch]])
                p = torch.sigmoid(model(us, them) * k)
                total += float(((p - targets(score, result)) ** 2).sum())
                n += len(us)
        model.train()
        return total / n

    with np.errstate(over="ignore"):
        s = np.where(data["stm"][val_idx] == 0, data["score"][val_idx], -data["score"][val_idx]).astype(np.float64)
        r = data["result"][val_idx] / 2.0
        r = np.where(data["stm"][val_idx] == 0, r, 1 - r)
        t = args.lam * r + (1 - args.lam) / (1 + np.exp(-s / args.wdl_scale))
        baseline = float(np.mean((0.5 - t) ** 2)) if len(val_idx) else 0.0

    print(
        f"train start backend=torch device={dev_name} hidden={args.hidden} epochs={args.epochs} batch={args.batch} "
        f"lr={args.lr} lambda={args.lam} wdl_scale={args.wdl_scale:g} train_positions={len(train_idx)} val_positions={len(val_idx)} "
        f"baseline_val_loss={val_text(baseline)}",
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    best_val, best_epoch, last_val = float("inf"), 0, 0.0
    interrupted = False
    metrics = open(out / "metrics.jsonl", "a", encoding="utf-8")
    for epoch in range(start_epoch, args.epochs):
        perm = rng.permutation(train_idx)
        t0 = time.time()
        loss_sum, count = 0.0, 0
        for i in range(0, len(perm), args.batch):
            if _stop or (args.stopfile and os.path.exists(args.stopfile)):
                interrupted = True
                break
            us, them, score, result = to_tensors(data[np.sort(perm[i : i + args.batch])])
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            p = torch.sigmoid(model(us, them) * k)
            loss = ((p - targets(score, result)) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            model.clip()
            step += 1
            loss_sum += float(loss) * len(us)
            count += len(us)
        secs = max(1e-3, time.time() - t0)
        train_loss = loss_sum / max(1, count)
        val_loss = evaluate(val_idx)
        last_val = val_loss
        done = epoch if interrupted else epoch + 1
        if not interrupted:
            save_pfw(model, out / f"epoch_{epoch + 1}.pfw")
            old = out / f"epoch_{epoch + 1 - args.keep}.pfw"
            if epoch + 1 > args.keep and old.exists():
                old.unlink()
            judged = val_loss if len(val_idx) else train_loss
            if judged < best_val:
                best_val, best_epoch = judged, epoch + 1
                save_pfw(model, out / "best.pfw")
        tmp = ckpt_path.with_suffix(".pt.tmp")
        torch.save(
            {"model": model.state_dict(), "optimizer": opt.state_dict(), "epoch": done, "step": step, "hidden": args.hidden},
            tmp,
        )
        os.replace(tmp, ckpt_path)
        rec = {
            "epoch": epoch + 1,
            "complete": not interrupted,
            "train_loss": train_loss,
            "val_loss": val_loss if len(val_idx) else None,
            "baseline_val_loss": baseline if len(val_idx) else None,
            "positions": count,
            "seconds": secs,
            "positions_per_s": int(count / secs),
            "step": step,
            "device": dev_name,
        }
        metrics.write(json.dumps(rec) + "\n")
        metrics.flush()
        print(
            f"train epoch={epoch + 1}{' interrupted' if interrupted else ''} train_loss={train_loss:.6g} "
            f"val_loss={val_text(val_loss)} positions={count} seconds={secs:.3f} positions_per_s={int(count / secs)}",
            flush=True,
        )
        if interrupted:
            break
    metrics.close()
    if interrupted:
        print(f"train stopped: resumable checkpoint at {ckpt_path}", flush=True)
        return 3
    save_pfw(model, out / "final.pfw")
    print(
        f"train done final_val_loss={val_text(last_val)} best_val_loss={val_text(best_val)} best_epoch={best_epoch} "
        f"network={out / 'best.pfw'}",
        flush=True,
    )
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="phragmosis NNUE trainer (PyTorch)")
    ap.add_argument("--data", nargs="+", required=True, help="record files or directories")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--lr-final", dest="lr_final", type=float, default=0.02)
    ap.add_argument("--lambda", dest="lam", type=float, default=0.5)
    ap.add_argument("--wdl-scale", dest="wdl_scale", type=float, default=400.0,
                    help="centipawns per logit unit of win probability (the session fits it on the data)")
    ap.add_argument("--val", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = torch default)")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:1, mps")
    ap.add_argument("--maxpos", type=int, default=0)
    ap.add_argument("--maxmem", type=int, default=0, help="memory budget in MB for the dataset")
    ap.add_argument("--keep", type=int, default=3)
    ap.add_argument("--resume", default="")
    ap.add_argument("--init", default="", help="start from this float network (.pfw)")
    ap.add_argument("--stopfile", default="", help="stop gracefully when this file appears")
    args = ap.parse_args(argv)
    if args.hidden % 32 or not 32 <= args.hidden <= 1024:
        ap.error("--hidden must be a multiple of 32 between 32 and 1024")
    return train(args)


if __name__ == "__main__":
    sys.exit(main())
