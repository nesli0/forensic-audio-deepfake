"""Train stronger Model B candidates and select on development audio only.

Rule, fixed before training: lowest mean EER over the six development cells used for XLS-R
(ASVspoof, In-the-Wild, MLAAD; each clean and through the simulated telephone line).
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, os.getcwd())
sys.path.insert(1, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from torch import nn

from src.models import ForensicAudioCNN
from src.robust_cnn import FilterbankFrontend, RobustCNN
from xlsr_heads import DEV_PARTS, eer

SR, N = 16000, 64000


class SmallCNN(nn.Module):
    """The original Model B network behind the new front end."""

    def __init__(self):
        super().__init__()
        self.frontend, self.net = FilterbankFrontend(), ForensicAudioCNN()

    def classify(self, x):
        return self.net(x)

    def forward(self, wave):
        return self.classify(self.frontend(wave))


def build(name):
    return SmallCNN() if name == "small" else RobustCNN()


def u(n, low, high):
    return torch.rand(n, 1, device="cuda") * (high - low) + low


def noise(shape):
    """Noise whose spectrum falls by 0 to 6 dB per octave."""
    spec = torch.fft.rfft(torch.randn(shape, device="cuda"))
    f = torch.arange(1, spec.shape[1] + 1, device="cuda")[None]
    x = torch.fft.irfft(spec * f ** (-u(shape[0], 0, 1)), n=shape[1])
    return x / x.std(1, keepdim=True)


def add_noise(x, low, high):
    return x + noise(x.shape) * x.std(1, keepdim=True) * 10 ** (-u(len(x), low, high) / 20)


def telephone(x):
    """Random narrowband line: varied band edges, 8 kHz sampling, mu-law, optional noise."""
    n = len(x)
    spec = torch.fft.rfft(x)[:, : N // 4 + 1]
    f = torch.arange(spec.shape[1], device="cuda")[None] * SR / N
    low, high, order = u(n, 150, 400), u(n, 2800, 3800), torch.randint(2, 9, (n, 1), device="cuda")
    gain = 1 / torch.sqrt(1 + (low / f.clamp_min(1)) ** (2 * order)) / torch.sqrt(1 + (f / high) ** (2 * order))
    y = torch.fft.irfft(spec * gain, n=N // 2)
    y = y / y.abs().amax(1, keepdim=True).clamp_min(1e-5) * u(n, 0.1, 1.0)
    code = torch.sign(y) * torch.log1p(255 * y.abs()) / math.log(256)
    code = torch.round((code + 1) * 127.5) / 127.5 - 1
    coded = torch.sign(code) * (torch.exp(code.abs() * math.log(256)) - 1) / 255
    y = torch.where(u(n, 0, 1) < 0.8, coded, y)
    y = torch.where(u(n, 0, 1) < 0.75, add_noise(y, 5, 30), y)
    out = torch.zeros(n, N // 2 + 1, dtype=torch.complex64, device="cuda")
    out[:, : N // 4 + 1] = torch.fft.rfft(y)
    return torch.fft.irfft(out, n=N)


def reverb(x):
    t = torch.arange(SR // 2, device="cuda")[None] / SR
    h = torch.randn(len(x), SR // 2, device="cuda") * torch.exp(-6.9 * t / u(len(x), 0.1, 0.6)) * u(len(x), 0.01, 0.1)
    h[:, 0] = 1
    size = N + SR // 2
    return torch.fft.irfft(torch.fft.rfft(x, size) * torch.fft.rfft(h, size), n=size)[:, :N]


def lowpass(x):
    f = torch.arange(N // 2 + 1, device="cuda")[None] * SR / N
    return torch.fft.irfft(torch.fft.rfft(x) / torch.sqrt(1 + (f / u(len(x), 3000, 7500)) ** 16), n=N)


def augment(x):
    """40% telephone; otherwise independent noise, reverb, and bandwidth changes; about one clip in five stays clean."""
    n = len(x)
    pick = lambda p: torch.rand(n, 1, device="cuda") < p
    x = torch.where(pick(0.2), reverb(x), x)
    wide = torch.where(pick(0.25), lowpass(x), x)
    wide = torch.where(pick(0.35), add_noise(wide, 3, 30), wide)
    return torch.where(pick(0.4), telephone(x), wide)


def mask(features):
    """Hide one random frequency band and one time span in some clips."""
    n, _, bands, frames = features.shape
    for size, limit, dim, p in ((bands, 24, 2, 0.6), (frames, 60, 3, 0.3)):
        width = torch.rand(n, device="cuda") * limit * (torch.rand(n, device="cuda") < p)
        start = torch.rand(n, device="cuda") * (size - width)
        i = torch.arange(size, device="cuda")[None]
        hide = (i >= start[:, None]) & (i < (start + width)[:, None])
        features = features.masked_fill(hide[:, None, :, None] if dim == 2 else hide[:, None, None, :], 0)
    return features


class Train:
    def __init__(self, cache, feats):
        lengths = np.load(cache / "train_lengths.npy")
        self.start, self.length = np.r_[0, np.cumsum(lengths)[:-1]], lengths
        self.data = np.memmap(cache / "train.i16", dtype=np.int16, mode="r")
        cell, y = [], []
        for k, name in enumerate(("asv_train", "itw_train", "mlaad_train")):
            with np.load(feats / f"{name}.npz") as d:
                y.append(d["y"]); cell.append(k * 2 + d["y"])
        self.y, cell = np.concatenate(y).astype(np.float32), np.concatenate(cell)
        assert len(self.y) == len(lengths)
        self.p = 1 / np.bincount(cell)[cell]
        self.p /= self.p.sum()

    def batch(self, idx, rng):
        """Random 4 s crop, or a repeated (sometimes shortened) clip, as in evaluation padding."""
        out = np.empty((len(idx), N), np.float32)
        for row, i in enumerate(idx):
            size = int(self.length[i])
            keep = min(size, N)
            if rng.random() < 0.25:
                keep = min(keep, int(rng.integers(SR, N)))
            at = int(self.start[i] + rng.integers(0, size - keep + 1))
            clip = np.asarray(self.data[at:at + keep], np.float32) / 32768
            level = np.sqrt(np.mean(clip**2)) * 10 ** (-45 / 20)
            out[row] = np.resize(clip + rng.standard_normal(keep, np.float32) * level, N)
        return torch.from_numpy(out).pin_memory().cuda(non_blocking=True)


def scores(model, waves, batch=128):
    model.eval()
    with torch.inference_mode(), torch.autocast("cuda", torch.float16):
        return np.concatenate([model(torch.from_numpy(np.array(waves[i:i + batch])).cuda()).float().cpu().numpy()
                               for i in range(0, len(waves), batch)]).astype(np.float64)


def dev_eval(model, cache, feats):
    with np.load(feats / "dev.npz") as d:
        y, split = d["y"], d["split"]
    cells, raw = {}, {}
    for cond, name in (("clean", "dev_clean"), ("tel", "dev_full_telephony")):
        raw[cond] = scores(model, np.load(cache / f"{name}.npy", mmap_mode="r"))
        for part in DEV_PARTS:
            cells[f"{part}:{cond}"] = eer(y[split == part], raw[cond][split == part])
    return float(np.mean(list(cells.values()))), cells, raw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=("small", "robust", "robust_kd", "robust_clean"))
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--out", type=Path, default=Path("checkpoints/bplus"))
    a = p.parse_args()
    cache, feats = Path("data/bplus"), Path("data/xlsr_feats")
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(2026)
    torch.backends.cudnn.benchmark = True
    rng, data = np.random.default_rng(2026), Train(cache, feats)
    teacher = np.load(cache / "teacher.npy") if a.name == "robust_kd" else None
    model = build(a.name).cuda()
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.998))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.02)
    total = a.epochs * a.steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=total, pct_start=0.1)
    loader = ThreadPoolExecutor(1)  # prepares the next batch while the GPU works
    scaler, best, history = torch.amp.GradScaler("cuda"), 1e9, []
    for epoch in range(1, a.epochs + 1):
        start, running = time.time(), 0.0
        model.train()
        order = rng.choice(len(data.y), (a.steps, 64), p=data.p)
        pending = loader.submit(data.batch, order[0], rng)
        for step, idx in enumerate(order):
            wave = pending.result()
            if step + 1 < a.steps:
                pending = loader.submit(data.batch, order[step + 1], rng)
            y = torch.from_numpy(data.y[idx]).cuda()
            with torch.no_grad():
                x = wave
                if a.name != "robust_clean":  # Model A counterpart: identical except for channel degradation
                    x = augment(x)
                x = mask(model.frontend(x))
            with torch.autocast("cuda", torch.float16):
                logit = model.classify(x)
            loss = nn.functional.binary_cross_entropy_with_logits(logit.float(), y)
            if teacher is not None:
                soft = torch.from_numpy(teacher[idx]).cuda().sigmoid()
                loss = 0.5 * loss + 0.5 * nn.functional.binary_cross_entropy_with_logits(logit.float(), soft)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update_parameters(model)
            running += loss.detach()
        for source, target in zip(model.buffers(), ema.module.buffers()):
            target.copy_(source)
        line = f"{a.name} epoch {epoch} loss {running.item() / a.steps:.3f}"
        if epoch % 2 == 0 or epoch == a.epochs:
            m, cells, _ = dev_eval(ema.module, cache, feats)
            history.append({"epoch": epoch, "mean_dev_eer": m, "cells": cells})
            line += f" dev {m:.2f} " + str({k: round(v, 1) for k, v in cells.items()})
            if m < best:
                best = m
                torch.save({"name": a.name, "epoch": epoch, "dev": cells, "mean_dev_eer": m, "state": ema.module.state_dict()}, a.out / f"{a.name}.pt")
            json.dump(history, open(a.out / f"{a.name}.json", "w"), indent=1)
        print(line, f"{time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
