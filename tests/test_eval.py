"""Unit tests for evaluation metrics (ECE, frequency deciles, bits per byte)."""
import math

import numpy as np
import torch

from tcelm.eval.run import ece, freq_deciles, loss_bpb


def test_ece_calibrated_and_overconfident():
    g = torch.Generator().manual_seed(0)
    conf = torch.rand(200_000, generator=g)
    correct = torch.rand(200_000, generator=g) < conf          # perfectly calibrated
    assert ece(conf, correct)["ece"] < 0.01
    over = ece(torch.full((1000,), 0.9), torch.zeros(1000, dtype=torch.bool))
    assert abs(over["ece"] - 0.9) < 1e-6 and over["accuracy"] == 0.0  # 0.9 is inexact in fp32


def test_freq_deciles_equal_mass_and_order():
    counts = np.arange(1, 1001, dtype=np.int64)                # token t has frequency t+1
    target = torch.randint(0, 1000, (50_000,), generator=torch.Generator().manual_seed(1))
    nll = 1.0 / counts[target.numpy()].astype(np.float64)      # rarer -> higher loss
    r = freq_deciles(torch.from_numpy(nll), target, counts)["buckets"]
    assert len(r) == 10 and all(abs(b["n"] - 5000) <= 1 for b in r)
    assert all(r[i]["freq_max"] <= r[i + 1]["freq_min"] for i in range(9))
    assert all(r[i]["loss"] > r[i + 1]["loss"] for i in range(9))


class _VS:
    def __init__(self, n_tokens, nbytes):
        self.n_tokens = n_tokens
        self.doc_nbytes = np.array([nbytes])


def test_loss_bpb():
    nll = torch.full((999,), 2.0)
    r = loss_bpb(nll, _VS(1000, 4000))
    assert abs(r["loss"] - 2.0) < 1e-12
    assert abs(r["bpb"] - 999 * 2.0 / math.log(2) / 4000) < 1e-9
