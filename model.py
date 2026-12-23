"""Inference for five spatial folds, using only non-pickled numerical parameters."""

import hashlib
import os
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

DEFAULT_WEIGHTS = Path(__file__).with_name("model.npz")
MODEL_SHA256 = "d8016601af80d46f08c94273ae3ac3987921c8511c678d684c3cd4d04dd08f03"


def _load_trees(data, label, names):
    values, codes, medians, base = (
        np.ascontiguousarray(data[f"{label}_{name}"])
        for name in ("values", "nodes", "medians", "base")
    )
    for arr, shape, dtype in (
        (values, (5, 205, 32), np.float64),
        (codes, (5, 205, 32), np.int32),
        (medians, (5, 54), np.float64),
        (base, (5,), np.float64),
    ):
        if arr.shape != shape or arr.dtype != dtype or not np.isfinite(arr).all():
            raise ValueError(f"Invalid {label} tree parameters")
    # Check all offsets before passing data to the optional native kernel.
    inner = codes >= 0
    features = codes[inner] & 255
    parent = np.nonzero(inner)[2]
    if (features >= len(names)).any() or np.isin(
        features, [names.index(n) for n in ("lat", "lon1", "lon2")]
    ).any():
        raise ValueError("Feature indices do not match the NoXY model")
    for children in ((codes[inner] >> 8) & 255, codes[inner] >> 16):
        if ((children <= parent) | (children >= 32)).any():
            raise ValueError("Invalid or cyclic tree")
    return values, codes, medians, base


def _cpu_trees(features, arrays):
    """Traverse the same 205 trees as the CUDA kernel, with bounded scratch space."""
    values, codes, medians, base = arrays
    count = values.shape[1]
    out = np.empty((5, features.shape[1]), dtype=np.float64)
    rows = np.arange(count)[:, None]
    for fold in range(5):
        x = np.where(np.isnan(features), medians[fold, :, None], features)
        for start in range(0, x.shape[1], 512):
            sl = slice(start, start + 512)
            part = x[:, sl]
            col = np.arange(part.shape[1])[None, :]
            node = np.zeros((count, part.shape[1]), dtype=np.int32)
            # Each internal node packs feature, left and right into three bytes.
            while True:
                code = codes[fold, rows, node]
                leaf = code < 0
                if leaf.all():
                    break
                key = np.where(leaf, 0, code & 255)
                left = part[key, col] <= values[fold, rows, node]
                child = np.where(left, (code >> 8) & 255, code >> 16)
                node = np.where(leaf, node, child)
            # Sequential accumulation reproduces the fitting library's order.
            scores = values[fold, rows, node]
            scores[0] += base[fold]
            out[fold, sl] = np.exp(np.cumsum(scores, axis=0)[-1]) / 20.0
    return out


def _network(data, stage, fold, device):
    width = 58 if stage == "env" else 65

    def tensor(key, shape, dtype):
        array = data[f"{stage}_{fold}_{key}"]
        if array.dtype != dtype or array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"Invalid {stage} network, fold {fold}, parameter {key}")
        return torch.as_tensor(array, device=device)

    mu = tensor("mu", (width,), np.float64)
    sd = tensor("sd", (width,), np.float64)
    if not torch.all(sd > 0):
        raise ValueError("Standard deviations must be positive")
    blocks = []
    for j in range(6):
        a, b = (width if j == 0 else 64), (3 if j == 5 else 64)
        blocks.append(
            (tensor(f"{j}_w", (6, a, b), np.float32), tensor(f"{j}_b", (6, 1, b), np.float32))
        )
    return mu, sd, blocks


def _forward(x, parameters):
    """Six networks per predictor set, two residual blocks, log output only."""
    mu, sd, blocks = parameters
    z = ((x[:, : mu.numel()] - mu) / sd).clamp_(-5, 5).nan_to_num_(nan=0.0).float()

    def dense(q, j):
        weight, bias = blocks[j]
        return torch.baddbmm(bias, q, weight)

    h = F.silu(dense(z.unsqueeze(0).expand(6, -1, -1), 0), inplace=True)
    for j in (1, 3):
        v = F.silu(dense(h, j), inplace=True)
        h.add_(dense(v, j + 1))
    val = dense(h, 5)[:, :, 1] - 1.65
    return val.mean(dim=0, dtype=torch.float64)


def _columns(features, names):
    cols = [np.asarray(features[key], dtype=np.float64) for key in names]
    if cols[0].ndim != 1 or any(col.shape != cols[0].shape for col in cols):
        raise ValueError("Expected one-dimensional features of equal length")
    x = np.stack(cols)
    if np.isinf(x).any():
        raise ValueError("Represent missing inputs by NaN")
    return x


class Engine:
    """Concentrations and log outputs, both shaped (5, n) in spatial-fold order."""

    def __init__(self, device="auto", weights=None, gpu_tree=True):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA unavailable. Use --device cpu or install a compatible PyTorch build."
                )
            torch.backends.cuda.matmul.allow_tf32 = False
        path = Path(weights) if weights is not None else DEFAULT_WEIGHTS
        if weights is None and hashlib.sha256(path.read_bytes()).hexdigest() != MODEL_SHA256:
            raise ValueError("Bundled parameters do not match the release checksum")
        with np.load(path, allow_pickle=False) as data:
            if data["schema"].item() != "gdpp_cyrano_v1":
                raise ValueError("Unrecognized parameter schema")
            self.tree_names = tuple(data["tree_names"].tolist())
            self.log_names = tuple(data["phys_names"].tolist())
            if (
                len(self.tree_names) != 54
                or len(self.log_names) != 65
                or tuple(data["env_names"]) != self.log_names[:58]
            ):
                raise ValueError("Inconsistent feature schema")
            self.trees = {
                shallow: _load_trees(data, label, self.tree_names)
                for shallow, label in ((True, "surface"), (False, "deep"))
            }
            self.nets = [
                tuple(_network(data, stage, f, self.device) for stage in ("env", "phys"))
                for f in range(5)
            ]
        self.accelerator = None
        if gpu_tree and self.device.type == "cuda" and os.name == "nt":
            from ._cuda import CudaTrees

            try:
                self.accelerator = CudaTrees(self.device, self.trees)
            except (RuntimeError, OSError, StopIteration, AttributeError) as exc:
                warnings.warn(f"NVRTC unavailable, using CPU trees: {exc}")

    @property
    def tree_backend(self):
        return "cuda" if self.accelerator else "cpu"

    @torch.inference_mode()
    def tree(self, features, shallow):
        x = _columns(features, self.tree_names)
        if self.accelerator and x.shape[1]:
            return self.accelerator.predict(x, shallow)
        return _cpu_trees(x, self.trees[shallow])

    @torch.inference_mode()
    def log(self, features):
        x = torch.as_tensor(_columns(features, self.log_names), device=self.device).T.contiguous()
        return (
            torch.stack([(_forward(x, env) + _forward(x, phys)) * 0.5 for env, phys in self.nets])
            .cpu()
            .numpy()
        )

    def close(self):
        if self.accelerator:
            self.accelerator.close()
            self.accelerator = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
