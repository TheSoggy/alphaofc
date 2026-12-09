import struct
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NN_MAGIC = 0x43464F41  # "AOFC"
NN_VERSION = 1
NN_VALUE_SCALE = 20.0
FEATURE_DIM = 352
HIDDEN_DIM = 320
NUM_BLOCKS = 6


class ResBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.ln1 = nn.LayerNorm(dim, eps=1e-5)
        self.fc2 = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim, eps=1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.ln1(self.fc1(x)))
        h = F.relu(self.ln2(self.fc2(h)) + x)
        return h


class AlphaOFCNet(nn.Module):
    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        hidden_dim: int = HIDDEN_DIM,
        num_blocks: int = NUM_BLOCKS,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_blocks = num_blocks
        self.fc_in = nn.Linear(input_dim, hidden_dim)
        self.ln_in = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.blocks = nn.ModuleList([ResBlock(hidden_dim) for _ in range(num_blocks)])
        self.fc_head = nn.Linear(hidden_dim, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.ln_in(self.fc_in(x)))
        for blk in self.blocks:
            h = blk(h)
        return self.fc_head(h)


def _write_quantized_linear(buf: bytearray, layer: nn.Linear) -> None:
    w = layer.weight.detach().cpu().float().numpy()
    b = layer.bias.detach().cpu().float().numpy().astype(np.float32)
    max_abs = np.max(np.abs(w), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(w / scales[:, None]), -127, 127).astype(np.int8)
    buf.extend(q.tobytes())
    buf.extend(scales.tobytes())
    buf.extend(b.tobytes())


def _write_layernorm(buf: bytearray, ln: nn.LayerNorm) -> None:
    gamma = ln.weight.detach().cpu().float().numpy().astype(np.float32)
    beta = ln.bias.detach().cpu().float().numpy().astype(np.float32)
    buf.extend(gamma.tobytes())
    buf.extend(beta.tobytes())


def export_quantized_bin(model: AlphaOFCNet, out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray()
    buf.extend(
        struct.pack(
            "<5I",
            NN_MAGIC,
            NN_VERSION,
            model.input_dim,
            model.hidden_dim,
            model.num_blocks,
        )
    )
    _write_quantized_linear(buf, model.fc_in)
    _write_layernorm(buf, model.ln_in)
    for blk in model.blocks:
        _write_quantized_linear(buf, blk.fc1)
        _write_layernorm(buf, blk.ln1)
        _write_quantized_linear(buf, blk.fc2)
        _write_layernorm(buf, blk.ln2)
    _write_quantized_linear(buf, model.fc_head)
    out.write_bytes(bytes(buf))
    return out


def eval_quantized_bin_numpy(bin_path: str | Path, x: np.ndarray) -> dict[str, float]:
    """Reference quantized NumPy forward pass to verify exact cross-language parity."""
    data = Path(bin_path).read_bytes()
    off = 0
    magic, ver, in_dim, hid_dim, n_blk = struct.unpack_from("<5I", data, off)
    off += 20
    assert magic == NN_MAGIC and ver == NN_VERSION

    def read_lin(out_f: int, in_f: int):
        nonlocal off
        w = np.frombuffer(data, dtype=np.int8, count=out_f * in_f, offset=off).reshape(out_f, in_f)
        off += out_f * in_f
        s = np.frombuffer(data, dtype=np.float32, count=out_f, offset=off)
        off += out_f * 4
        b = np.frombuffer(data, dtype=np.float32, count=out_f, offset=off)
        off += out_f * 4
        return w, s, b

    def read_ln(dim: int):
        nonlocal off
        g = np.frombuffer(data, dtype=np.float32, count=dim, offset=off)
        off += dim * 4
        b = np.frombuffer(data, dtype=np.float32, count=dim, offset=off)
        off += dim * 4
        return g, b

    def apply_lin(vec: np.ndarray, lin) -> np.ndarray:
        w, s, b = lin
        return (w.astype(np.float32) @ vec.astype(np.float32)) * s + b

    def apply_ln_relu(vec: np.ndarray, ln, res: np.ndarray | None = None) -> np.ndarray:
        g, b = ln
        mean = float(np.mean(vec))
        var = float(np.mean((vec - mean) ** 2))
        norm = (vec - mean) / np.sqrt(var + 1e-5) * g + b
        if res is not None:
            norm = norm + res
        return np.maximum(0.0, norm)

    fc_in = read_lin(hid_dim, in_dim)
    ln_in = read_ln(hid_dim)
    h = apply_ln_relu(apply_lin(x, fc_in), ln_in)
    for _ in range(n_blk):
        fc1 = read_lin(hid_dim, hid_dim)
        ln1 = read_ln(hid_dim)
        fc2 = read_lin(hid_dim, hid_dim)
        ln2 = read_ln(hid_dim)
        t = apply_ln_relu(apply_lin(h, fc1), ln1)
        h = apply_ln_relu(apply_lin(t, fc2), ln2, h)
    fc_head = read_lin(4, hid_dim)
    head = apply_lin(h, fc_head)

    def sig(v: float) -> float:
        return float(1.0 / (1.0 + np.exp(-v)))

    return {
        "ev": float(head[0] * NN_VALUE_SCALE),
        "foul": sig(float(head[1])),
        "fl": sig(float(head[2])),
        "logit": float(head[3]),
    }
