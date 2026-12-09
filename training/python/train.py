import argparse
import copy
import itertools
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model import AlphaOFCNet, FEATURE_DIM, NN_VALUE_SCALE, export_quantized_bin

SHARD_MAGIC = 0x33464F41  # "AOF3"
MAX_CANDS = 32

ROOT_DIR = Path(__file__).resolve().parents[2]
CPP_BIN = ROOT_DIR / "training" / "bin" / "ofc_selfplay"
SHARDS_DIR = ROOT_DIR / "training" / "shards"
CKPT_DIR = ROOT_DIR / "training" / "checkpoints"
MODELS_DIR = ROOT_DIR / "public" / "models"

ALL_SUIT_PERMS = list(itertools.permutations(range(4)))  # 24 exact permutations


def read_shard_header(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        header = np.frombuffer(f.read(12), dtype=np.uint32)
    assert (
        len(header) == 3 and int(header[0]) == SHARD_MAGIC
    ), f"Bad shard magic in {path}"
    return int(header[1]), int(header[2])


def read_shard_count(path: Path) -> int:
    return read_shard_header(path)[0]


def load_shard_subset(path: Path, keep_indices: np.ndarray | None = None):
    raw = path.read_bytes()
    mv = memoryview(raw)
    magic, n_rec, feat_dim = np.frombuffer(mv[:12], dtype=np.uint32)
    assert int(magic) == SHARD_MAGIC, f"Bad shard magic in {path}"
    n_total = int(n_rec)
    dense_dim = int(feat_dim) - 208
    off = 12

    if keep_indices is None:
        keep_mask = None
        n_out = n_total
    else:
        keep_sorted = np.sort(np.asarray(keep_indices, dtype=np.int64))
        keep_mask = np.zeros(n_total, dtype=bool)
        keep_mask[keep_sorted] = True
        n_out = int(keep_mask.sum())

    masks = np.zeros((n_out, MAX_CANDS, 4), dtype=np.uint64)
    dense = np.zeros((n_out, MAX_CANDS, dense_dim), dtype=np.float32)
    pi = np.zeros((n_out, MAX_CANDS), dtype=np.float32)
    cand_q = np.zeros((n_out, MAX_CANDS), dtype=np.float32)
    cand_visits = np.zeros((n_out, MAX_CANDS), dtype=np.float32)
    cand_foul = np.zeros((n_out, MAX_CANDS), dtype=np.float32)
    cand_fl = np.zeros((n_out, MAX_CANDS), dtype=np.float32)
    valid = np.zeros((n_out, MAX_CANDS), dtype=bool)
    played_idx = np.zeros(n_out, dtype=np.int64)
    z_ev = np.zeros(n_out, dtype=np.float32)
    y_foul = np.zeros(n_out, dtype=np.float32)
    y_fl = np.zeros(n_out, dtype=np.float32)

    out_i = 0
    for i in range(n_total):
        k, p_idx = np.frombuffer(mv[off : off + 4], dtype=np.uint16)
        k_i = int(k)
        rec_bytes = 16 + k_i * (20 + 32 + dense_dim * 4)
        if keep_mask is not None and not keep_mask[i]:
            off += rec_bytes
            continue

        off += 4
        zev, yf, yfl = np.frombuffer(mv[off : off + 12], dtype=np.float32)
        off += 12
        k_use = min(k_i, MAX_CANDS)
        pi_arr = np.frombuffer(mv[off : off + k_i * 4], dtype=np.float32)
        off += k_i * 4
        q_arr = np.frombuffer(mv[off : off + k_i * 4], dtype=np.float32)
        off += k_i * 4
        v_arr = np.frombuffer(mv[off : off + k_i * 4], dtype=np.float32)
        off += k_i * 4
        cfoul_arr = np.frombuffer(mv[off : off + k_i * 4], dtype=np.float32)
        off += k_i * 4
        cfl_arr = np.frombuffer(mv[off : off + k_i * 4], dtype=np.float32)
        off += k_i * 4
        m_arr = np.frombuffer(mv[off : off + k_i * 32], dtype=np.uint64).reshape(k_i, 4)
        off += k_i * 32
        d_arr = np.frombuffer(
            mv[off : off + k_i * dense_dim * 4], dtype=np.float32
        ).reshape(k_i, dense_dim)
        off += k_i * dense_dim * 4

        pi[out_i, :k_use] = pi_arr[:k_use]
        cand_q[out_i, :k_use] = q_arr[:k_use]
        cand_visits[out_i, :k_use] = v_arr[:k_use]
        cand_foul[out_i, :k_use] = cfoul_arr[:k_use]
        cand_fl[out_i, :k_use] = cfl_arr[:k_use]
        masks[out_i, :k_use] = m_arr[:k_use]
        dense[out_i, :k_use] = d_arr[:k_use]
        valid[out_i, :k_use] = True
        played_idx[out_i] = min(int(p_idx), k_use - 1)
        z_ev[out_i] = zev
        y_foul[out_i] = yf
        y_fl[out_i] = yfl
        out_i += 1

    return (
        masks,
        dense,
        pi,
        cand_q,
        cand_visits,
        cand_foul,
        cand_fl,
        valid,
        played_idx,
        z_ev,
        y_foul,
        y_fl,
    )


def sample_window_dataset(shard_paths: list[Path], samples_per_iter: int, rng: np.random.Generator):
    counts = [read_shard_count(p) for p in shard_paths]
    total_decisions = sum(counts)
    newest_cnt = counts[-1]
    n_train = min(total_decisions, max(2 * newest_cnt, samples_per_iter))

    if n_train >= total_decisions:
        loaded = [load_shard_subset(p) for p in shard_paths]
        return tuple(np.concatenate([x[col] for x in loaded], axis=0) for col in range(12)), counts

    # Weight newest 3 shards 1.5x relative to older shards in the sliding replay window
    n_shards = len(shard_paths)
    per_record_weights = np.concatenate(
        [
            np.full(cnt, 1.5 if idx >= n_shards - 3 else 1.0, dtype=np.float64)
            for idx, cnt in enumerate(counts)
        ]
    )
    probs = per_record_weights / per_record_weights.sum()
    chosen_global = rng.choice(total_decisions, size=n_train, replace=False, p=probs)

    offsets = np.cumsum([0] + counts)
    loaded = []
    for idx, p in enumerate(shard_paths):
        lo, hi = int(offsets[idx]), int(offsets[idx + 1])
        local_idx = chosen_global[(chosen_global >= lo) & (chosen_global < hi)] - lo
        if len(local_idx) > 0:
            loaded.append(load_shard_subset(p, keep_indices=local_idx))

    merged = tuple(np.concatenate([x[col] for x in loaded], axis=0) for col in range(12))
    return merged, counts


def unpack_features_batch(masks_b: np.ndarray, dense_b: np.ndarray) -> np.ndarray:
    """Vectorized lossless unpack of [B, K, 4] uint64 + [B, K, 144] float32 -> [B, K, 352] float32."""
    bits = np.arange(52, dtype=np.uint64)[None, None, :]
    top = ((masks_b[:, :, 0:1] >> bits) & np.uint64(1)).astype(np.float32)
    mid = ((masks_b[:, :, 1:2] >> bits) & np.uint64(1)).astype(np.float32)
    bot = ((masks_b[:, :, 2:3] >> bits) & np.uint64(1)).astype(np.float32)
    dead = ((masks_b[:, :, 3:4] >> bits) & np.uint64(1)).astype(np.float32)
    return np.concatenate([top, mid, bot, dead, dense_b], axis=2)


def apply_suit_permutation_batch(
    x_t: torch.Tensor, suit_perms_t: torch.Tensor
) -> torch.Tensor:
    """Apply exact random S4 suit permutation per decision identically across all K candidates."""
    b_sz, k_sz, _ = x_t.shape
    perm_ids = torch.randint(0, 24, (b_sz,), device=x_t.device)
    perms = suit_perms_t[perm_ids]  # [B, 4]

    x_out = x_t.clone()
    card_idx = perms.view(b_sz, 1, 1, 1, 4).expand(b_sz, k_sz, 4, 13, 4)
    planes = x_out[:, :, :208].view(b_sz, k_sz, 4, 13, 4)
    x_out[:, :, :208] = torch.gather(planes, dim=4, index=card_idx).reshape(b_sz, k_sz, 208)

    live_idx = perms.view(b_sz, 1, 4).expand(b_sz, k_sz, 4)
    x_out[:, :, 221:225] = torch.gather(x_out[:, :, 221:225], dim=2, index=live_idx)
    return x_out


def verify_suit_permutation_invariants(device: torch.device) -> None:
    suit_perms_t = torch.tensor(ALL_SUIT_PERMS, dtype=torch.long, device=device)
    x = torch.zeros((4, 32, FEATURE_DIM), dtype=torch.float32, device=device)
    for b in range(4):
        for k in range(8):
            for c in (0, 1, 5, 19, 33, 51):
                x[b, k, c] = 1.0
                x[b, k, 156 + c] = 1.0
            for s in range(4):
                x[b, k, 221 + s] = (10 - s) / 13.0
    x[:, :, 288:FEATURE_DIM] = torch.linspace(
        0.05, 0.95, FEATURE_DIM - 288, device=device
    ).view(1, 1, -1)
    xp = apply_suit_permutation_batch(x, suit_perms_t)
    assert torch.allclose(x[:, :, :208].sum(dim=2), xp[:, :, :208].sum(dim=2))
    assert torch.allclose(x[:, :, 221:225].sum(dim=2), xp[:, :, 221:225].sum(dim=2))
    # Ensure individual plane card sums are exact per (b, k, plane) and 288..351 invariants hold
    assert torch.equal(
        x[:, :, :208].view(4, 32, 4, 52).sum(dim=3),
        xp[:, :, :208].view(4, 32, 4, 52).sum(dim=3),
    )
    assert torch.equal(x[:, :, 288:], xp[:, :, 288:])


def parse_arena_line(line: str) -> dict[str, float]:
    out: dict[str, float] = {}
    m_ev = re.search(r"matchEV=([+-]?\d+\.\d+)\s*\+/-\s*(\d+\.\d+)", line)
    if m_ev:
        out["match_ev"] = float(m_ev.group(1))
        out["se"] = float(m_ev.group(2))
    m_foul = re.search(r"A_foul=(\d+\.\d+)%", line)
    if m_foul:
        out["a_foul"] = float(m_foul.group(1))
    m_fl = re.search(r"A_FL=(\d+\.\d+)%", line)
    if m_fl:
        out["a_fl"] = float(m_fl.group(1))
    m_roy = re.search(r"A_roy=(\d+\.\d+)", line)
    if m_roy:
        out["a_roy"] = float(m_roy.group(1))
    m_ms = re.search(r"A_ms=(\d+\.\d+)", line)
    if m_ms:
        out["a_ms"] = float(m_ms.group(1))
    return out


def run_arena(
    players: int,
    pairs: int,
    sims_a: int,
    sims_b: int,
    weights_a: str,
    weights_b: str,
    search_a: str = "rollout",
    search_b: str = "rollout",
    threads: int = 12,
    seed: int = 7777,
    opp_nn_a: int = 0,
    opp_nn_b: int = 0,
) -> tuple[dict[str, float], str]:
    cmd = [
        str(CPP_BIN),
        "--mode",
        "arena",
        "--players",
        str(players),
        "--pairs",
        str(pairs),
        "--simsA",
        str(sims_a),
        "--simsB",
        str(sims_b),
        "--weightsA",
        weights_a,
        "--weightsB",
        weights_b,
        "--searchA",
        search_a,
        "--searchB",
        search_b,
        "--opp-nnA",
        str(opp_nn_a),
        "--opp-nnB",
        str(opp_nn_b),
        "--threads",
        str(threads),
        "--seed",
        str(seed),
    ]
    proc = subprocess.run(cmd, check=True, text=True, capture_output=True)
    line = proc.stdout.strip().splitlines()[-1]
    return parse_arena_line(line), line


def compute_losses(out: torch.Tensor, batch_tensors: tuple[torch.Tensor, ...]):
    pi_t, q_t, vis_t, cfoul_t, cfl_t, valid_t, p_idx_t, z_t, foul_t, fl_t = batch_tensors
    b_sz = out.shape[0]
    device = out.device

    logits = out[:, :, 3].masked_fill(~valid_t, -1e9)
    log_probs = F.log_softmax(logits, dim=-1)
    policy_loss = -(pi_t * log_probs).sum(dim=-1).mean()

    chosen_out = out[torch.arange(b_sz, device=device), p_idx_t]
    played_v_loss = F.smooth_l1_loss(chosen_out[:, 0], z_t, beta=0.75)

    cand_w = torch.sqrt(vis_t.clamp_min(0.0)) * valid_t.float()
    cand_v_elem = F.smooth_l1_loss(out[:, :, 0], q_t, beta=0.50, reduction="none")
    cand_v_loss = (cand_v_elem * cand_w).sum() / cand_w.sum().clamp_min(1.0)

    # CRN pairwise advantage loss to sharpen relative move ranking across siblings
    adv_mask = (vis_t >= 2.0) & valid_t
    adv_w = torch.sqrt(vis_t.clamp_min(0.0)) * adv_mask.float()
    has_pair = (adv_mask.sum(dim=-1, keepdim=True) >= 2).float()
    safe_w_sum = adv_w.sum(dim=-1, keepdim=True).clamp_min(1.0)
    pred_mean = (out[:, :, 0] * adv_w).sum(dim=-1, keepdim=True) / safe_w_sum
    q_mean = (q_t * adv_w).sum(dim=-1, keepdim=True) / safe_w_sum
    adv_elem = F.smooth_l1_loss(
        out[:, :, 0] - pred_mean, q_t - q_mean, beta=0.25, reduction="none"
    )
    eff_adv_w = adv_w * has_pair
    adv_v_loss = (adv_elem * eff_adv_w).sum() / eff_adv_w.sum().clamp_min(1.0)

    foul_loss = F.binary_cross_entropy_with_logits(chosen_out[:, 1], foul_t)
    fl_loss = F.binary_cross_entropy_with_logits(chosen_out[:, 2], fl_t)
    soft_foul_loss = (
        F.binary_cross_entropy_with_logits(
            out[:, :, 1], cfoul_t.clamp(0.0, 1.0), reduction="none"
        )
        * cand_w
    ).sum() / cand_w.sum().clamp_min(1.0)
    soft_fl_loss = (
        F.binary_cross_entropy_with_logits(
            out[:, :, 2], cfl_t.clamp(0.0, 1.0), reduction="none"
        )
        * cand_w
    ).sum() / cand_w.sum().clamp_min(1.0)

    valid_logits = torch.where(valid_t, out[:, :, 3], torch.zeros_like(out[:, :, 3]))
    logit_l2 = (valid_logits.pow(2) * valid_t.float()).sum() / valid_t.float().sum().clamp_min(1.0)

    loss = (
        1.8 * played_v_loss
        + 1.2 * cand_v_loss
        + 2.0 * adv_v_loss
        + 1.0 * policy_loss
        + 0.30 * foul_loss
        + 0.40 * soft_foul_loss
        + 0.30 * fl_loss
        + 0.40 * soft_fl_loss
        + 5e-4 * logit_l2
    )
    return loss, played_v_loss, cand_v_loss, policy_loss, adv_v_loss


@torch.no_grad()
def evaluate_holdout_shard(
    eval_model: AlphaOFCNet,
    shard_path: Path,
    device: torch.device,
    max_samples: int = 8192,
    batch_size: int = 256,
) -> tuple[float, float, float, float, float]:
    n_rec = read_shard_count(shard_path)
    if n_rec <= max_samples:
        ds = load_shard_subset(shard_path)
    else:
        idx = np.linspace(0, n_rec - 1, num=max_samples, dtype=np.int64)
        ds = load_shard_subset(shard_path, keep_indices=idx)

    (
        masks,
        dense,
        pi,
        cand_q,
        cand_visits,
        cand_foul,
        cand_fl,
        valid,
        played_idx,
        z_ev,
        y_foul,
        y_fl,
    ) = ds
    n = len(z_ev)
    eval_model.eval()
    tot_loss = tot_z = tot_q = tot_p = tot_adv = 0.0
    steps = 0

    for start in range(0, n, batch_size):
        sl = slice(start, start + batch_size)
        x_np = unpack_features_batch(masks[sl], dense[sl])
        b_sz = x_np.shape[0]
        x_t = torch.from_numpy(x_np).to(device)
        batch_t = (
            torch.from_numpy(pi[sl]).to(device),
            torch.from_numpy(cand_q[sl] / NN_VALUE_SCALE).to(device),
            torch.from_numpy(cand_visits[sl]).to(device),
            torch.from_numpy(cand_foul[sl]).to(device),
            torch.from_numpy(cand_fl[sl]).to(device),
            torch.from_numpy(valid[sl]).to(device),
            torch.from_numpy(played_idx[sl]).to(device),
            torch.from_numpy(z_ev[sl] / NN_VALUE_SCALE).to(device),
            torch.from_numpy(y_foul[sl]).to(device),
            torch.from_numpy(y_fl[sl]).to(device),
        )
        out = eval_model(x_t.view(b_sz * MAX_CANDS, -1)).view(b_sz, MAX_CANDS, 4)
        loss, pz, pq, pp, padv = compute_losses(out, batch_t)
        tot_loss += float(loss.item())
        tot_z += float(pz.item())
        tot_q += float(pq.item())
        tot_p += float(pp.item())
        tot_adv += float(padv.item())
        steps += 1

    return (
        tot_loss / max(1, steps),
        tot_z / max(1, steps),
        tot_q / max(1, steps),
        tot_p / max(1, steps),
        tot_adv / max(1, steps),
    )


def train_pass_mps(
    model: AlphaOFCNet,
    ema_model: AlphaOFCNet,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    dataset: tuple[np.ndarray, ...],
    suit_perms_t: torch.Tensor,
    global_step: int,
    ema_decay: float,
    batch_size: int = 256,
) -> tuple[float, float, float, float, float, int]:
    (
        masks,
        dense,
        pi,
        cand_q,
        cand_visits,
        cand_foul,
        cand_fl,
        valid,
        played_idx,
        z_ev,
        y_foul,
        y_fl,
    ) = dataset
    n = len(z_ev)
    perm = np.random.permutation(n)
    model.train()
    ema_model.eval()

    tot_loss = tot_z = tot_q = tot_p = tot_adv = 0.0
    steps = 0

    for start in range(0, n, batch_size):
        idx = perm[start : start + batch_size]
        x_np = unpack_features_batch(masks[idx], dense[idx])
        b_sz = x_np.shape[0]

        x_t = torch.from_numpy(x_np).to(device)
        x_t = apply_suit_permutation_batch(x_t, suit_perms_t)

        batch_t = (
            torch.from_numpy(pi[idx]).to(device),
            torch.from_numpy(cand_q[idx] / NN_VALUE_SCALE).to(device),
            torch.from_numpy(cand_visits[idx]).to(device),
            torch.from_numpy(cand_foul[idx]).to(device),
            torch.from_numpy(cand_fl[idx]).to(device),
            torch.from_numpy(valid[idx]).to(device),
            torch.from_numpy(played_idx[idx]).to(device),
            torch.from_numpy(z_ev[idx] / NN_VALUE_SCALE).to(device),
            torch.from_numpy(y_foul[idx]).to(device),
            torch.from_numpy(y_fl[idx]).to(device),
        )

        out = model(x_t.view(b_sz * MAX_CANDS, -1)).view(b_sz, MAX_CANDS, 4)
        loss, pz, pq, pp, padv = compute_losses(out, batch_t)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()

        global_step += 1
        d = min(ema_decay, (1.0 + global_step) / (10.0 + global_step))
        with torch.no_grad():
            for p_ema, p_cur in zip(ema_model.parameters(), model.parameters()):
                p_ema.mul_(d).add_(p_cur, alpha=1.0 - d)
            for b_ema, b_cur in zip(ema_model.buffers(), model.buffers()):
                b_ema.copy_(b_cur)

        tot_loss += float(loss.item())
        tot_z += float(pz.item())
        tot_q += float(pq.item())
        tot_p += float(pp.item())
        tot_adv += float(padv.item())
        steps += 1

    return (
        tot_loss / max(1, steps),
        tot_z / max(1, steps),
        tot_q / max(1, steps),
        tot_p / max(1, steps),
        tot_adv / max(1, steps),
        global_step,
    )


def compute_lr(it: int, lr: float, min_lr: float, total_iters: int) -> float:
    if it == 0:
        return lr * 0.35
    if it == 1:
        return lr * 0.675
    progress = min(1.0, max(0.0, (it - 2) / max(1, total_iters - 3)))
    return float(min_lr + 0.5 * (lr - min_lr) * (1.0 + np.cos(np.pi * progress)))


def main():
    search_choices = ["rollout", "expectimax", "hybrid", "leaf1ply", "neural_sh", "rollout_sh"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", type=int, default=2, choices=[2, 3])
    ap.add_argument("--hidden-dim", type=int, default=320)
    ap.add_argument("--num-blocks", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--epochs-per-iter", type=int, default=2)
    ap.add_argument("--bootstrap-epochs", type=int, default=3)
    ap.add_argument("--opp-nn", type=int, default=0)
    ap.add_argument("--gate-every", type=int, default=4)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--total-iters", type=int, default=40)
    ap.add_argument("--games-per-iter", type=int, default=4000)
    ap.add_argument("--sims", type=int, default=400)
    ap.add_argument("--samples-per-iter", type=int, default=140000)
    ap.add_argument("--lr", type=float, default=1.0e-3)
    ap.add_argument("--min-lr", type=float, default=1.5e-4)
    ap.add_argument("--ema-decay", type=float, default=0.992)
    ap.add_argument("--window", type=int, default=10)
    ap.add_argument("--arena-pairs", type=int, default=300)
    ap.add_argument("--arena-sims", type=int, default=320)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--search", type=str, default="rollout", choices=search_choices)
    ap.add_argument("--bootstrap-mcts", action="store_true")
    ap.add_argument("--bootstrap-weights", type=str, default="")
    ap.add_argument("--anchor-bin", type=str, default="")
    ap.add_argument("--anchor-search", type=str, default="rollout", choices=search_choices)
    ap.add_argument("--bench-every", type=int, default=4)
    ap.add_argument("--init-checkpoint", type=str, default="")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    SHARDS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    verify_suit_permutation_invariants(device)
    suit_perms_t = torch.tensor(ALL_SUIT_PERMS, dtype=torch.long, device=device)

    ckpt_path = CKPT_DIR / f"state_{args.players}p.pt"
    best_ckpt_path = CKPT_DIR / f"best_{args.players}p.pt"
    history_path = CKPT_DIR / f"history_{args.players}p.jsonl"
    champ_bin = MODELS_DIR / f"ofc_{args.players}p.bin"
    cand_bin = CKPT_DIR / f"cand_{args.players}p.bin"
    latest_ema_bin = CKPT_DIR / f"latest_ema_{args.players}p.bin"

    model = AlphaOFCNet(
        input_dim=FEATURE_DIM,
        hidden_dim=args.hidden_dim,
        num_blocks=args.num_blocks,
    ).to(device)
    ema_model = copy.deepcopy(model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-4)
    start_iter = 0
    global_step = 0
    shard_paths: list[Path] = []

    print(
        f"AlphaOFC v3 Trainer | players={args.players}P | net={model.hidden_dim}x{model.num_blocks} | feat={FEATURE_DIM} | search={args.search} | opp_nn={args.opp_nn} | device={device}",
        flush=True,
    )

    if args.resume and ckpt_path.exists():
        data = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(data["model"])
        if "ema_model" in data:
            ema_model.load_state_dict(data["ema_model"])
        else:
            ema_model.load_state_dict(data["model"])
        optimizer.load_state_dict(data["optimizer"])
        start_iter = int(data["iter"]) + 1
        global_step = int(data.get("global_step", 0))
        shard_paths = [Path(p) for p in data.get("shards", []) if Path(p).exists()]
        if not latest_ema_bin.exists():
            export_quantized_bin(ema_model, latest_ema_bin)
        print(f"Resumed from {ckpt_path} at iteration {start_iter} (global_step={global_step})", flush=True)
    elif args.init_checkpoint and Path(args.init_checkpoint).exists():
        data = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(data["model"])
        ema_model.load_state_dict(data["model"])
        export_quantized_bin(ema_model, latest_ema_bin)
        print(f"Warm-started weights from {args.init_checkpoint}", flush=True)

    np_rng = np.random.default_rng(20261206 + args.players * 100 + start_iter)
    end_iter = start_iter + args.iters

    for it in range(start_iter, end_iter):
        t0 = time.time()
        shard_path = SHARDS_DIR / f"shard_{args.players}p_it{it}.bin"

        # KataGo continuous self-play: always generate from latest EMA once bootstrapped.
        if latest_ema_bin.exists() and (it > 0 or args.resume or args.init_checkpoint):
            sp_weights = str(latest_ema_bin)
        elif args.bootstrap_weights and Path(args.bootstrap_weights).exists():
            sp_weights = args.bootstrap_weights
        elif champ_bin.exists():
            sp_weights = str(champ_bin)
        elif args.bootstrap_mcts:
            sp_weights = "mcts"
        else:
            sp_weights = "mcts"

        print(
            f"\n--- Iteration {it} | Self-Play ({args.games_per_iter} games, {args.sims} sims, search={args.search}, opp_nn={args.opp_nn}, weights={Path(sp_weights).name}) ---",
            flush=True,
        )
        sp_cmd = [
            str(CPP_BIN),
            "--mode",
            "selfplay",
            "--players",
            str(args.players),
            "--games",
            str(args.games_per_iter),
            "--sims",
            str(args.sims),
            "--search",
            args.search,
            "--opp-nn",
            str(args.opp_nn),
            "--threads",
            str(args.threads),
            "--seed",
            str(100000 + it * 997 + args.players * 37),
            "--weights",
            sp_weights,
            "--out",
            str(shard_path),
        ]
        sp_proc = subprocess.run(sp_cmd, check=True, text=True, capture_output=True)
        sp_line = sp_proc.stdout.strip().splitlines()[-1]
        print(sp_line, flush=True)

        m_foul = re.search(r"foul%=(\d+\.\d+)", sp_line)
        m_fl = re.search(r"fl%=(\d+\.\d+)", sp_line)
        sp_foul = float(m_foul.group(1)) if m_foul else 0.0
        sp_fl = float(m_fl.group(1)) if m_fl else 0.0

        shard_paths.append(shard_path)
        while len(shard_paths) > args.window:
            evicted = shard_paths.pop(0)
            if evicted != shard_path and evicted.exists():
                evicted.unlink(missing_ok=True)
                print(f"Evicted old shard {evicted.name}", flush=True)

        # Pre-train zero-leakage validation on newly generated shard
        eval_net = model if (it == 0 and not args.init_checkpoint and not args.resume) else ema_model
        val_loss, val_z, val_q, val_p, val_adv = evaluate_holdout_shard(
            eval_net, shard_path, device, batch_size=args.batch_size
        )
        print(
            f"Pre-train holdout val (8k max): loss={val_loss:.4f} z={val_z:.4f} q={val_q:.4f} adv={val_adv:.4f} policy={val_p:.4f}",
            flush=True,
        )

        # Sample bounded recency-weighted dataset from active replay window
        merged, shard_counts = sample_window_dataset(shard_paths, args.samples_per_iter, np_rng)
        lr_it = compute_lr(it, args.lr, args.min_lr, args.total_iters)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_it

        n_train = len(merged[9])
        total_buf = sum(shard_counts)
        epochs = (
            args.bootstrap_epochs
            if (it == 0 and not args.resume and not args.init_checkpoint)
            else args.epochs_per_iter
        )
        print(
            f"Training on {n_train:,}/{total_buf:,} decisions across {len(shard_paths)} shard(s) | epochs={epochs} bs={args.batch_size} lr={lr_it:.6f} on {device}...",
            flush=True,
        )
        tr_loss = tr_z = tr_q = tr_p = tr_adv = 0.0
        for ep in range(epochs):
            tr_loss, tr_z, tr_q, tr_p, tr_adv, global_step = train_pass_mps(
                model,
                ema_model,
                optimizer,
                device,
                merged,
                suit_perms_t,
                global_step,
                args.ema_decay,
                batch_size=args.batch_size,
            )
            print(
                f"  Train ep {ep + 1}/{epochs} | loss={tr_loss:.4f} z={tr_z:.4f} q={tr_q:.4f} adv={tr_adv:.4f} policy={tr_p:.4f} | step={global_step}",
                flush=True,
            )

        # Export latest EMA weights for continuous C++ self-play & arena gating
        export_quantized_bin(ema_model, cand_bin)
        shutil.copy2(cand_bin, latest_ema_bin)

        promoted = False
        should_gate = (
            (not champ_bin.exists())
            or (it > 0 and args.gate_every > 0 and (it + 1) % args.gate_every == 0)
            or (it > 0 and it == end_iter - 1)
        )
        if not champ_bin.exists():
            shutil.copy2(cand_bin, champ_bin)
            torch.save({"model": ema_model.state_dict()}, best_ckpt_path)
            promoted = True
            print(f"Promoted initial champion -> {champ_bin.name}", flush=True)
        elif should_gate:
            st1, line1 = run_arena(
                args.players,
                args.arena_pairs,
                args.arena_sims,
                args.arena_sims,
                str(cand_bin),
                str(champ_bin),
                search_a=args.search,
                search_b=args.search,
                threads=args.threads,
                seed=8000 + it,
                opp_nn_a=args.opp_nn,
                opp_nn_b=args.opp_nn,
            )
            ev1 = st1.get("match_ev", 0.0)
            se1 = st1.get("se", 0.0)
            print(f"  Arena Stage-1 vs Champ: {line1}", flush=True)
            if ev1 >= 0.35:
                promoted = True
            elif -0.10 <= ev1 < 0.35:
                st2, line2 = run_arena(
                    args.players,
                    args.arena_pairs,
                    args.arena_sims,
                    args.arena_sims,
                    str(cand_bin),
                    str(champ_bin),
                    search_a=args.search,
                    search_b=args.search,
                    threads=args.threads,
                    seed=18000 + it,
                    opp_nn_a=args.opp_nn,
                    opp_nn_b=args.opp_nn,
                )
                ev2 = st2.get("match_ev", 0.0)
                comb_ev = 0.5 * (ev1 + ev2)
                print(f"  Arena Stage-2 Confirm:  {line2} | combinedEV={comb_ev:+.2f}", flush=True)
                if comb_ev > 0.10:
                    promoted = True

            if promoted:
                shutil.copy2(cand_bin, champ_bin)
                torch.save({"model": ema_model.state_dict()}, best_ckpt_path)
                print(f"  PROMOTED new EMA champion -> {champ_bin.name}", flush=True)
            else:
                print(
                    f"  Kept existing champion (latest EMA continues self-play, stage1={ev1:+.2f} +/- {se1:.2f})",
                    flush=True,
                )
        else:
            print(
                f"  Self-play continues with {latest_ema_bin.name} (next gate at iter {((it // max(1, args.gate_every)) + 1) * args.gate_every - 1 if args.gate_every > 0 else end_iter - 1})",
                flush=True,
            )

        torch.save(
            {
                "iter": it,
                "global_step": global_step,
                "hidden_dim": args.hidden_dim,
                "num_blocks": args.num_blocks,
                "model": model.state_dict(),
                "ema_model": ema_model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "shards": [str(p) for p in shard_paths],
            },
            ckpt_path,
        )

        hist_entry: dict[str, object] = {
            "iter": it,
            "wall_sec": round(time.time() - t0, 2),
            "lr": round(lr_it, 7),
            "val_loss": round(val_loss, 5),
            "val_z": round(val_z, 5),
            "val_q": round(val_q, 5),
            "val_adv": round(val_adv, 5),
            "val_p": round(val_p, 5),
            "train_loss": round(tr_loss, 5),
            "sp_foul": sp_foul,
            "sp_fl": sp_fl,
            "promoted": promoted,
        }

        should_bench = (
            it == 0
            or (args.bench_every > 0 and (it + 1) % args.bench_every == 0)
            or (it == end_iter - 1)
        )
        if should_bench:
            ref_pairs = 240 if args.players == 2 else 140
            print(f"  --- Reference Benchmarks latest_ema (iter {it}, {ref_pairs} pairs) ---", flush=True)
            if args.anchor_bin and Path(args.anchor_bin).exists():
                pure_st, pure_line = run_arena(
                    args.players,
                    ref_pairs,
                    0,
                    0,
                    str(latest_ema_bin),
                    args.anchor_bin,
                    search_a=args.search,
                    search_b=args.anchor_search,
                    threads=args.threads,
                    seed=74000,
                    opp_nn_a=args.opp_nn,
                    opp_nn_b=0,
                )
                print(f"  vs Anchor (0-sim NN):          {pure_line}", flush=True)
                hist_entry["vs_anchor_pure_ev"] = pure_st.get("match_ev")
                hist_entry["vs_anchor_pure_se"] = pure_st.get("se")

                anc_st, anc_line = run_arena(
                    args.players,
                    ref_pairs,
                    args.arena_sims,
                    240,
                    str(latest_ema_bin),
                    args.anchor_bin,
                    search_a=args.search,
                    search_b=args.anchor_search,
                    threads=args.threads,
                    seed=71000,
                    opp_nn_a=args.opp_nn,
                    opp_nn_b=0,
                )
                print(f"  vs Anchor ({args.search} vs {args.anchor_search}): {anc_line}", flush=True)
                hist_entry["vs_anchor_ev"] = anc_st.get("match_ev")
                hist_entry["vs_anchor_se"] = anc_st.get("se")

                if not (args.search == args.anchor_search and args.arena_sims == 240):
                    same_st, same_line = run_arena(
                        args.players,
                        ref_pairs,
                        args.arena_sims,
                        args.arena_sims,
                        str(latest_ema_bin),
                        args.anchor_bin,
                        search_a=args.search,
                        search_b=args.search,
                        threads=args.threads,
                        seed=75000,
                        opp_nn_a=args.opp_nn,
                        opp_nn_b=args.opp_nn,
                    )
                    print(f"  vs Anchor (same {args.search}({args.arena_sims})): {same_line}", flush=True)
                    hist_entry["vs_anchor_same_ev"] = same_st.get("match_ev")
                    hist_entry["vs_anchor_same_se"] = same_st.get("se")

            mcts_st, mcts_line = run_arena(
                args.players,
                ref_pairs,
                args.arena_sims,
                240,
                str(latest_ema_bin),
                "mcts",
                search_a=args.search,
                search_b="rollout",
                threads=args.threads,
                seed=72000,
                opp_nn_a=args.opp_nn,
                opp_nn_b=0,
            )
            print(f"  vs v1-MCTS (240 sims):         {mcts_line}", flush=True)
            hist_entry["vs_mcts_ev"] = mcts_st.get("match_ev")

            heur_st, heur_line = run_arena(
                args.players,
                ref_pairs,
                args.arena_sims,
                0,
                str(latest_ema_bin),
                "heuristic",
                search_a=args.search,
                search_b="rollout",
                threads=args.threads,
                seed=73000,
                opp_nn_a=args.opp_nn,
                opp_nn_b=0,
            )
            print(f"  vs Heuristic:                  {heur_line}", flush=True)
            hist_entry["vs_heur_ev"] = heur_st.get("match_ev")
            hist_entry["ema_foul"] = heur_st.get("a_foul")
            hist_entry["ema_fl"] = heur_st.get("a_fl")
            hist_entry["ema_roy"] = heur_st.get("a_roy")

        with history_path.open("a", encoding="utf-8") as hf:
            hf.write(json.dumps(hist_entry) + "\n")

        print(f"Iteration {it} finished in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
