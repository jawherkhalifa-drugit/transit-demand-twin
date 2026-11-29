"""Training loop for the spatio-temporal graph model."""
from __future__ import annotations

import time

import numpy as np
import torch

from .city import City
from .config import Config
from .features import Tensors, service_mask, split_origins
from .models.stgcn import STQuantileNet, cheb_polynomials, pinball_loss


def _batch(t: Tensors, origins: np.ndarray, S: int, device: str):
    H = S
    enc_idx = origins[:, None] + np.arange(-S, 0)[None, :]
    dec_idx = origins[:, None] + np.arange(H)[None, :]
    enc = torch.from_numpy(t.enc[enc_idx]).permute(0, 3, 2, 1)  # (B, C, N, T)
    dec = torch.from_numpy(t.dec[dec_idx]).permute(0, 2, 1, 3)  # (B, N, H, C)
    tgt = torch.from_numpy(t.ys[dec_idx]).permute(0, 2, 1)  # (B, N, H)
    return enc.to(device), dec.to(device), tgt.to(device)


def build_model(t: Tensors, city: City, cfg: Config) -> STQuantileNet:
    cheb = cheb_polynomials(city.adjacency(), cfg.cheb_k)
    return STQuantileNet(t.N, t.enc.shape[-1], t.dec.shape[-1], cheb, cfg.quantiles,
                         cfg.hidden, cfg.node_emb, cfg.dropout).to(cfg.device)


@torch.no_grad()
def predict(model: STQuantileNet, t: Tensors, origins: np.ndarray, cfg: Config) -> np.ndarray:
    """-> (len(origins), H, N, Q) in boardings."""
    model.eval()
    outs = []
    for i in range(0, len(origins), 64):
        enc, dec, _ = _batch(t, origins[i: i + 64], t.S, cfg.device)
        outs.append(model(enc, dec).cpu().numpy())
    pred = np.concatenate(outs).transpose(0, 2, 1, 3)  # (B, H, N, Q)
    pred = pred * t.scale[None, None, :, None]
    return np.maximum(pred, 0.0)


def train_stgcn(t: Tensors, city: City, cfg: Config, verbose: bool = True):
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = build_model(t, city, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    splits = split_origins(cfg)
    mask = torch.from_numpy(service_mask(cfg).astype(np.float32)).to(cfg.device)
    n_params = sum(p.numel() for p in model.parameters())
    if verbose:
        print(f"  STGCN parameters: {n_params:,} | train origins: {len(splits['train'])}")

    best, best_state, bad, history = np.inf, None, 0, []
    for epoch in range(cfg.epochs):
        model.train()
        t0 = time.time()
        order = rng.permutation(splits["train"])
        losses = []
        for i in range(0, len(order), cfg.batch_size):
            enc, dec, tgt = _batch(t, order[i: i + cfg.batch_size], t.S, cfg.device)
            pred = model(enc, dec)
            loss = pinball_loss(pred, tgt, cfg.quantiles)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(loss.item())
        sched.step()

        model.eval()
        with torch.no_grad():
            enc, dec, tgt = _batch(t, splits["val"], t.S, cfg.device)
            w = mask[None, None, :].expand_as(tgt)
            val = pinball_loss(model(enc, dec), tgt, cfg.quantiles, w).item()
        history.append({"epoch": epoch + 1, "train": float(np.mean(losses)), "val": val})
        if verbose:
            print(f"  epoch {epoch + 1:02d} train {np.mean(losses):.4f} val {val:.4f} "
                  f"({time.time() - t0:.1f}s)")
        if val < best - 1e-5:
            best, bad = val, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                if verbose:
                    print("  early stopping")
                break
    model.load_state_dict(best_state)
    return model, history
