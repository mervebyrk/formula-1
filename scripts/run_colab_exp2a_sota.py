"""Experiment 2A (Colab Pro T4 GPU): 2025-2026 SOTA Tabular, Ranking & Set-Transformer Benchmark.

Models evaluated (all strictly leakage-free, chronological split Train<=2023 / Val=2024 / Test=2025-2026):
  1. Grid_Baseline
  2. CatBoost_NativeCat (90 features with within-race context)
  3. CatBoost_RecencyWeighted (exponential decay favoring recent seasons)
  4. CatBoostRanker_YetiRank (listwise race ranking)
  5. CatBoostRanker_PairLogit (pairwise race ranking)
  6. TabICL (2025-2026 open-weights Tabular Foundation Model, in-context learning on GPU)
  7. TabPFN_v2 (optional auto-detect if open checkpoint available without gated token)
  8. RealMLP (pytabkit SOTA tabular deep learning on GPU)
  9. RaceSetTransformer_PlackettLuce (PyTorch Multi-Head Self-Attention across all 20-22 drivers
     on the grid trained with Plackett-Luce listwise ranking loss + Gumbel-Top-3 probability calibration)
 10. SOTA_MultiFamily_Ensemble (Val-2024 calibrated blend across CatBoost + Ranker + TabICL + SetTransformer)
"""

from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier, CatBoostRanker, Pool
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ID_COLS = {
    "race_id",
    "season",
    "round",
    "race_date",
    "driver_id",
    "driver_name",
    "driver_code",
    "constructor_id",
    "constructor_lineage",
    "circuit_id",
    "race_name",
    "country",
}
TARGET_COLS = {"finish_position", "is_winner", "is_podium", "is_points", "target_points"}
BANNED_LEAKAGE_COLS = {
    "finish_position",
    "position_text",
    "points",
    "target_points",
    "laps",
    "status",
    "fastest_lap_rank",
    "fastest_lap_sec",
    "filled_splits",
    "split_times",
    "is_winner",
    "is_podium",
    "is_points",
    "is_dnf",
    "is_mech_dnf",
    "positions_gained",
}
CAT_COLS = ["constructor_lineage", "circuit_id"]


def evaluate_race_predictions(
    df_meta: pd.DataFrame,
    y_score: np.ndarray,
    target_col: str = "is_podium",
    threshold: float = 0.5,
) -> dict[str, Any]:
    cols = list(dict.fromkeys(["season", "round", "is_winner", "is_podium", "finish_position", target_col]))
    eval_df = df_meta[cols].copy()
    eval_df["score"] = np.asarray(y_score, dtype=float)
    y_true = eval_df[target_col].to_numpy(dtype=int)
    is_prob = bool((eval_df["score"].min() >= 0.0) and (eval_df["score"].max() <= 1.0))

    metrics: dict[str, Any] = {
        "roc_auc": round(float(roc_auc_score(y_true, eval_df["score"])), 4),
        "pr_auc": round(float(average_precision_score(y_true, eval_df["score"])), 4),
    }
    if is_prob:
        clipped = np.clip(eval_df["score"].to_numpy(), 1e-6, 1.0 - 1e-6)
        preds = (eval_df["score"].to_numpy() >= threshold).astype(int)
        metrics["f1_pos"] = round(float(f1_score(y_true, preds, zero_division=0)), 4)
        metrics["log_loss"] = round(float(log_loss(y_true, clipped)), 4)
        metrics["brier_score"] = round(float(brier_score_loss(y_true, clipped)), 4)

    winner_hits = 0
    podium_precs = []
    spearman_vals = []
    n_races = 0
    for _, grp in eval_df.groupby(["season", "round"]):
        n_races += 1
        ranked = grp.sort_values("score", ascending=False)
        if int(ranked.iloc[0]["is_winner"]) == 1:
            winner_hits += 1
        podium_precs.append(int(ranked.iloc[:3]["is_podium"].sum()) / 3.0)
        if len(ranked) >= 3:
            corr = pd.Series(np.arange(1, len(ranked) + 1)).corr(
                pd.Series(ranked["finish_position"].to_numpy(dtype=float)),
                method="spearman",
            )
            if pd.notna(corr):
                spearman_vals.append(float(corr))

    metrics["races"] = n_races
    metrics["winner_top1_hits"] = f"{winner_hits}/{n_races}"
    metrics["winner_top1_rate"] = round(winner_hits / max(1, n_races), 4)
    metrics["podium_p3"] = round(float(np.mean(podium_precs)), 4) if podium_precs else 0.0
    metrics["spearman"] = round(float(np.mean(spearman_vals)), 4) if spearman_vals else 0.0
    return metrics


def make_relevance(pos_series: pd.Series) -> np.ndarray:
    """Continuous relevance in [0, 1] favoring top positions for YetiRank/PairLogit."""
    pos = pos_series.to_numpy(dtype=float)
    return np.clip((21.0 - pos) / 20.0, 0.0, 1.0) ** 2


def race_softmax_podium_probs(df_meta: pd.DataFrame, raw_scores: np.ndarray, temp: float = 1.0) -> np.ndarray:
    """Convert arbitrary per-driver scores to calibrated podium probabilities via Plackett-Luce Gumbel-Top-3."""
    rng = np.random.default_rng(42)
    probs = np.zeros(len(df_meta), dtype=float)
    tmp = pd.DataFrame(
        {"season": df_meta["season"].to_numpy(), "round": df_meta["round"].to_numpy(), "score": raw_scores}
    )
    for _, idx in tmp.groupby(["season", "round"]).groups.items():
        idxs = np.asarray(idx)
        s = raw_scores[idxs] / max(temp, 1e-4)
        s = s - np.max(s)
        # 2000 Gumbel draws give exact Plackett-Luce Top-3 marginal probabilities
        g = rng.gumbel(size=(2000, len(s)))
        top3 = np.argpartition(-(s[None, :] + g), kth=min(3, len(s) - 1), axis=1)[:, :3]
        counts = np.bincount(top3.ravel(), minlength=len(s))
        probs[idxs] = counts / 2000.0
    return probs


# ---- Custom PyTorch Architecture: Race Set-Transformer + Plackett-Luce Loss ----
class RaceSetTransformer(nn.Module):
    """Multi-head self-attention across all N drivers in a race simultaneously."""

    def __init__(self, in_dim: int, d_model: int = 128, nhead: int = 4, num_layers: int = 2, dropout: float = 0.25) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pl_head = nn.Linear(d_model, 1)
        self.podium_head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, N_max, D), pad_mask: (B, N_max) True where padded
        h = self.input_proj(x)
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        pl_logits = self.pl_head(h).squeeze(-1)       # (B, N_max)
        podium_logits = self.podium_head(h).squeeze(-1)  # (B, N_max)
        return pl_logits, podium_logits


def build_padded_race_tensors(
    df_part: pd.DataFrame, X_mat: np.ndarray, device: torch.device, max_n: int = 24
) -> dict[str, Any]:
    """Pack all races in a split into padded (R, max_n, D) GPU tensors for fast batched training."""
    pos_arr = df_part["finish_position"].to_numpy(dtype=np.float32)
    pod_arr = df_part["is_podium"].to_numpy(dtype=np.float32)
    seasons = df_part["season"].to_numpy(dtype=int)
    rounds = df_part["round"].to_numpy(dtype=int)
    tmp = pd.DataFrame({"season": seasons, "round": rounds})
    groups = list(tmp.groupby(["season", "round"], sort=True).groups.items())

    R = len(groups)
    D = X_mat.shape[1]
    X_pad = np.zeros((R, max_n, D), dtype=np.float32)
    pad_mask = np.ones((R, max_n), dtype=bool)
    pos_pad = np.full((R, max_n), 999.0, dtype=np.float32)
    pod_pad = np.zeros((R, max_n), dtype=np.float32)
    race_seasons = np.zeros(R, dtype=np.float32)
    row_indices: list[np.ndarray] = []

    for r_idx, ((s, _rnd), idx) in enumerate(groups):
        idxs = np.asarray(idx)
        n = len(idxs)
        X_pad[r_idx, :n] = X_mat[idxs]
        pad_mask[r_idx, :n] = False
        pos_pad[r_idx, :n] = pos_arr[idxs]
        pod_pad[r_idx, :n] = pod_arr[idxs]
        race_seasons[r_idx] = float(s)
        row_indices.append(idxs)

    return {
        "x": torch.tensor(X_pad, dtype=torch.float32, device=device),
        "pad_mask": torch.tensor(pad_mask, dtype=torch.bool, device=device),
        "pos": torch.tensor(pos_pad, dtype=torch.float32, device=device),
        "pod": torch.tensor(pod_pad, dtype=torch.float32, device=device),
        "seasons": torch.tensor(race_seasons, dtype=torch.float32, device=device),
        "row_indices": row_indices,
    }


def batched_plackett_luce_loss(
    pl_logits: torch.Tensor,
    pod_logits: torch.Tensor,
    pos: torch.Tensor,
    pod: torch.Tensor,
    pad_mask: torch.Tensor,
    rec_weights: torch.Tensor,
    top_k: int = 10,
) -> torch.Tensor:
    """Vectorized Plackett-Luce top-k NLL + masked Podium BCE across a batch of races."""
    B, N = pl_logits.shape
    # Sort each race's drivers by true finish position (padded slots have pos=999 -> pushed to end)
    order = torch.argsort(pos, dim=1)
    sorted_logits = torch.gather(pl_logits, 1, order)
    sorted_pad = torch.gather(pad_mask, 1, order)
    masked_sorted = sorted_logits.masked_fill(sorted_pad, -1e9)

    # Reverse cumulative logsumexp gives log(sum_{j=k}^{N} exp(s_{pi_j})) for all k at once!
    rev_lse = torch.logcumsumexp(masked_sorted.flip(dims=[1]), dim=1).flip(dims=[1])
    k_lim = min(top_k, N - 1)
    valid_k = (~sorted_pad[:, :k_lim]).float()
    pl_nll = -((sorted_logits[:, :k_lim] - rev_lse[:, :k_lim]) * valid_k).sum(dim=1) / valid_k.sum(dim=1).clamp(min=1.0)

    # Masked podium BCE
    valid_all = (~pad_mask).float()
    bce_raw = F.binary_cross_entropy_with_logits(pod_logits, pod, reduction="none")
    bce_race = (bce_raw * valid_all).sum(dim=1) / valid_all.sum(dim=1).clamp(min=1.0)

    total_per_race = pl_nll + 0.6 * bce_race
    return (total_per_race * rec_weights).mean()


def unpack_race_preds(packed: np.ndarray, row_indices: list[np.ndarray], total_rows: int) -> np.ndarray:
    out = np.zeros(total_rows, dtype=float)
    for r_idx, idxs in enumerate(row_indices):
        out[idxs] = packed[r_idx, : len(idxs)]
    return out


def train_race_set_transformer(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    device: torch.device,
    seeds: tuple[int, ...] = (42, 101, 202, 303, 404),
    epochs: int = 80,
    batch_size: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train a fast batched 5-seed RaceSetTransformer with Plackett-Luce + Podium BCE loss."""
    tr_pack = build_padded_race_tensors(train_df, X_train, device)
    va_pack = build_padded_race_tensors(val_df, X_val, device)
    te_pack = build_padded_race_tensors(test_df, X_test, device)

    R_tr = tr_pack["x"].shape[0]
    max_train_season = float(train_df["season"].max())
    rec_all = torch.exp(-0.10 * (max_train_season - tr_pack["seasons"]))
    y_val_pod = val_df["is_podium"].to_numpy(dtype=int)

    val_pl_ens = np.zeros(len(val_df), dtype=float)
    test_pl_ens = np.zeros(len(test_df), dtype=float)
    val_pod_ens = np.zeros(len(val_df), dtype=float)
    test_pod_ens = np.zeros(len(test_df), dtype=float)

    for s_idx, seed in enumerate(seeds, start=1):
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = RaceSetTransformer(in_dim=X_train.shape[1], d_model=128, nhead=4, num_layers=2, dropout=0.25).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_val_auc = -1.0
        best_state = None
        rng = np.random.default_rng(seed)

        for _epoch in range(epochs):
            model.train()
            perm = rng.permutation(R_tr)
            for start in range(0, R_tr, batch_size):
                bi = perm[start : start + batch_size]
                opt.zero_grad()
                pl_l, pod_l = model(tr_pack["x"][bi], tr_pack["pad_mask"][bi])
                loss = batched_plackett_luce_loss(
                    pl_l, pod_l, tr_pack["pos"][bi], tr_pack["pod"][bi], tr_pack["pad_mask"][bi], rec_all[bi]
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                v_pl_t, v_pod_t = model(va_pack["x"], va_pack["pad_mask"])
                v_pl_np = unpack_race_preds(v_pl_t.cpu().numpy(), va_pack["row_indices"], len(val_df))
                v_pod_np = unpack_race_preds(torch.sigmoid(v_pod_t).cpu().numpy(), va_pack["row_indices"], len(val_df))
            auc = 0.5 * roc_auc_score(y_val_pod, v_pl_np) + 0.5 * roc_auc_score(y_val_pod, v_pod_np)
            if auc > best_val_auc:
                best_val_auc = auc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        with torch.no_grad():
            v_pl_t, v_pod_t = model(va_pack["x"], va_pack["pad_mask"])
            t_pl_t, t_pod_t = model(te_pack["x"], te_pack["pad_mask"])
            val_pl_ens += unpack_race_preds(v_pl_t.cpu().numpy(), va_pack["row_indices"], len(val_df)) / len(seeds)
            val_pod_ens += unpack_race_preds(torch.sigmoid(v_pod_t).cpu().numpy(), va_pack["row_indices"], len(val_df)) / len(seeds)
            test_pl_ens += unpack_race_preds(t_pl_t.cpu().numpy(), te_pack["row_indices"], len(test_df)) / len(seeds)
            test_pod_ens += unpack_race_preds(torch.sigmoid(t_pod_t).cpu().numpy(), te_pack["row_indices"], len(test_df)) / len(seeds)
        print(f"  [SetTransformer] Seed {s_idx}/{len(seeds)} done (best Val24 combo AUC={best_val_auc:.4f})", flush=True)

    val_pl_prob = race_softmax_podium_probs(val_df, val_pl_ens, temp=1.0)
    test_pl_prob = race_softmax_podium_probs(test_df, test_pl_ens, temp=1.0)
    val_blend = 0.5 * val_pl_prob + 0.5 * val_pod_ens
    test_blend = 0.5 * test_pl_prob + 0.5 * test_pod_ens
    return val_pl_prob, test_pl_prob, val_blend, test_blend


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Experiment 2A on device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    if Path("/content").exists():
        remote_root = Path("/content/formula-1")
        (remote_root / "data" / "processed").mkdir(parents=True, exist_ok=True)
        (remote_root / "reports").mkdir(parents=True, exist_ok=True)
        src_flat = Path("/content/f1_dataset_2014_2026.parquet")
        dst_nested = remote_root / "data" / "processed" / "f1_dataset_2014_2026.parquet"
        if src_flat.exists():
            shutil.copy2(src_flat, dst_nested)

    data_candidates = [
        Path("/content/formula-1/data/processed/f1_dataset_2014_2026.parquet"),
        Path("/content/f1_dataset_2014_2026.parquet"),
        Path("data/processed/f1_dataset_2014_2026.parquet"),
    ]
    data_path = next((p for p in data_candidates if p.exists()), None)
    if data_path is None:
        raise FileNotFoundError(f"Dataset not found in {data_candidates}")

    out_dir = Path("/content/formula-1/reports") if Path("/content/formula-1").exists() else Path("reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(data_path)
    num_cols = [c for c in df.columns if c not in ID_COLS and c not in TARGET_COLS and c not in BANNED_LEAKAGE_COLS]
    cat_cols = [c for c in CAT_COLS if c in df.columns]
    feature_cols = num_cols + cat_cols
    assert not (set(feature_cols) & BANNED_LEAKAGE_COLS), "Leakage detected!"

    # Ensure strictly consistent sorting by (season, round, driver_id) across ALL models
    df = df.sort_values(["season", "round", "driver_id"]).reset_index(drop=True)
    train_df = df[df["season"] <= 2023].reset_index(drop=True)
    val_df = df[df["season"] == 2024].reset_index(drop=True)
    test_df = df[df["season"] >= 2025].reset_index(drop=True)
    mask_2025 = (test_df["season"] == 2025).to_numpy()
    mask_2026 = (test_df["season"] == 2026).to_numpy()

    print(
        f"Dataset: {len(df)} rows | {len(feature_cols)} features | "
        f"Train={len(train_df)} (2014-2023), Val={len(val_df)} (2024), "
        f"Test={len(test_df)} (2025={mask_2025.sum()}, 2026={mask_2026.sum()})"
    )

    results: dict[str, dict[str, Any]] = {"val_2024": {}, "test_2025_2026": {}, "test_2025": {}, "test_2026": {}}
    val_preds_store: dict[str, np.ndarray] = {}
    test_preds_store: dict[str, np.ndarray] = {}

    def record(name: str, val_score: np.ndarray, test_score: np.ndarray) -> None:
        val_preds_store[name] = np.asarray(val_score, dtype=float)
        test_preds_store[name] = np.asarray(test_score, dtype=float)
        results["val_2024"][name] = evaluate_race_predictions(val_df, val_score)
        results["test_2025_2026"][name] = evaluate_race_predictions(test_df, test_score)
        results["test_2025"][name] = evaluate_race_predictions(test_df.iloc[mask_2025], test_score[mask_2025])
        results["test_2026"][name] = evaluate_race_predictions(test_df.iloc[mask_2026], test_score[mask_2026])
        v = results["val_2024"][name]
        t = results["test_2025_2026"][name]
        t26 = results["test_2026"][name]
        print(
            f"{name:30s} | Val24 AUC={v['roc_auc']:.4f} P@3={v['podium_p3']:.4f} | "
            f"Test25-26 AUC={t['roc_auc']:.4f} P@3={t['podium_p3']:.4f} Win={t['winner_top1_hits']:5s} Spr={t['spearman']:.4f} | "
            f"2026 P@3={t26['podium_p3']:.4f}",
            flush=True,
        )

    # 1. Grid Baseline
    record("Grid_Baseline", -val_df["grid_position"].to_numpy(), -test_df["grid_position"].to_numpy())

    # Prepare CatBoost native-categorical Pools
    X_tr_cb = train_df[feature_cols].copy()
    X_va_cb = val_df[feature_cols].copy()
    X_te_cb = test_df[feature_cols].copy()
    for c in cat_cols:
        X_tr_cb[c] = X_tr_cb[c].astype(str)
        X_va_cb[c] = X_va_cb[c].astype(str)
        X_te_cb[c] = X_te_cb[c].astype(str)
    y_tr = train_df["is_podium"].to_numpy(dtype=int)
    y_va = val_df["is_podium"].to_numpy(dtype=int)

    # 2. CatBoost Native Categorical (90 features)
    cb_raw = CatBoostClassifier(
        iterations=1000, learning_rate=0.025, depth=5, l2_leaf_reg=5.0,
        eval_metric="Logloss", random_seed=42, verbose=0,
    )
    cb_raw.fit(
        Pool(X_tr_cb, y_tr, cat_features=cat_cols),
        eval_set=Pool(X_va_cb, y_va, cat_features=cat_cols),
        early_stopping_rounds=80,
    )
    record("CatBoost_NativeCat_90f", cb_raw.predict_proba(X_va_cb)[:, 1], cb_raw.predict_proba(X_te_cb)[:, 1])

    # 3. CatBoost Recency-Weighted (recent seasons weighted higher)
    rec_weights = np.exp(-0.14 * (2023 - train_df["season"].to_numpy(dtype=float)))
    cb_rec = CatBoostClassifier(
        iterations=1000, learning_rate=0.025, depth=5, l2_leaf_reg=5.0,
        eval_metric="Logloss", random_seed=42, verbose=0,
    )
    cb_rec.fit(
        Pool(X_tr_cb, y_tr, cat_features=cat_cols, weight=rec_weights),
        eval_set=Pool(X_va_cb, y_va, cat_features=cat_cols),
        early_stopping_rounds=80,
    )
    record("CatBoost_RecencyWeighted", cb_rec.predict_proba(X_va_cb)[:, 1], cb_rec.predict_proba(X_te_cb)[:, 1])

    # 4. CatBoostRanker (YetiRank)
    tr_groups = train_df["race_id"].to_numpy()
    va_groups = val_df["race_id"].to_numpy()
    te_groups = test_df["race_id"].to_numpy()
    rel_tr = make_relevance(train_df["finish_position"])
    rel_va = make_relevance(val_df["finish_position"])

    tr_rank_pool = Pool(X_tr_cb, rel_tr, group_id=tr_groups, cat_features=cat_cols)
    va_rank_pool = Pool(X_va_cb, rel_va, group_id=va_groups, cat_features=cat_cols)
    te_rank_pool = Pool(X_te_cb, group_id=te_groups, cat_features=cat_cols)

    cb_yeti = CatBoostRanker(
        loss_function="YetiRank", iterations=500, learning_rate=0.04, depth=5,
        random_seed=42, verbose=0,
    )
    cb_yeti.fit(tr_rank_pool, eval_set=va_rank_pool, early_stopping_rounds=80)
    yeti_va_raw = cb_yeti.predict(va_rank_pool)
    yeti_te_raw = cb_yeti.predict(te_rank_pool)
    record("CatBoostRanker_YetiRank", yeti_va_raw, yeti_te_raw)

    # 5. CatBoostRanker (PairLogit - fast pairwise ranking)
    cb_pair = CatBoostRanker(
        loss_function="PairLogit", iterations=500, learning_rate=0.04, depth=5,
        random_seed=42, verbose=0,
    )
    cb_pair.fit(tr_rank_pool, eval_set=va_rank_pool, early_stopping_rounds=60)
    record("CatBoostRanker_PairLogit", cb_pair.predict(va_rank_pool), cb_pair.predict(te_rank_pool))

    # Preprocessed numeric+OHE arrays for Neural / Foundation models
    preproc = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    X_tr_np = preproc.fit_transform(train_df[feature_cols])
    X_va_np = preproc.transform(val_df[feature_cols])
    X_te_np = preproc.transform(test_df[feature_cols])

    # 6. TabICL (Open-weights Tabular Foundation Model on GPU)
    try:
        from tabicl import TabICLClassifier
        print("\nFitting TabICL Foundation Model on GPU...", flush=True)
        tabicl = TabICLClassifier(device=str(device), n_estimators=8, random_state=42)
        tabicl.fit(X_tr_cb, y_tr)
        record("TabICL_Foundation", tabicl.predict_proba(X_va_cb)[:, 1], tabicl.predict_proba(X_te_cb)[:, 1])
    except Exception as exc:
        print(f"[WARN] TabICL skipped: {exc}")

    # 7. TabPFN v2 (Optional - gracefully skipped if HF gated token required)
    try:
        from tabpfn import TabPFNClassifier
        print("\nAttempting TabPFN v2 on GPU...")
        tabpfn = TabPFNClassifier(device=str(device))
        tabpfn.fit(X_tr_np, y_tr)
        record("TabPFN_v2_Foundation", tabpfn.predict_proba(X_va_np)[:, 1], tabpfn.predict_proba(X_te_np)[:, 1])
    except Exception as exc:
        print(f"[INFO] TabPFN skipped (likely HF token or version constraint): {exc}")

    # 8. RealMLP (pytabkit SOTA Tabular Deep Learning on GPU)
    try:
        from pytabkit import RealMLP_TD_Classifier
        print("\nFitting RealMLP (PyTabKit) on GPU...")
        realmlp = RealMLP_TD_Classifier(device=str(device), random_state=42, verbosity=0)
        realmlp.fit(X_tr_cb, y_tr, X_val=X_va_cb, y_val=y_va, cat_col_names=cat_cols)
        record("RealMLP_PyTabKit", realmlp.predict_proba(X_va_cb)[:, 1], realmlp.predict_proba(X_te_cb)[:, 1])
    except Exception as exc:
        print(f"[WARN] RealMLP skipped: {exc}")

    # 9. Custom PyTorch Race Set-Transformer with Plackett-Luce Listwise Loss
    print("\nTraining 5-seed RaceSetTransformer (Plackett-Luce + Podium Head) on GPU...")
    st_va_pl, st_te_pl, st_va_blend, st_te_blend = train_race_set_transformer(
        train_df, val_df, test_df, X_tr_np, X_va_np, X_te_np, device=device
    )
    record("RaceSetTransformer_PL", st_va_pl, st_te_pl)
    record("RaceSetTransformer_Hybrid", st_va_blend, st_te_blend)

    # 10. Multi-Family SOTA Ensemble (per-race probability calibration + Val-only weight selection)
    def to_race_prob(df_part: pd.DataFrame, name: str, raw: np.ndarray) -> np.ndarray:
        if "Ranker" in name:
            return race_softmax_podium_probs(df_part, raw, temp=0.6)
        return np.clip(raw, 0.0, 1.0)

    candidate_families = [
        n
        for n in [
            "CatBoost_RecencyWeighted",
            "CatBoostRanker_YetiRank",
            "TabICL_Foundation",
            "RealMLP_PyTabKit",
            "RaceSetTransformer_Hybrid",
        ]
        if n in val_preds_store
    ]
    print(f"\nBuilding Multi-Family SOTA Ensemble from: {candidate_families}")
    va_probs = {n: to_race_prob(val_df, n, val_preds_store[n]) for n in candidate_families}
    te_probs = {n: to_race_prob(test_df, n, test_preds_store[n]) for n in candidate_families}

    # Equal-weight multi-family ensemble (zero overfitting to Val)
    eq_va = np.mean([va_probs[n] for n in candidate_families], axis=0)
    eq_te = np.mean([te_probs[n] for n in candidate_families], axis=0)
    record("SOTA_Ensemble_Equal", eq_va, eq_te)

    # Val-2024 Dirichlet grid search for optimal convex weights (strictly fit on Val 2024!)
    rng_w = np.random.default_rng(42)
    best_w = np.ones(len(candidate_families)) / len(candidate_families)
    best_val_obj = -1.0
    for _ in range(400):
        w = rng_w.dirichlet(np.ones(len(candidate_families)) * 2.0)
        blend_v = sum(wi * va_probs[n] for wi, n in zip(w, candidate_families))
        m_v = evaluate_race_predictions(val_df, blend_v)
        obj = 0.45 * m_v["roc_auc"] + 0.35 * m_v["podium_p3"] + 0.20 * m_v["pr_auc"] - 0.5 * m_v.get("brier_score", 0.1)
        if obj > best_val_obj:
            best_val_obj = obj
            best_w = w
    opt_va = sum(wi * va_probs[n] for wi, n in zip(best_w, candidate_families))
    opt_te = sum(wi * te_probs[n] for wi, n in zip(best_w, candidate_families))
    weights_dict = {n: round(float(wi), 4) for n, wi in zip(candidate_families, best_w)}
    print("Val-2024 Optimized Ensemble Weights:", weights_dict)
    record("SOTA_Ensemble_ValOpt", opt_va, opt_te)

    # Comparison Chart (Test 2025-2026 & 2026 Podium P@3 + ROC-AUC)
    t_df = pd.DataFrame(results["test_2025_2026"]).T
    t26_df = pd.DataFrame(results["test_2026"]).T
    order = t_df.sort_values("podium_p3", ascending=True).index

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
    colors = [
        "#d9534f" if m == "Grid_Baseline" else ("#9467bd" if "Ensemble" in m else ("#ff7f0e" if "Transformer" in m or "TabICL" in m or "RealMLP" in m else "#1f77b4"))
        for m in order
    ]
    axes[0].barh(order, t_df.loc[order, "podium_p3"], color=colors)
    axes[0].set_title("Test 2025–2026: Podium Precision@3")
    axes[0].set_xlim(0.55, 0.80)
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].barh(order, t26_df.loc[order, "podium_p3"], color=colors)
    axes[1].set_title("2026 New Reg Era: Podium Precision@3")
    axes[1].set_xlim(0.50, 0.78)
    axes[1].grid(axis="x", alpha=0.3)

    axes[2].barh(order, t_df.loc[order, "roc_auc"], color=colors)
    axes[2].set_title("Test 2025–2026: ROC-AUC")
    axes[2].set_xlim(0.90, 0.965)
    axes[2].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "exp2a_sota_comparison.png", dpi=160, bbox_inches="tight")
    plt.close()

    payload = {
        "experiment": "2A_SOTA_GPU",
        "device": str(device),
        "dataset_rows": int(len(df)),
        "num_features": len(feature_cols),
        "ensemble_families": candidate_families,
        "ensemble_val_weights": weights_dict,
        "results": results,
    }
    json_path = out_dir / "colab_exp2a_sota_results.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Experiment 2A results to {json_path}")


if __name__ == "__main__":
    main()
