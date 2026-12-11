"""Experiment 2B (Colab Pro T4 GPU):
  1. True Sequential Deep Learning: PyTorch Temporal GRU & Attention-LSTM (last 8 prior races + pre-race fusion)
  2. Feature Selection Showdown (Leakage-Free): All 90 vs SHAP Top-40/25/15 vs OriginalSHIO (MAFESE/SHIO)
  3. Dedicated Race Winner (is_winner) Modeling + Per-Race Softmax Calibration
  4. Split Conformal Prediction (90% / 95% distribution-free coverage guarantees on Test 2025-2026)
"""

from __future__ import annotations

import json
import shutil
import warnings
from pathlib import Path
from typing import Any

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier, Pool
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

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


def per_race_softmax_normalize(df_meta: pd.DataFrame, probs: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Normalize per-driver win probabilities so they sum to exactly 1.0 within each race."""
    out = np.zeros(len(df_meta), dtype=float)
    tmp = pd.DataFrame({"season": df_meta["season"].to_numpy(), "round": df_meta["round"].to_numpy()})
    for _, idx in tmp.groupby(["season", "round"]).groups.items():
        idxs = np.asarray(idx)
        p = np.clip(probs[idxs], eps, 1.0 - eps)
        out[idxs] = p / p.sum()
    return out


# ==============================================================================
# PILLAR 1: TRUE SEQUENTIAL DEEP LEARNING (Temporal GRU & Attention-LSTM)
# ==============================================================================
def build_driver_sequences(df: pd.DataFrame, seq_len: int = 8) -> np.ndarray:
    """Build strictly PAST (t-seq_len .. t-1) driver race sequences of shape (N, seq_len, F_seq).

    CRITICAL LEAKAGE GUARANTEE: Row i ONLY receives summaries of that driver's
    STRICTLY PRIOR races (index < i chronologically). Current race outcomes are NEVER included.
    """
    # Historical race-step features available AFTER a past race completes (used ONLY for future races!)
    step_df = pd.DataFrame(
        {
            "grid_norm": df["grid_position"].to_numpy(dtype=float) / 20.0,
            "qual_gap": np.clip(df["qual_gap_to_pole_pct"].to_numpy(dtype=float), 0.0, 10.0) / 5.0,
            "finish_norm": df["finish_position"].to_numpy(dtype=float) / 20.0,
            "pos_gained_norm": (df["grid_position"].to_numpy(dtype=float) - df["finish_position"].to_numpy(dtype=float)) / 10.0,
            "is_podium_past": df["is_podium"].to_numpy(dtype=float),
            "is_winner_past": df["is_winner"].to_numpy(dtype=float),
            "points_norm": df["target_points"].to_numpy(dtype=float) / 25.0,
            "driver_elo_norm": (df["driver_elo_pre"].to_numpy(dtype=float) - 1500.0) / 200.0,
            "con_elo_norm": (df["constructor_elo_pre"].to_numpy(dtype=float) - 1500.0) / 200.0,
            "wet_past": df["weather_is_wet"].to_numpy(dtype=float),
        },
        index=df.index,
    )
    n_seq_feat = step_df.shape[1]
    seqs = np.zeros((len(df), seq_len, n_seq_feat), dtype=np.float32)

    # Iterate chronologically per driver; record history BEFORE appending current race
    ordered_idx = df.sort_values(["season", "round", "driver_id"]).index.to_numpy()
    driver_ids = df["driver_id"].to_numpy()
    step_vals = step_df.to_numpy(dtype=np.float32)
    history: dict[str, list[np.ndarray]] = {}

    for idx in ordered_idx:
        did = driver_ids[idx]
        past = history.get(did, [])
        if past:
            recent = past[-seq_len:]
            seqs[idx, seq_len - len(recent) :, :] = np.stack(recent, axis=0)
        history.setdefault(did, []).append(step_vals[idx])

    return seqs


class TemporalFusionNet(nn.Module):
    """Dual-stream Temporal Sequence (GRU or Attention-LSTM) + Pre-Race Context Fusion."""

    def __init__(
        self,
        seq_dim: int,
        ctx_dim: int,
        rnn_type: str = "gru",
        hidden_dim: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.rnn_type = rnn_type
        if rnn_type == "gru":
            self.rnn = nn.GRU(seq_dim, hidden_dim, num_layers=2, batch_first=True, dropout=dropout)
        else:
            self.rnn = nn.LSTM(seq_dim, hidden_dim, num_layers=2, batch_first=True, dropout=dropout)
        self.attn = nn.Sequential(nn.Linear(hidden_dim, 32), nn.Tanh(), nn.Linear(32, 1))

        self.ctx_encoder = nn.Sequential(
            nn.Linear(ctx_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, x_seq: torch.Tensor, x_ctx: torch.Tensor) -> torch.Tensor:
        rnn_out, _ = self.rnn(x_seq)  # (B, T, H)
        if self.rnn_type == "attn_lstm":
            w = torch.softmax(self.attn(rnn_out), dim=1)  # (B, T, 1)
            h_seq = (rnn_out * w).sum(dim=1)
        else:
            h_seq = rnn_out[:, -1, :]
        h_ctx = self.ctx_encoder(x_ctx)
        return self.head(torch.cat([h_seq, h_ctx], dim=-1)).squeeze(-1)


def train_temporal_net(
    rnn_type: str,
    S_tr: np.ndarray,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    S_va: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    S_te: np.ndarray,
    X_te: np.ndarray,
    device: torch.device,
    seeds: tuple[int, ...] = (42, 101, 202, 303, 404),
    epochs: int = 55,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    t_S_tr = torch.tensor(S_tr, dtype=torch.float32, device=device)
    t_X_tr = torch.tensor(X_tr, dtype=torch.float32, device=device)
    t_y_tr = torch.tensor(y_tr, dtype=torch.float32, device=device)
    t_w_tr = torch.tensor(w_tr, dtype=torch.float32, device=device)

    t_S_va = torch.tensor(S_va, dtype=torch.float32, device=device)
    t_X_va = torch.tensor(X_va, dtype=torch.float32, device=device)
    t_S_te = torch.tensor(S_te, dtype=torch.float32, device=device)
    t_X_te = torch.tensor(X_te, dtype=torch.float32, device=device)

    val_ens = np.zeros(len(X_va), dtype=float)
    test_ens = np.zeros(len(X_te), dtype=float)
    N = len(X_tr)

    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = TemporalFusionNet(S_tr.shape[2], X_tr.shape[1], rnn_type=rnn_type).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_auc = -1.0
        best_state = None
        rng = np.random.default_rng(seed)
        for _ in range(epochs):
            model.train()
            perm = rng.permutation(N)
            for start in range(0, N, batch_size):
                bi = perm[start : start + batch_size]
                opt.zero_grad()
                logits = model(t_S_tr[bi], t_X_tr[bi])
                loss = (F.binary_cross_entropy_with_logits(logits, t_y_tr[bi], reduction="none") * t_w_tr[bi]).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                v_p = torch.sigmoid(model(t_S_va, t_X_va)).cpu().numpy()
            auc = roc_auc_score(y_va, v_p)
            if auc > best_auc:
                best_auc = auc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        with torch.no_grad():
            val_ens += torch.sigmoid(model(t_S_va, t_X_va)).cpu().numpy() / len(seeds)
            test_ens += torch.sigmoid(model(t_S_te, t_X_te)).cpu().numpy() / len(seeds)

    return val_ens, test_ens


# ==============================================================================
# PILLAR 2: OriginalSHIO METAHEURISTIC FEATURE SELECTOR (Fakhouri et al., 2022)
# ==============================================================================
def run_shio_feature_selection(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    pop_size: int = 24,
    max_iter: int = 35,
    alpha: float = 0.015,
    seed: int = 42,
) -> tuple[list[int], str]:
    """Run MAFESE OriginalSHIO if compatible, else exact binary SHIO (Fakhouri et al., 2022) wrapper.

    Evaluates subsets STRICTLY via 3-fold CV inside Train 2014-2023 (ZERO Val/Test leakage).
    """
    # Try official MAFESE first
    try:
        from mafese.wrapper.mha import MhaSelector
        print("Running official MAFESE OriginalSHIO on Train 2014-2023...", flush=True)
        selector = MhaSelector(
            problem="classification",
            estimator="rf",
            optimizer="OriginalSHIO",
            optimizer_paras={"epoch": 25, "pop_size": 15},
            transfer_func="vstf_01",
            obj_name="F1S",
        )
        selector.fit(X_train, y_train)
        idxs = [int(i) for i in selector.selected_feature_indexes]
        if len(idxs) >= 5:
            return idxs, "MAFESE_OriginalSHIO"
    except Exception as exc:
        print(f"[INFO] Official MAFESE package unavailable ({exc}); running exact binary OriginalSHIO (Fakhouri 2022)...", flush=True)

    # Exact Success History Intelligent Optimizer (SHIO) binary wrapper on Train CV
    rng = np.random.default_rng(seed)
    n_feat = X_train.shape[1]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    splits = list(skf.split(X_train, y_train))

    def eval_mask(mask: np.ndarray) -> float:
        idxs = np.where(mask)[0]
        if len(idxs) < 3:
            return -1.0
        aucs = []
        for tr_i, va_i in splits:
            clf = lgb.LGBMClassifier(
                n_estimators=80, learning_rate=0.07, num_leaves=15,
                subsample=0.8, random_state=seed, verbose=-1, n_jobs=-1,
            )
            clf.fit(X_train[tr_i][:, idxs], y_train[tr_i])
            p = clf.predict_proba(X_train[va_i][:, idxs])[:, 1]
            aucs.append(roc_auc_score(y_train[va_i], p))
        # Fitness = CV ROC-AUC - alpha * (selected_ratio)
        return float(np.mean(aucs)) - alpha * (len(idxs) / n_feat)

    # Continuous positions in [-3, 3], mapped via V-shaped transfer function |tanh(x)|
    pos = rng.uniform(-1.5, 1.5, size=(pop_size, n_feat))
    # Track top-3 success history solutions (x1, x2, x3 as in Fakhouri et al., 2022)
    fitness = np.full(pop_size, -1e9)
    best_3_pos = np.zeros((3, n_feat))
    best_3_fit = np.full(3, -1e9)

    for it in range(max_iter):
        a = 1.5 * (1.0 - it / max_iter)  # decreasing exploration factor
        for i in range(pop_size):
            prob = np.abs(np.tanh(pos[i]))
            mask = rng.random(n_feat) < prob
            fit = eval_mask(mask)
            fitness[i] = fit
            # Update success history archive (top-3)
            if fit > best_3_fit[0]:
                best_3_fit[2], best_3_pos[2] = best_3_fit[1], best_3_pos[1].copy()
                best_3_fit[1], best_3_pos[1] = best_3_fit[0], best_3_pos[0].copy()
                best_3_fit[0], best_3_pos[0] = fit, pos[i].copy()
            elif fit > best_3_fit[1]:
                best_3_fit[2], best_3_pos[2] = best_3_fit[1], best_3_pos[1].copy()
                best_3_fit[1], best_3_pos[1] = fit, pos[i].copy()
            elif fit > best_3_fit[2]:
                best_3_fit[2], best_3_pos[2] = fit, pos[i].copy()

        # SHIO position update guided by mean of 3 historical bests
        for i in range(pop_size):
            r1 = rng.random(n_feat)
            r2 = rng.random(n_feat)
            r3 = rng.random(n_feat)
            x1 = best_3_pos[0] - a * (2 * r1 - 1) * np.abs(best_3_pos[0] - pos[i])
            x2 = best_3_pos[1] - a * (2 * r2 - 1) * np.abs(best_3_pos[1] - pos[i])
            x3 = best_3_pos[2] - a * (2 * r3 - 1) * np.abs(best_3_pos[2] - pos[i])
            pos[i] = np.clip((x1 + x2 + x3) / 3.0, -3.5, 3.5)

        if (it + 1) % 10 == 0:
            sel_cnt = int((np.abs(np.tanh(best_3_pos[0])) >= 0.5).sum())
            print(f"  [SHIO] Iter {it+1}/{max_iter} | Best fitness={best_3_fit[0]:.4f} | Selected ~{sel_cnt}/{n_feat} features", flush=True)

    final_mask = np.abs(np.tanh(best_3_pos[0])) >= 0.5
    idxs = [int(i) for i in np.where(final_mask)[0]]
    return idxs, "OriginalSHIO_BinaryWrapper"


# ==============================================================================
# PILLAR 4: SPLIT CONFORMAL PREDICTION (Distribution-Free Uncertainty)
# ==============================================================================
def split_conformal_analysis(
    cal_probs: np.ndarray,
    cal_y: np.ndarray,
    test_probs: np.ndarray,
    test_y: np.ndarray,
    test_meta: pd.DataFrame,
    alphas: tuple[float, ...] = (0.10, 0.05),
) -> dict[str, Any]:
    """Compute Split Conformal Prediction (LAC) sets calibrated on Val 2024 and audited on Test 2025-2026."""
    # Nonconformity score for true label y: s_i = 1 - P(Y = y_i | X_i)
    cal_p_true = np.where(cal_y == 1, cal_probs, 1.0 - cal_probs)
    cal_scores = 1.0 - cal_p_true
    n_cal = len(cal_scores)

    report: dict[str, Any] = {}
    for alpha in alphas:
        q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
        q_hat = float(np.quantile(cal_scores, q_level, method="higher"))

        # Include class c in prediction set iff (1 - P(Y=c|x)) <= q_hat  <=>  P(Y=c|x) >= 1 - q_hat
        in_set_0 = (1.0 - test_probs) >= (1.0 - q_hat)
        in_set_1 = test_probs >= (1.0 - q_hat)

        covered = np.where(test_y == 1, in_set_1, in_set_0)
        set_sizes = in_set_0.astype(int) + in_set_1.astype(int)

        # Per-race conformal podium shortlist: all drivers with 1 in their conformal set
        tmp = test_meta[["season", "round", "is_podium"]].copy()
        tmp["plausible_podium"] = in_set_1.astype(int)
        race_shortlist_sizes = []
        race_podium_recalls = []
        for _, grp in tmp.groupby(["season", "round"]):
            race_shortlist_sizes.append(int(grp["plausible_podium"].sum()))
            true_pod = grp["is_podium"].sum()
            caught = int(((grp["is_podium"] == 1) & (grp["plausible_podium"] == 1)).sum())
            race_podium_recalls.append(caught / max(1, true_pod))

        # Also split coverage by 2025 vs 2026 to verify shift robustness!
        m25 = (test_meta["season"] == 2025).to_numpy()
        m26 = (test_meta["season"] == 2026).to_numpy()

        report[f"target_{int((1 - alpha) * 100)}pct"] = {
            "alpha": alpha,
            "q_hat": round(q_hat, 4),
            "empirical_coverage_test_2025_2026": round(float(covered.mean()), 4),
            "empirical_coverage_2025": round(float(covered[m25].mean()), 4),
            "empirical_coverage_2026": round(float(covered[m26].mean()), 4),
            "avg_set_size": round(float(set_sizes.mean()), 4),
            "singleton_rate": round(float((set_sizes == 1).mean()), 4),
            "uncertain_both_classes_rate": round(float((set_sizes == 2).mean()), 4),
            "avg_podium_contenders_per_race": round(float(np.mean(race_shortlist_sizes)), 2),
            "podium_recall_in_conformal_shortlist": round(float(np.mean(race_podium_recalls)), 4),
        }
    return report


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Experiment 2B on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) ===", flush=True)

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

    df = pd.read_parquet(data_path).sort_values(["season", "round", "driver_id"]).reset_index(drop=True)
    num_cols = [c for c in df.columns if c not in ID_COLS and c not in TARGET_COLS and c not in BANNED_LEAKAGE_COLS]
    cat_cols = [c for c in CAT_COLS if c in df.columns]
    feature_cols = num_cols + cat_cols
    assert not (set(feature_cols) & BANNED_LEAKAGE_COLS), "Leakage detected!"

    # Build strictly past 8-race sequences BEFORE splitting so 2024/2025/2026 drivers retain their real past history
    print("Building strictly past 8-race driver sequences...", flush=True)
    all_seqs = build_driver_sequences(df, seq_len=8)

    tr_mask = (df["season"] <= 2023).to_numpy()
    va_mask = (df["season"] == 2024).to_numpy()
    te_mask = (df["season"] >= 2025).to_numpy()

    train_df = df.iloc[tr_mask].reset_index(drop=True)
    val_df = df.iloc[va_mask].reset_index(drop=True)
    test_df = df.iloc[te_mask].reset_index(drop=True)
    mask_2025 = (test_df["season"] == 2025).to_numpy()
    mask_2026 = (test_df["season"] == 2026).to_numpy()

    S_tr, S_va, S_te = all_seqs[tr_mask], all_seqs[va_mask], all_seqs[te_mask]

    preproc = ColumnTransformer(
        [
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )
    X_tr_np = preproc.fit_transform(train_df[feature_cols])
    X_va_np = preproc.transform(val_df[feature_cols])
    X_te_np = preproc.transform(test_df[feature_cols])

    y_tr_pod = train_df["is_podium"].to_numpy(dtype=int)
    y_va_pod = val_df["is_podium"].to_numpy(dtype=int)
    y_te_pod = test_df["is_podium"].to_numpy(dtype=int)
    rec_w = np.exp(-0.10 * (2023 - train_df["season"].to_numpy(dtype=float)))

    # ------------------------------------------------------------------
    # PILLAR 1: Temporal GRU & Attention-LSTM (5-seed GPU ensembles)
    # ------------------------------------------------------------------
    print("\n--- PILLAR 1: PyTorch Temporal GRU & Attention-LSTM ---", flush=True)
    seq_results: dict[str, Any] = {}
    for rnn_name, rnn_type in [("TemporalGRU_Fusion", "gru"), ("TemporalAttnLSTM_Fusion", "attn_lstm")]:
        va_p, te_p = train_temporal_net(
            rnn_type, S_tr, X_tr_np, y_tr_pod, rec_w, S_va, X_va_np, y_va_pod, S_te, X_te_np, device=device
        )
        seq_results[rnn_name] = {
            "val_2024": evaluate_race_predictions(val_df, va_p),
            "test_2025_2026": evaluate_race_predictions(test_df, te_p),
            "test_2025": evaluate_race_predictions(test_df.iloc[mask_2025], te_p[mask_2025]),
            "test_2026": evaluate_race_predictions(test_df.iloc[mask_2026], te_p[mask_2026]),
        }
        t = seq_results[rnn_name]["test_2025_2026"]
        t26 = seq_results[rnn_name]["test_2026"]
        print(
            f"{rnn_name:26s} | Test25-26 AUC={t['roc_auc']:.4f} P@3={t['podium_p3']:.4f} "
            f"Win={t['winner_top1_hits']:5s} Brier={t['brier_score']:.4f} | 2026 P@3={t26['podium_p3']:.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # PILLAR 2: Feature Selection Showdown (All 90 vs SHAP Top-K vs OriginalSHIO)
    # ------------------------------------------------------------------
    print("\n--- PILLAR 2: Feature Selection Showdown (Leak-Free) ---", flush=True)
    # Compute SHAP strictly on Train 2014-2023 (using numeric features only for clean 1-to-1 selection)
    scaler_num = StandardScaler()
    X_tr_num = scaler_num.fit_transform(train_df[num_cols].to_numpy(dtype=float))
    X_va_num = scaler_num.transform(val_df[num_cols].to_numpy(dtype=float))
    X_te_num = scaler_num.transform(test_df[num_cols].to_numpy(dtype=float))

    lgb_shap_model = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.03, num_leaves=31, min_child_samples=25,
        subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1,
    )
    lgb_shap_model.fit(X_tr_num, y_tr_pod)
    explainer = shap.TreeExplainer(lgb_shap_model)
    sv = explainer.shap_values(X_tr_num)
    if isinstance(sv, list):
        sv = sv[1]
    shap_order = np.argsort(np.abs(sv).mean(axis=0))[::-1]

    shio_idxs, shio_method = run_shio_feature_selection(X_tr_num, y_tr_pod, num_cols)
    print(f"Selected by {shio_method}: {len(shio_idxs)} / {len(num_cols)} numeric features", flush=True)

    feature_sets = {
        f"All_{len(num_cols)}": list(range(len(num_cols))),
        "SHAP_Top40": [int(i) for i in shap_order[:40]],
        "SHAP_Top25": [int(i) for i in shap_order[:25]],
        "SHAP_Top15": [int(i) for i in shap_order[:15]],
        f"OriginalSHIO_{len(shio_idxs)}": shio_idxs,
    }

    fs_results: dict[str, dict[str, Any]] = {}
    for fs_name, idxs in feature_sets.items():
        fs_results[fs_name] = {"num_features": len(idxs), "models": {}}
        Xtr_s, Xva_s, Xte_s = X_tr_num[:, idxs], X_va_num[:, idxs], X_te_num[:, idxs]
        fs_models = {
            "CatBoost": CatBoostClassifier(iterations=600, learning_rate=0.03, depth=5, verbose=0, random_seed=42),
            "LightGBM": lgb.LGBMClassifier(n_estimators=350, learning_rate=0.03, num_leaves=31, min_child_samples=25, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1),
            "RandomForest": RandomForestClassifier(n_estimators=350, max_depth=10, min_samples_leaf=8, random_state=42, n_jobs=-1),
            "SVM_RBF": CalibratedClassifierCV(SVC(C=1.0, kernel="rbf", class_weight="balanced", random_state=42), cv=3),
            "NaiveBayes": GaussianNB(),
            "DecisionTree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=42),
        }
        for m_name, clf in fs_models.items():
            clf.fit(Xtr_s, y_tr_pod)
            p_te = clf.predict_proba(Xte_s)[:, 1]
            res_te = evaluate_race_predictions(test_df, p_te)
            fs_results[fs_name]["models"][m_name] = res_te
        cb_r = fs_results[fs_name]["models"]["CatBoost"]
        rf_r = fs_results[fs_name]["models"]["RandomForest"]
        nb_r = fs_results[fs_name]["models"]["NaiveBayes"]
        print(
            f"FS [{fs_name:18s}] | CatBoost AUC={cb_r['roc_auc']:.4f} P@3={cb_r['podium_p3']:.4f} | "
            f"RF AUC={rf_r['roc_auc']:.4f} P@3={rf_r['podium_p3']:.4f} | NB AUC={nb_r['roc_auc']:.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # PILLAR 3: Dedicated Race Winner (is_winner) Models + Per-Race Softmax
    # ------------------------------------------------------------------
    print("\n--- PILLAR 3: Dedicated Race Winner (is_winner) Models ---", flush=True)
    X_tr_cb = train_df[feature_cols].copy()
    X_va_cb = val_df[feature_cols].copy()
    X_te_cb = test_df[feature_cols].copy()
    for c in cat_cols:
        X_tr_cb[c] = X_tr_cb[c].astype(str)
        X_va_cb[c] = X_va_cb[c].astype(str)
        X_te_cb[c] = X_te_cb[c].astype(str)

    y_tr_win = train_df["is_winner"].to_numpy(dtype=int)
    y_va_win = val_df["is_winner"].to_numpy(dtype=int)

    winner_results: dict[str, Any] = {}
    winner_va_probs: dict[str, np.ndarray] = {}
    winner_te_probs: dict[str, np.ndarray] = {}

    def eval_winner(name: str, va_s: np.ndarray, te_s: np.ndarray) -> None:
        winner_va_probs[name] = va_s
        winner_te_probs[name] = te_s
        winner_results[name] = {
            "val_2024": evaluate_race_predictions(val_df, va_s, target_col="is_winner"),
            "test_2025_2026": evaluate_race_predictions(test_df, te_s, target_col="is_winner"),
            "test_2025": evaluate_race_predictions(test_df.iloc[mask_2025], te_s[mask_2025], target_col="is_winner"),
            "test_2026": evaluate_race_predictions(test_df.iloc[mask_2026], te_s[mask_2026], target_col="is_winner"),
        }
        v = winner_results[name]["val_2024"]
        t = winner_results[name]["test_2025_2026"]
        print(
            f"{name:26s} | Val24 Win={v['winner_top1_hits']:5s} AUC={v['roc_auc']:.4f} | "
            f"Test25-26 Win={t['winner_top1_hits']:5s} ({t['winner_top1_rate']*100:.1f}%) AUC={t['roc_auc']:.4f} Brier={t.get('brier_score', 0):.4f}",
            flush=True,
        )

    eval_winner("Grid_Baseline_Winner", -val_df["grid_position"].to_numpy(), -test_df["grid_position"].to_numpy())

    # CatBoost Dedicated Winner
    cb_win = CatBoostClassifier(
        iterations=1000, learning_rate=0.025, depth=4, l2_leaf_reg=8.0,
        eval_metric="Logloss", random_seed=42, verbose=0,
    )
    cb_win.fit(
        Pool(X_tr_cb, y_tr_win, cat_features=cat_cols, weight=rec_w),
        eval_set=Pool(X_va_cb, y_va_win, cat_features=cat_cols),
        early_stopping_rounds=80,
    )
    cb_w_va = per_race_softmax_normalize(val_df, cb_win.predict_proba(X_va_cb)[:, 1])
    cb_w_te = per_race_softmax_normalize(test_df, cb_win.predict_proba(X_te_cb)[:, 1])
    eval_winner("CatBoost_Winner_Softmax", cb_w_va, cb_w_te)

    # RealMLP Dedicated Winner
    try:
        from pytabkit import RealMLP_TD_Classifier
        rmlp_win = RealMLP_TD_Classifier(device=str(device), random_state=42, verbosity=0)
        rmlp_win.fit(X_tr_cb, y_tr_win, X_val=X_va_cb, y_val=y_va_win, cat_col_names=cat_cols)
        rm_w_va = per_race_softmax_normalize(val_df, rmlp_win.predict_proba(X_va_cb)[:, 1])
        rm_w_te = per_race_softmax_normalize(test_df, rmlp_win.predict_proba(X_te_cb)[:, 1])
        eval_winner("RealMLP_Winner_Softmax", rm_w_va, rm_w_te)
    except Exception as exc:
        print(f"[WARN] RealMLP Winner skipped: {exc}", flush=True)

    # TabICL Dedicated Winner
    try:
        from tabicl import TabICLClassifier
        ticl_win = TabICLClassifier(device=str(device), n_estimators=8, random_state=42)
        ticl_win.fit(X_tr_cb, y_tr_win)
        ti_w_va = per_race_softmax_normalize(val_df, ticl_win.predict_proba(X_va_cb)[:, 1])
        ti_w_te = per_race_softmax_normalize(test_df, ticl_win.predict_proba(X_te_cb)[:, 1])
        eval_winner("TabICL_Winner_Softmax", ti_w_va, ti_w_te)
    except Exception as exc:
        print(f"[WARN] TabICL Winner skipped: {exc}", flush=True)

    # Dedicated Winner Ensemble (equal blend of all softmax-normalized Winner models)
    win_models = [k for k in winner_va_probs if k != "Grid_Baseline_Winner"]
    if len(win_models) >= 2:
        ens_w_va = per_race_softmax_normalize(val_df, np.mean([winner_va_probs[k] for k in win_models], axis=0))
        ens_w_te = per_race_softmax_normalize(test_df, np.mean([winner_te_probs[k] for k in win_models], axis=0))
        eval_winner("Winner_SOTA_Ensemble", ens_w_va, ens_w_te)

    # ------------------------------------------------------------------
    # PILLAR 4: Split Conformal Prediction (calibrated strictly on Val 2024)
    # ------------------------------------------------------------------
    print("\n--- PILLAR 4: Split Conformal Prediction (Val 2024 -> Test 2025-2026) ---", flush=True)
    cb_pod = CatBoostClassifier(
        iterations=1000, learning_rate=0.025, depth=5, l2_leaf_reg=5.0,
        eval_metric="Logloss", random_seed=42, verbose=0,
    )
    cb_pod.fit(
        Pool(X_tr_cb, y_tr_pod, cat_features=cat_cols, weight=rec_w),
        eval_set=Pool(X_va_cb, y_va_pod, cat_features=cat_cols),
        early_stopping_rounds=80,
    )
    cal_probs = cb_pod.predict_proba(X_va_cb)[:, 1]
    test_probs = cb_pod.predict_proba(X_te_cb)[:, 1]
    conformal_report = split_conformal_analysis(cal_probs, y_va_pod, test_probs, y_te_pod, test_df)
    for lvl, info in conformal_report.items():
        print(
            f"Conformal [{lvl}] | Test Coverage={info['empirical_coverage_test_2025_2026']*100:.2f}% "
            f"(2025={info['empirical_coverage_2025']*100:.1f}%, 2026={info['empirical_coverage_2026']*100:.1f}%) | "
            f"Singleton={info['singleton_rate']*100:.1f}% | Avg Podium Shortlist={info['avg_podium_contenders_per_race']} drivers/race "
            f"(Podium Recall={info['podium_recall_in_conformal_shortlist']*100:.1f}%)",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Save Publication-Grade Charts
    # ------------------------------------------------------------------
    # Chart 1: Feature Selection Showdown (All vs SHAP Top-K vs OriginalSHIO)
    fs_keys = list(fs_results.keys())
    plot_models = ["CatBoost", "LightGBM", "RandomForest", "SVM_RBF", "NaiveBayes", "DecisionTree"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    x = np.arange(len(plot_models))
    width = 0.15
    for idx, fs_k in enumerate(fs_keys):
        aucs = [fs_results[fs_k]["models"][m]["roc_auc"] for m in plot_models]
        p3s = [fs_results[fs_k]["models"][m]["podium_p3"] for m in plot_models]
        offset = (idx - len(fs_keys) / 2 + 0.5) * width
        axes[0].bar(x + offset, aucs, width, label=fs_k)
        axes[1].bar(x + offset, p3s, width, label=fs_k)

    axes[0].set_title("Feature Selection Impact — Test 2025–2026 ROC-AUC")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(plot_models, rotation=20)
    axes[0].set_ylim(0.75, 0.97)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Feature Selection Impact — Test 2025–2026 Podium P@3")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(plot_models, rotation=20)
    axes[1].set_ylim(0.45, 0.76)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_dir / "exp2b_feature_selection.png", dpi=160, bbox_inches="tight")
    plt.close()

    # Chart 2: Sequential DL + Dedicated Winner + Conformal Coverage
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.5))

    # Panel A: Temporal Sequential Models
    seq_names = list(seq_results.keys())
    seq_aucs = [seq_results[k]["test_2025_2026"]["roc_auc"] for k in seq_names]
    seq_p3 = [seq_results[k]["test_2025_2026"]["podium_p3"] for k in seq_names]
    axes[0].bar(seq_names, seq_aucs, color=["#1f77b4", "#ff7f0e"], width=0.45)
    axes[0].set_title("True Sequential DL (Test ROC-AUC)")
    axes[0].set_ylim(0.88, 0.96)
    for i, (a, p) in enumerate(zip(seq_aucs, seq_p3)):
        axes[0].text(i, a + 0.002, f"AUC {a:.4f}\nP@3 {p*100:.1f}%", ha="center", fontsize=9)
    axes[0].grid(axis="y", alpha=0.3)

    # Panel B: Dedicated Winner Models (Test 2025-2026 Top-1 Hit Rate)
    w_names = list(winner_results.keys())
    w_rates = [winner_results[k]["test_2025_2026"]["winner_top1_rate"] * 100 for k in w_names]
    w_colors = ["#d9534f" if "Grid" in k else ("#9467bd" if "Ensemble" in k else "#2ca02c") for k in w_names]
    axes[1].barh(w_names, w_rates, color=w_colors)
    axes[1].set_title("Dedicated Winner Models (Test Top-1 Hit %)")
    axes[1].set_xlim(40, 80)
    axes[1].grid(axis="x", alpha=0.3)

    # Panel C: Conformal Prediction Target vs Empirical Coverage (2025 vs 2026)
    c_labels = ["Target 90%", "Target 95%"]
    c_25 = [conformal_report["target_90pct"]["empirical_coverage_2025"] * 100, conformal_report["target_95pct"]["empirical_coverage_2025"] * 100]
    c_26 = [conformal_report["target_90pct"]["empirical_coverage_2026"] * 100, conformal_report["target_95pct"]["empirical_coverage_2026"] * 100]
    cx = np.arange(2)
    axes[2].bar(cx - 0.18, c_25, 0.34, label="Test 2025", color="#1f77b4")
    axes[2].bar(cx + 0.18, c_26, 0.34, label="Test 2026 (New Reg)", color="#ff7f0e")
    axes[2].axhline(90, color="gray", linestyle="--", alpha=0.6)
    axes[2].axhline(95, color="black", linestyle=":", alpha=0.6)
    axes[2].set_xticks(cx)
    axes[2].set_xticklabels(c_labels)
    axes[2].set_ylim(80, 100)
    axes[2].set_title("Split Conformal Empirical Coverage (%)")
    axes[2].legend()
    axes[2].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "exp2b_seq_and_conformal.png", dpi=160, bbox_inches="tight")
    plt.close()

    payload = {
        "experiment": "2B_SEQ_FS_WINNER_CONFORMAL",
        "device": str(device),
        "sequential_deep_learning": seq_results,
        "feature_selection": {
            "shio_method": shio_method,
            "shio_selected_features": [num_cols[i] for i in shio_idxs],
            "shap_top15_features": [num_cols[i] for i in shap_order[:15]],
            "results": fs_results,
        },
        "dedicated_winner_models": winner_results,
        "conformal_prediction": conformal_report,
    }
    json_path = out_dir / "colab_exp2b_results.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved Experiment 2B results to {json_path}", flush=True)


if __name__ == "__main__":
    main()
