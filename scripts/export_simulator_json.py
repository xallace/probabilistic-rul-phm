#!/usr/bin/env python3
"""Export compact, verified JSON data for the xallace.github.io PHM Fleet Cost & Survival Simulator.

Sources (strictly real verified artifacts; zero synthetic/fabricated values):
  1. Stage 1 (NASA C-MAPSS FD004, 248 held-out test engines):
     - FD004-verification-1a93534.zip -> final_cycle_predictions.csv + weibull_parameters.npz
  2. Stage 2 (CARE to Compare v6, Zenodo 15846963, 95 wind SCADA events):
     - results/stage2_care/metrics_care_all_farms_v3.json (Stage 2a ConvGRU 4-fold OOF CV)
     - results/stage2_care/metrics_stage2b_nbm_all_farms.json (Stage 2b healthy-only PCA & AE NBM)
     - CARE_To_Compare_v6.zip -> Wind Farm C / event_info.csv + datasets/55.csv
       (real Event 55 hourly SCADA scored with strictly healthy-only PCA + Denoising Autoencoder NBM)

Output:
  00_portfolio/xallace.github.io/assets/phm/fleet_simulator_data.json
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import math
import os
import random
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_FD004_ZIP = Path(
    r"G:\My Drive\agy\00_portfolio\xallace.github.io\Durability & Prognostics\FD004-verification-1a93534.zip"
)
DEFAULT_STAGE2_DIR = Path(
    r"G:\My Drive\agy\00_portfolio\probabilistic-rul-phm\results\stage2_care"
)
DEFAULT_CARE_ZIP = Path(
    r"G:\My Drive\Colab Notebooks\datasets\CARE_To_Compare_v6.zip"
)
DEFAULT_OUT_JSON = Path(
    r"G:\My Drive\agy\00_portfolio\xallace.github.io\assets\phm\fleet_simulator_data.json"
)

META_COLS = {"time_stamp", "asset_id", "id", "train_test", "status_type_id"}


def round_list(arr: np.ndarray, ndigits: int) -> list[float]:
    return [round(float(x), ndigits) for x in arr]


def load_stage1_engines(fd004_zip: Path) -> tuple[list[dict], dict]:
    """Load all 248 FD004 test engines and 5-member Weibull parameters for k6 and k1."""
    assert fd004_zip.exists(), f"Missing FD004 verification zip: {fd004_zip}"
    with zipfile.ZipFile(fd004_zip, "r") as zf:
        df = pd.read_csv(io.BytesIO(zf.read("final_cycle_predictions.csv")))
        npz = np.load(io.BytesIO(zf.read("weibull_parameters.npz")))
        scores = json.loads(zf.read("scores.json").decode("utf-8"))

    assert len(df) == 248, f"Expected 248 FD004 test engines, got {len(df)}"
    last_unit = npz["last_unit"]
    assert np.array_equal(df["unit_id"].values, last_unit), "Unit ID order mismatch between CSV and NPZ"

    k6_a = npz["k6_last_alpha"]  # (5, 248)
    k6_b = npz["k6_last_beta"]   # (5, 248)
    k1_a = npz["k1_last_alpha"]  # (5, 248)
    k1_b = npz["k1_last_beta"]   # (5, 248)

    for name, arr in [("k6_a", k6_a), ("k6_b", k6_b), ("k1_a", k1_a), ("k1_b", k1_b)]:
        assert arr.shape == (5, 248), f"{name} shape mismatch: {arr.shape}"
        assert np.all(np.isfinite(arr)) and np.all(arr > 0), f"Invalid non-positive/non-finite values in {name}"

    engines: list[dict] = []
    for i, row in df.iterrows():
        engines.append(
            {
                "u": int(row["unit_id"]),
                "lc": int(row["last_cycle"]),
                "rul": round(float(row["rul_official"]), 1),
                "rc": round(float(row["rul_capped"]), 1),
                "k6": {
                    "p05": round(float(row["k6_p05"]), 1),
                    "p50": round(float(row["k6_p50"]), 1),
                    "p95": round(float(row["k6_p95"]), 1),
                    "a": round_list(k6_a[:, i], 2),
                    "b": round_list(k6_b[:, i], 3),
                },
                "k1": {
                    "p05": round(float(row["k1_p05"]), 1),
                    "p50": round(float(row["k1_p50"]), 1),
                    "p95": round(float(row["k1_p95"]), 1),
                    "a": round_list(k1_a[:, i], 2),
                    "b": round_list(k1_b[:, i], 3),
                },
            }
        )

    meta = {
        "source": "FD004-verification-1a93534.zip (commit 1a93534 independent CPU verification)",
        "n_engines": len(engines),
        "n_ensemble": 5,
        "max_rul_cap": 130,
        "summary_scores": {
            "k6_capped_rmse": round(scores["k6"]["capped"]["rmse"], 2),
            "k6_capped_phm": round(scores["k6"]["capped"]["nasa_phm_score"], 1),
            "k6_official_rmse": round(scores["k6"]["official"]["rmse"], 2),
            "k6_brier_30": round(scores["k6"]["capped"]["brier_30"], 4),
            "k1_capped_rmse": round(scores["k1"]["capped"]["rmse"], 2),
            "k1_capped_phm": round(scores["k1"]["capped"]["nasa_phm_score"], 1),
            "k1_official_rmse": round(scores["k1"]["official"]["rmse"], 2),
            "k1_brier_30": round(scores["k1"]["capped"]["brier_30"], 4),
        },
    }
    return engines, meta


def _smooth_zscore(train_err: np.ndarray, pred_err: np.ndarray, roll_h: int = 24) -> np.ndarray:
    tr_s = pd.Series(train_err).rolling(roll_h, min_periods=1).mean().to_numpy()
    pr_s = pd.Series(pred_err).rolling(roll_h, min_periods=1).mean().to_numpy()
    med = float(np.median(tr_s))
    mad = float(np.median(np.abs(tr_s - med))) * 1.4826
    scale = max(mad, float(np.std(tr_s)) * 0.25, 1e-4)
    return (pr_s - med) / scale


def _fit_pca_95_numpy(tr_fit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact 95%-variance PCA subspace via NumPy SVD (matches sklearn PCA(0.95))."""
    mean = tr_fit.mean(axis=0, keepdims=True)
    Xc = tr_fit - mean
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = (S ** 2) / max(len(tr_fit) - 1, 1)
    cum = np.cumsum(var) / max(var.sum(), 1e-12)
    k = int(np.searchsorted(cum, 0.95) + 1)
    k = max(1, min(k, Vt.shape[0]))
    return mean, Vt[:k]  # (1, F), (k, F)


def _train_denoising_ae_torch(tr_fit: np.ndarray, seed: int = 42, epochs: int = 25):
    """Exact NormalBehaviorAutoencoder architecture from stage2b_care_nbm_autoencoder.ipynb."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    n_features = tr_fit.shape[1]
    h = min(128, max(32, n_features // 2))
    b = min(16, max(8, h // 2))

    class NormalBehaviorAutoencoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(n_features, h),
                nn.LayerNorm(h),
                nn.GELU(),
                nn.Dropout(0.10),
                nn.Linear(h, b),
                nn.LayerNorm(b),
                nn.GELU(),
            )
            self.decoder = nn.Sequential(
                nn.Linear(b, h),
                nn.LayerNorm(h),
                nn.GELU(),
                nn.Linear(h, n_features),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.decoder(self.encoder(x))

    model = NormalBehaviorAutoencoder()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Subsample up to 4000 healthy hours if larger (matches Stage 2b notebook convention)
    if len(tr_fit) > 4000:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(tr_fit), size=4000, replace=False)
        X_tr = tr_fit[idx]
    else:
        X_tr = tr_fit

    loader = DataLoader(TensorDataset(torch.from_numpy(X_tr.astype(np.float32))), batch_size=256, shuffle=True)
    model.train()
    for _ in range(epochs):
        for (xb,) in loader:
            xb_noisy = xb + 0.05 * torch.randn_like(xb)
            opt.zero_grad()
            recon = model(xb_noisy)
            loss = F.smooth_l1_loss(recon, xb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    model.eval()

    @torch.no_grad()
    def recon_mse(X: np.ndarray) -> np.ndarray:
        errs = []
        for i in range(0, len(X), 1024):
            xb = torch.from_numpy(X[i : i + 1024].astype(np.float32))
            recon = model(xb)
            errs.append(((recon - xb) ** 2).mean(dim=1).numpy())
        return np.concatenate(errs)

    return recon_mse


def extract_event55_trace(care_zip: Path, target_points: int = 200) -> dict:
    """Compute real Wind Farm C · Event 55 hourly PCA & Denoising AE NBM trace from CARE_To_Compare_v6.zip."""
    assert care_zip.exists(), f"Missing CARE dataset archive: {care_zip}"
    with zipfile.ZipFile(care_zip, "r") as zf:
        ei_member = next(
            m for m in zf.namelist()
            if "wind farm c" in m.lower() and m.lower().endswith("event_info.csv")
        )
        ev55_member = next(
            m for m in zf.namelist()
            if "wind farm c" in m.lower() and (m.endswith("/55.csv") or m.endswith("\\55.csv"))
        )

        ei_bytes = zf.read(ei_member)
        first_ei_line = ei_bytes[:2048].decode("utf-8", errors="ignore").splitlines()[0]
        sep_ei = ";" if first_ei_line.count(";") >= first_ei_line.count(",") else ","
        ei = pd.read_csv(io.BytesIO(ei_bytes), sep=sep_ei)
        row55 = ei[ei["event_id"].astype(str) == "55"].iloc[0]
        event_start = pd.to_datetime(row55["event_start"])
        event_end = pd.to_datetime(row55["event_end"]) if "event_end" in row55 and pd.notna(row55["event_end"]) else None
        event_desc = str(row55.get("event_description", "Anomaly event"))

        with zf.open(ev55_member) as fh:
            head_line = fh.readline().decode("utf-8", errors="ignore")
        sep_55 = ";" if head_line.count(";") >= head_line.count(",") else ","
        all_cols = [c.strip().strip('"') for c in head_line.strip().split(sep_55)]
        clean_sensors = [
            c for c in all_cols
            if c not in META_COLS
            and not any(bad in c.lower() for bad in ("_min", "_max", "_std", "min_", "max_", "std_"))
        ]
        keep_set = set(clean_sensors) | {"time_stamp", "train_test", "status_type_id"}

        with zf.open(ev55_member) as fh:
            df = pd.read_csv(fh, sep=sep_55, usecols=lambda c: c in keep_set)

    df["time_stamp"] = pd.to_datetime(df["time_stamp"], errors="coerce")
    df = df.dropna(subset=["time_stamp"]).sort_values("time_stamp")

    tt = df["train_test"].astype(str).str.strip().str.lower()
    tr_raw = df[tt == "train"]
    pr_raw = df[tt == "prediction"]
    if "status_type_id" in tr_raw.columns:
        tr_norm = tr_raw[tr_raw["status_type_id"] == 0]
        if len(tr_norm) >= 200:
            tr_raw = tr_norm

    num_cols = [c for c in clean_sensors if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    tr_h = tr_raw.set_index("time_stamp")[num_cols].resample("1h").mean().interpolate(limit=6).ffill().bfill()
    pr_h = pr_raw.set_index("time_stamp")[num_cols].resample("1h").mean().interpolate(limit=6).ffill().bfill()

    active = [c for c in num_cols if np.isfinite(tr_h[c].std()) and tr_h[c].std() > 1e-4]
    medians = tr_h[active].median().fillna(0.0)

    tr_x = np.nan_to_num(tr_h[active].fillna(medians).to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    pr_x = np.nan_to_num(pr_h[active].fillna(medians).to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    mean_s = tr_x.mean(axis=0, keepdims=True)
    std_s = tr_x.std(axis=0, keepdims=True)
    std_s = np.where(std_s < 1e-4, 1.0, std_s)
    tr_s = np.clip((tr_x - mean_s) / std_s, -8.0, 8.0)
    pr_s = np.clip((pr_x - mean_s) / std_s, -8.0, 8.0)

    cal_cut = max(int(0.85 * len(tr_s)), 1)
    tr_fit, tr_cal = tr_s[:cal_cut], tr_s[cal_cut:]

    # 1) Exact 95%-variance PCA NBM
    pca_mean, pca_V = _fit_pca_95_numpy(tr_fit)
    tr_cal_rec = (tr_cal - pca_mean) @ pca_V.T @ pca_V + pca_mean
    pr_rec = (pr_s - pca_mean) @ pca_V.T @ pca_V + pca_mean
    pca_tr_err = np.mean((tr_cal - tr_cal_rec) ** 2, axis=1)
    pca_pr_err = np.mean((pr_s - pr_rec) ** 2, axis=1)
    pca_z = _smooth_zscore(pca_tr_err, pca_pr_err, roll_h=24)

    # 2) Denoising Autoencoder NBM (trained strictly on Event 55 healthy tr_fit)
    ae_mse_fn = _train_denoising_ae_torch(tr_fit, seed=42, epochs=25)
    ae_tr_err = ae_mse_fn(tr_cal)
    ae_pr_err = ae_mse_fn(pr_s)
    ae_z = _smooth_zscore(ae_tr_err, ae_pr_err, roll_h=24)

    t0 = pr_h.index[0]
    t_rel_h = (pr_h.index - t0).total_seconds().to_numpy() / 3600.0
    event_start_h = float((event_start - t0).total_seconds() / 3600.0)
    event_end_h = float((event_end - t0).total_seconds() / 3600.0) if event_end is not None else None

    # Cleanly downsample to ~target_points while preserving exact onset, peaks, and endpoints
    n = len(t_rel_h)
    if n > target_points:
        step = max(1, n // target_points)
        keep_idx = set(range(0, n, step))
        keep_idx.add(0)
        keep_idx.add(n - 1)
        onset_idx = int(np.argmin(np.abs(t_rel_h - event_start_h)))
        for k in range(max(0, onset_idx - 2), min(n, onset_idx + 3)):
            keep_idx.add(k)
        keep_idx.add(int(np.argmax(pca_z)))
        keep_idx.add(int(np.argmax(ae_z)))
        idx = np.array(sorted(keep_idx), dtype=int)
    else:
        idx = np.arange(n, dtype=int)

    return {
        "farm": "Wind Farm C",
        "event_id": 55,
        "description": event_desc,
        "n_active_sensors": len(active),
        "pca_components_95pct": int(pca_V.shape[0]),
        "train_hours_healthy": int(len(tr_s)),
        "pred_hours_total": int(n),
        "exported_points": int(len(idx)),
        "pred_start_iso": t0.isoformat(),
        "event_start_iso": event_start.isoformat(),
        "event_start_h": round(event_start_h, 2),
        "event_end_h": round(event_end_h, 2) if event_end_h is not None else None,
        "t_h": [round(float(x), 1) for x in t_rel_h[idx]],
        "pca_z": [round(float(x), 2) for x in pca_z[idx]],
        "ae_z": [round(float(x), 2) for x in ae_z[idx]],
    }


def load_stage2_summary(stage2_dir: Path) -> list[dict]:
    sup = json.loads((stage2_dir / "metrics_care_all_farms_v3.json").read_text(encoding="utf-8"))
    nbm = json.loads((stage2_dir / "metrics_stage2b_nbm_all_farms.json").read_text(encoding="utf-8"))["farms"]
    farms_out = []
    for farm_name, env in [("Wind Farm A", "Onshore"), ("Wind Farm B", "Offshore"), ("Wind Farm C", "Offshore")]:
        s4 = sup[farm_name]["results"]["k4"]
        s1 = sup[farm_name]["results"]["k1"]
        nb = nbm[farm_name]
        farms_out.append(
            {
                "farm": farm_name,
                "short": farm_name.replace("Wind Farm ", "Farm "),
                "env": env,
                "sensors": int(nb["clean_avg_sensors"]),
                "events": int(nb["events_total"]),
                "faults": int(nb["events_fault"]),
                "normals": int(nb["events_normal"]),
                "pred_hours": int(nb["prediction_hours_total"]),
                "s2a_k4_event_auroc": round(float(s4["event_p90_risk_auroc"]), 4),
                "s2a_k4_win_auroc": round(float(s4["window_horizon_auroc"]), 4),
                "s2a_k1_win_auroc": round(float(s1["window_horizon_auroc"]), 4),
                "s2a_k4_c_index": round(float(s4["censored_c_index"]), 4),
                "s2b_pca_event_auroc": round(float(nb["pca_nbm"]["event_auroc"]), 4),
                "s2b_pca_win_auroc": round(float(nb["pca_nbm"]["window_auroc"]), 4),
                "s2b_pca_prefault_auroc": round(float(nb["pca_nbm"]["prefault_event_auroc"]), 4),
                "s2b_ae_event_auroc": round(float(nb["autoencoder_nbm"]["event_auroc"]), 4),
                "s2b_ae_win_auroc": round(float(nb["autoencoder_nbm"]["window_auroc"]), 4),
                "s2b_ae_prefault_auroc": round(float(nb["autoencoder_nbm"]["prefault_event_auroc"]), 4),
            }
        )
    return farms_out


def verify_default_policy(engines: list[dict], c_pm: float = 1500.0, c_unp: float = 15000.0, H: float = 30.0) -> dict:
    p_star = min(0.95, c_pm / c_unp)
    out = {}
    for model_key in ("k6", "k1"):
        tp = fp = fn = tn = 0
        for e in engines:
            a = np.asarray(e[model_key]["a"], dtype=np.float64)
            b = np.asarray(e[model_key]["b"], dtype=np.float64)
            s_h = float(np.mean(np.exp(-np.power(H / a, b))))
            p_fail = 1.0 - s_h
            flagged = p_fail >= p_star
            true_fail = e["rul"] <= H
            if flagged and true_fail:
                tp += 1
            elif flagged and not true_fail:
                fp += 1
            elif (not flagged) and true_fail:
                fn += 1
            else:
                tn += 1
        cost = (tp + fp) * c_pm + fn * c_unp
        rtf = (tp + fn) * c_unp
        savings_pct = (cost - rtf) / rtf * 100.0
        out[model_key] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "cost": int(cost),
            "rtf": int(rtf),
            "savings_pct": round(savings_pct, 1),
        }
    out["k6_vs_k1_savings"] = out["k1"]["cost"] - out["k6"]["cost"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Export compact JSON for PHM Fleet Cost & Survival Simulator.")
    parser.add_argument("--fd004-zip", type=Path, default=DEFAULT_FD004_ZIP)
    parser.add_argument("--stage2-dir", type=Path, default=DEFAULT_STAGE2_DIR)
    parser.add_argument("--care-zip", type=Path, default=DEFAULT_CARE_ZIP)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    engines, s1_meta = load_stage1_engines(args.fd004_zip)
    farms = load_stage2_summary(args.stage2_dir)
    event55 = extract_event55_trace(args.care_zip, target_points=200)

    payload = {
        "schema_version": "1.0",
        "stage1": {
            "meta": s1_meta,
            "presets": [
                {"u": 1, "label": "#1 Critical"},
                {"u": 23, "label": "#23 k=6 Save"},
                {"u": 77, "label": "#77 k=6 Save"},
                {"u": 2, "label": "#2 Borderline"},
                {"u": 5, "label": "#5 Healthy"},
            ],
            "engines": engines,
        },
        "stage2": {
            "source": "CARE to Compare v6 (Zenodo 15846963) · 95 Events",
            "farms": farms,
            "event55": event55,
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    args.out.write_bytes(raw)
    gz = gzip.compress(raw, compresslevel=9)

    # Sanity verification on the exact serialized payload
    reloaded = json.loads(args.out.read_text(encoding="utf-8"))
    check = verify_default_policy(reloaded["stage1"]["engines"])
    assert len(reloaded["stage1"]["engines"]) == 248
    assert check["k6"]["cost"] == 112500, f"Unexpected k6 cost: {check['k6']}"
    assert check["k6"]["tp"] == 53 and check["k6"]["fn"] == 0, f"Unexpected k6 TP/FN: {check['k6']}"
    assert check["k6"]["savings_pct"] == -85.8, f"Unexpected k6 savings: {check['k6']}"
    assert check["k6_vs_k1_savings"] == 30000, f"Unexpected k6 vs k1 edge: {check}"
    assert len(gz) < 50 * 1024, f"Gzipped JSON exceeds 50 KB budget: {len(gz)} bytes"

    print(f"Exported: {args.out}")
    print(f"Size    : {len(raw):,} B raw ({len(raw)/1024:.1f} KB) | {len(gz):,} B gzipped ({len(gz)/1024:.1f} KB)")
    print(f"Stage 1 : 248 engines verified | k6=${check['k6']['cost']:,} ({check['k6']['tp']} caught, {check['k6']['fn']} missed, {check['k6']['savings_pct']}% vs RTF) | k1=${check['k1']['cost']:,} ({check['k1']['tp']} caught, {check['k1']['fn']} missed) | k6 edge=+${check['k6_vs_k1_savings']:,}")
    print(f"Stage 2 : {len(farms)} farms | Event 55 trace: {event55['exported_points']} pts (from {event55['pred_hours_total']}h), onset={event55['event_start_h']}h, peak PCA={max(event55['pca_z']):.1f}σ, peak AE={max(event55['ae_z']):.1f}σ")


if __name__ == "__main__":
    main()
