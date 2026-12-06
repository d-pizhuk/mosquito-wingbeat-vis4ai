"""Phase II (AI-aided) Step 3 — Technique A: Layerwise representations & high-D KNN.

Computes on the cached 13,754-clip Anopheles Phase II dataset:
1. Efficient blockwise L2-normalized cosine k-NN (true An. gambiae neighbor share) across
   all 9 extracted stages:
     input_mel, stage1,
     stage2_pre_cbam, stage2_channel_gated, stage2_post_cbam,
     stage3_pre_cbam, stage3_channel_gated, stage3_post_cbam,
     stage4.
2. Three reference regimes:
   - Ordinary k-NN (k=15, self excluded, full 13,754 pool).
   - Session-excluded k-NN (k=15, self and same session_key excluded).
   - Class-balanced + session-excluded k-NN (MAIN comparison: exact 50/50 true species
     reference balance even after removing the query's session, averaged across R=10
     deterministic balanced draws; tested at k=15 primary plus k=5 and k=30 sensitivity).
3. Full flattened log-Mel spectrogram (128 x 163 = 20,864-D) input sensitivity check vs
   128-D time-averaged log-Mel on a deterministic balanced 2,000-clip cohort.
4. Subgroup and robustness checks with recording-session cluster bootstrap 95% CIs:
   - Full local-FP32 outcome groups (A->A, A->G, G->G, G->A, A->other, G->other).
   - Prediction-consistent subset (pred_agree == True).
   - Primary within-session frequency-matched pairs (A->G minus paired A->A).
   - Secondary cross-session frequency + SNR-matched pairs.
   - 550-900 Hz band-peak overlap zone and high harmonic-comb f0 (>=650 Hz) subgroup.
5. Deterministic 2D PCA and cosine-UMAP projections on the exact same 1,000 recordings
   (250 per main group: A->A, A->G, G->G, G->A) fitted separately per stage.

Saves per-clip KNN metrics & 2D projections to phase2/ai_aided/cache/ and tracked
quantitative summary to phase2/ai_aided/summaries/representations_knn_summary.json.

Run from repository root:
    .venv/bin/python -m phase2.ai_aided.analyze_representations
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import torch
import umap

from common.inference import load_model
from phase2.ai_aided.extract_internals import (
    ARABIENSIS_ID,
    CACHE_DIR,
    GAMBIAE_ID,
    load_verified_cache,
)
from phase2.ai_aided.pilot_verify import CHECKPOINT_PATH, SUMMARIES_DIR, WAVEFORMS_PATH

STAGE_KEYS = [
    "input_mel",
    "stage1",
    "stage2_pre_cbam",
    "stage2_channel_gated",
    "stage2_post_cbam",
    "stage3_pre_cbam",
    "stage3_channel_gated",
    "stage3_post_cbam",
    "stage4",
]


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x32 = np.ascontiguousarray(x, dtype=np.float32)
    norms = np.linalg.norm(x32, axis=1, keepdims=True)
    return x32 / np.maximum(norms, 1e-12)


def blockwise_cosine_knn_gambiae_share(
    queries_norm: np.ndarray,
    refs_norm: np.ndarray,
    ref_is_gambiae: np.ndarray,
    ks: tuple[int, ...] = (15,),
    query_to_ref_self: np.ndarray | None = None,
    query_sessions: np.ndarray | None = None,
    ref_sessions: np.ndarray | None = None,
    paired_counterpart_for_ref: np.ndarray | None = None,
    block_size: int = 1024,
) -> dict[int, np.ndarray]:
    """Compute fraction of true An. gambiae neighbors in top-k cosine neighbors.

    Uses blockwise float32 matrix multiplication and np.argpartition (no O(N^2) float64
    allocation and no full distance sort).

    When paired_counterpart_for_ref is provided (an integer array mapping each reference
    index j to a unique counterpart index in the opposite true class), excluding all
    reference clips in query_session ALSO excludes their opposite-class counterparts,
    preserving exact 50.0% / 50.0% true-species reference balance for every query clip.
    """
    n_q = queries_norm.shape[0]
    max_k = max(ks)
    out = {k: np.empty(n_q, dtype=np.float32) for k in ks}
    ref_g = ref_is_gambiae.astype(np.float32)

    # Pre-index session -> ref positions if session exclusion is enabled
    sess_to_refs: dict[str, np.ndarray] = {}
    if query_sessions is not None and ref_sessions is not None:
        df_s = pd.Series(np.arange(len(ref_sessions), dtype=np.int64), index=ref_sessions)
        for s_val, grp in df_s.groupby(level=0):
            idx_arr = grp.to_numpy(dtype=np.int64)
            if paired_counterpart_for_ref is not None:
                partners = paired_counterpart_for_ref[idx_arr]
                idx_arr = np.unique(np.concatenate([idx_arr, partners]))
            sess_to_refs[str(s_val)] = idx_arr

    for start in range(0, n_q, block_size):
        end = min(start + block_size, n_q)
        sims = queries_norm[start:end] @ refs_norm.T  # [B, N_ref] float32

        if query_to_ref_self is not None:
            for local_i, ref_i in enumerate(query_to_ref_self[start:end]):
                if ref_i >= 0:
                    sims[local_i, ref_i] = -np.inf

        if sess_to_refs:
            q_sess_block = query_sessions[start:end]
            for local_i, s_val in enumerate(q_sess_block):
                mask_idx = sess_to_refs.get(str(s_val))
                if mask_idx is not None:
                    sims[local_i, mask_idx] = -np.inf

        # Select top max_k via partial argpartition, then order only those max_k columns
        top_cand = np.argpartition(sims, -max_k, axis=1)[:, -max_k:]
        cand_sims = np.take_along_axis(sims, top_cand, axis=1)
        order = np.argsort(-cand_sims, axis=1)
        top_ordered = np.take_along_axis(top_cand, order, axis=1)

        for k in ks:
            out[k][start:end] = ref_g[top_ordered[:, :k]].mean(axis=1)

    return out


def build_balanced_reference_draws(
    df: pd.DataFrame,
    n_draws: int = 10,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Construct R deterministic 1-to-1 paired balanced reference pools (3,860 A + 3,860 G).

    In each draw, Gambiae clips are sampled across Gambiae sessions proportionally to
    session size so session structure is preserved, then randomly paired 1-to-1 with
    the 3,860 Arabiensis clips so excluding a query's session and its pairs keeps an
    exact 50/50 reference prior for every query.
    """
    arab_idx = np.where(df["true_class"].to_numpy() == ARABIENSIS_ID)[0]
    gamb_df = df.loc[df["true_class"] == GAMBIAE_ID]
    n_target = len(arab_idx)

    # Session-proportional quotas for Gambiae
    sess_counts = gamb_df.groupby("session_key").size().sort_index()
    desired = sess_counts.to_numpy() * n_target / len(gamb_df)
    quotas = np.minimum(sess_counts.to_numpy(), np.floor(desired).astype(int))
    rem = n_target - int(quotas.sum())
    if rem > 0:
        frac_order = np.argsort(-(desired - quotas))
        quotas[frac_order[:rem]] += 1
    assert int(quotas.sum()) == n_target

    sess_groups = {
        s: grp.index.to_numpy(dtype=np.int64)
        for s, grp in gamb_df.groupby("session_key")
    }
    sorted_sessions = list(sess_counts.index)

    draws = []
    for r in range(n_draws):
        rng = np.random.default_rng(seed + 100 * r)
        g_sampled = []
        for s_name, q in zip(sorted_sessions, quotas):
            if q > 0:
                chosen = rng.choice(sess_groups[s_name], size=int(q), replace=False)
                g_sampled.append(chosen)
        g_idx = np.sort(np.concatenate(g_sampled))
        assert len(g_idx) == n_target

        # Concatenate [arab_idx (0..N-1), g_idx (N..2N-1)] and assign random 1-to-1 counterpart
        ref_indices = np.concatenate([arab_idx, g_idx])
        perm = rng.permutation(n_target)
        inv_perm = np.empty_like(perm)
        inv_perm[perm] = np.arange(n_target)
        counterpart = np.empty(2 * n_target, dtype=np.int64)
        counterpart[:n_target] = n_target + perm
        counterpart[n_target:] = inv_perm
        draws.append((ref_indices, counterpart))
    return draws


def session_cluster_bootstrap_ci(
    values: np.ndarray,
    sessions: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Cluster bootstrap 95% CI by resampling unique recording sessions with replacement."""
    if len(values) == 0:
        return {"n": 0, "n_sessions": 0, "mean": None, "ci95_low": None, "ci95_high": None}
    s_series = pd.Series(values, index=sessions)
    sess_sums = s_series.groupby(level=0).sum().to_numpy(dtype=np.float64)
    sess_cnts = s_series.groupby(level=0).count().to_numpy(dtype=np.float64)
    n_sess = len(sess_sums)
    point_mean = float(values.mean())
    if n_sess < 2:
        return {
            "n": int(len(values)),
            "n_sessions": int(n_sess),
            "mean": round(point_mean, 5),
            "ci95_low": None,
            "ci95_high": None,
        }
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_sess, size=(n_boot, n_sess))
    boot_means = sess_sums[boot_idx].sum(axis=1) / np.maximum(sess_cnts[boot_idx].sum(axis=1), 1.0)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "n": int(len(values)),
        "n_sessions": int(n_sess),
        "mean": round(point_mean, 5),
        "ci95_low": round(float(lo), 5),
        "ci95_high": round(float(hi), 5),
    }


def run_full_spectrogram_input_sensitivity_check(
    df: pd.DataFrame,
    arrays: dict[str, np.ndarray],
    seed: int = 42,
) -> dict:
    """Compare 128-D time-averaged log-Mel vs full 128x163 (20,864-D) flattened log-Mel."""
    rng = np.random.default_rng(seed)
    # Deterministic balanced 2,000-clip sample: 500 A->A, 500 A->G, 500 G->G, 500 G->A
    groups = ["A->A", "A->G", "G->G", "G->A"]
    picked_indices = []
    for grp in groups:
        cand = np.where(df["local_outcome"].to_numpy() == grp)[0]
        n_pick = min(500, len(cand))
        picked_indices.append(np.sort(rng.choice(cand, size=n_pick, replace=False)))
    sub_idx = np.concatenate(picked_indices)
    sub_df = df.iloc[sub_idx].copy().reset_index(drop=True)

    # Compute exact frontend spectrograms [N_sub, 128, 163] -> flattened [N_sub, 20864]
    model, _, dev = load_model(CHECKPOINT_PATH, device="cpu")
    waveforms = np.load(WAVEFORMS_PATH, mmap_mode="r", allow_pickle=False)
    flat_specs = np.empty((len(sub_df), 128 * 163), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(sub_df), 128):
            end = min(start + 128, len(sub_df))
            rows = sub_df["row_idx"].iloc[start:end].to_numpy(dtype=np.int64)
            x = torch.from_numpy(np.array(waveforms[rows], dtype=np.float32, copy=True)).to(dev)
            spec = model.frontend.spectrogram(x).float().reshape(end - start, -1)
            flat_specs[start:end] = spec.cpu().numpy()

    # Balanced reference within sub_df (true A count == true G count == 1000)
    is_g = (sub_df["true_class"].to_numpy() == GAMBIAE_ID)
    sessions = sub_df["session_key"].to_numpy()
    self_idx = np.arange(len(sub_df), dtype=np.int64)

    mel_128_norm = l2_normalize(arrays["input_mel"][sub_idx])
    flat_norm = l2_normalize(flat_specs)

    knn_128 = blockwise_cosine_knn_gambiae_share(
        mel_128_norm, mel_128_norm, is_g, ks=(15,),
        query_to_ref_self=self_idx, query_sessions=sessions, ref_sessions=sessions,
    )[15]
    knn_flat = blockwise_cosine_knn_gambiae_share(
        flat_norm, flat_norm, is_g, ks=(15,),
        query_to_ref_self=self_idx, query_sessions=sessions, ref_sessions=sessions,
    )[15]

    comparison = {}
    for grp in groups:
        m = (sub_df["local_outcome"].to_numpy() == grp)
        comparison[grp] = {
            "n": int(m.sum()),
            "time_averaged_128d_gambiae_15nn": round(float(knn_128[m].mean()), 5),
            "full_flattened_20864d_gambiae_15nn": round(float(knn_flat[m].mean()), 5),
            "diff_full_minus_time_avg": round(float((knn_flat[m] - knn_128[m]).mean()), 5),
        }
    return {
        "n_balanced_subset": int(len(sub_df)),
        "note": (
            "Sensitivity check comparing 128-D time-averaged log-Mel against full 128x163 "
            "(20,864-D) flattened log-Mel under session-excluded cosine 15-NN on 1,000 true "
            "An. arabiensis (500 A->A, 500 A->G) and 1,000 true An. gambiae (500 G->G, 500 G->A)."
        ),
        "per_outcome_group": comparison,
    }


def compute_2d_projections_subset(
    df: pd.DataFrame,
    arrays: dict[str, np.ndarray],
    per_group: int = 250,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Fit separate PCA and cosine-UMAP projections on the exact same 1,000 recordings."""
    rng = np.random.default_rng(seed)
    groups = ["A->A", "A->G", "G->G", "G->A"]
    picks = []
    for grp in groups:
        cand = np.where(df["local_outcome"].to_numpy() == grp)[0]
        picks.append(np.sort(rng.choice(cand, size=min(per_group, len(cand)), replace=False)))
    sub_idx = np.concatenate(picks)

    proj_df = df.iloc[sub_idx][[
        "sample_id", "row_idx", "session_key", "true_class", "true_species",
        "local_predicted_class", "local_predicted_species", "local_correct",
        "local_outcome", "orig_outcome", "pred_agree", "local_confidence",
        "local_margin_g_minus_a", "band_peak_hz", "comb_f0_hz", "session_snr_db",
    ]].copy().reset_index(drop=True)

    proj_stages = ["input_mel", "stage1", "stage2_post_cbam", "stage3_post_cbam", "stage4"]
    pca_info = {}
    for st in proj_stages:
        x_norm = l2_normalize(arrays[st][sub_idx])
        pca = PCA(n_components=min(30, x_norm.shape[1]), random_state=seed)
        x_pca = pca.fit_transform(x_norm)
        proj_df[f"pca1_{st}"] = x_pca[:, 0].astype(np.float32)
        proj_df[f"pca2_{st}"] = x_pca[:, 1].astype(np.float32)
        pca_info[st] = {
            "pc1_var_explained": round(float(pca.explained_variance_ratio_[0]), 4),
            "pc2_var_explained": round(float(pca.explained_variance_ratio_[1]), 4),
            "top2_cum_var_explained": round(float(pca.explained_variance_ratio_[:2].sum()), 4),
        }

        reducer = umap.UMAP(
            n_neighbors=30,
            min_dist=0.15,
            metric="cosine",
            random_state=seed,
        )
        xy = reducer.fit_transform(x_norm)
        proj_df[f"umap1_{st}"] = xy[:, 0].astype(np.float32)
        proj_df[f"umap2_{st}"] = xy[:, 1].astype(np.float32)

    return proj_df, {
        "n_recordings": int(len(proj_df)),
        "per_group_counts": {g: int((proj_df["local_outcome"] == g).sum()) for g in groups},
        "stages_projected": proj_stages,
        "pca_variance_explained_on_l2_normalized": pca_info,
        "warning": (
            "Each PCA and UMAP projection is fitted separately per stage. Axis orientations, "
            "scales, and 2D Euclidean distances are not directly comparable across stages; "
            "quantitative conclusions rely on original high-dimensional k-NN metrics."
        ),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("1. Loading verified 13,754-clip Anopheles cache...")
    df, arrays, _ = load_verified_cache()
    n = len(df)
    is_gambiae = (df["true_class"].to_numpy() == GAMBIAE_ID)
    sessions = df["session_key"].to_numpy()
    self_indices = np.arange(n, dtype=np.int64)

    print("2. Preparing R=10 deterministic 1-to-1 balanced reference draws...")
    balanced_draws = build_balanced_reference_draws(df, n_draws=10, seed=42)

    knn_per_clip: dict[str, np.ndarray] = {}
    summary_by_stage = {}

    for st in STAGE_KEYS:
        st_t0 = time.perf_counter()
        x_norm = l2_normalize(arrays[st])

        # (a) Ordinary 15-NN (all 13,754, self excluded)
        ord_15 = blockwise_cosine_knn_gambiae_share(
            x_norm, x_norm, is_gambiae, ks=(15,), query_to_ref_self=self_indices
        )[15]

        # (b) Session-excluded 15-NN (all 13,754, self + same session excluded)
        sess_ex_15 = blockwise_cosine_knn_gambiae_share(
            x_norm, x_norm, is_gambiae, ks=(15,),
            query_to_ref_self=self_indices, query_sessions=sessions, ref_sessions=sessions,
        )[15]

        # (c) Class-balanced + session-excluded k-NN (k=5, 15, 30), averaged over R=10 draws
        bal_acc = {5: np.zeros(n, dtype=np.float64), 15: np.zeros(n, dtype=np.float64), 30: np.zeros(n, dtype=np.float64)}
        for ref_indices, counterpart in balanced_draws:
            refs_norm = x_norm[ref_indices]
            ref_g = is_gambiae[ref_indices]
            ref_sess = sessions[ref_indices]
            draw_res = blockwise_cosine_knn_gambiae_share(
                x_norm, refs_norm, ref_g, ks=(5, 15, 30),
                query_to_ref_self=None,  # self is in query_session and excluded via session mask!
                query_sessions=sessions,
                ref_sessions=ref_sess,
                paired_counterpart_for_ref=counterpart,
            )
            for k in (5, 15, 30):
                bal_acc[k] += draw_res[k] / len(balanced_draws)

        bal_5 = bal_acc[5].astype(np.float32)
        bal_15 = bal_acc[15].astype(np.float32)
        bal_30 = bal_acc[30].astype(np.float32)

        knn_per_clip[f"{st}_ord_k15"] = ord_15
        knn_per_clip[f"{st}_sessex_k15"] = sess_ex_15
        knn_per_clip[f"{st}_bal_sessex_k5"] = bal_5
        knn_per_clip[f"{st}_bal_sessex_k15"] = bal_15
        knn_per_clip[f"{st}_bal_sessex_k30"] = bal_30

        # Summarize across outcome groups & matched cohorts
        outcomes = ["A->A", "A->G", "G->G", "G->A", "A->other", "G->other"]
        stage_entry = {
            "ordinary_k15": {
                grp: round(float(ord_15[(df["local_outcome"] == grp).to_numpy()].mean()), 5)
                for grp in outcomes
            },
            "session_excluded_unbalanced_k15": {
                grp: round(float(sess_ex_15[(df["local_outcome"] == grp).to_numpy()].mean()), 5)
                for grp in outcomes
            },
            "balanced_session_excluded_k15_main": {
                grp: session_cluster_bootstrap_ci(
                    bal_15[(df["local_outcome"] == grp).to_numpy()],
                    sessions[(df["local_outcome"] == grp).to_numpy()],
                )
                for grp in outcomes
            },
            "balanced_session_excluded_k5_sensitivity": {
                grp: round(float(bal_5[(df["local_outcome"] == grp).to_numpy()].mean()), 5)
                for grp in outcomes
            },
            "balanced_session_excluded_k30_sensitivity": {
                grp: round(float(bal_30[(df["local_outcome"] == grp).to_numpy()].mean()), 5)
                for grp in outcomes
            },
            "prediction_consistent_subset_bal_sessex_k15": {
                grp: round(
                    float(bal_15[((df["local_outcome"] == grp) & df["pred_agree"]).to_numpy()].mean()), 5
                )
                for grp in outcomes
            },
        }

        # Within-session frequency-matched pairs (A->G minus paired A->A)
        ws_ag = df.loc[(df["within_session_pair_id"] >= 0) & (df["within_session_role"] == "A->G")].sort_values("within_session_pair_id")
        ws_aa = df.loc[(df["within_session_pair_id"] >= 0) & (df["within_session_role"] == "A->A")].sort_values("within_session_pair_id")
        ag_vals = bal_15[ws_ag.index.to_numpy()]
        aa_vals = bal_15[ws_aa.index.to_numpy()]
        pair_diffs = ag_vals - aa_vals
        pair_sess = ws_ag["session_key"].to_numpy()
        stage_entry["within_session_freq_matched_bal_sessex_k15"] = {
            "n_pairs": int(len(pair_diffs)),
            "A_to_A_mean": round(float(aa_vals.mean()), 5),
            "A_to_G_mean": round(float(ag_vals.mean()), 5),
            "paired_diff_AG_minus_AA": session_cluster_bootstrap_ci(pair_diffs, pair_sess),
        }

        # Cross-session frequency + SNR-matched pairs
        cs_ag = df.loc[(df["cross_session_pair_id"] >= 0) & (df["cross_session_role"] == "A->G")].sort_values("cross_session_pair_id")
        cs_aa = df.loc[(df["cross_session_pair_id"] >= 0) & (df["cross_session_role"] == "A->A")].sort_values("cross_session_pair_id")
        cs_ag_v = bal_15[cs_ag.index.to_numpy()]
        cs_aa_v = bal_15[cs_aa.index.to_numpy()]
        stage_entry["cross_session_freq_snr_matched_bal_sessex_k15"] = {
            "n_pairs": int(len(cs_ag)),
            "A_to_A_mean": round(float(cs_aa_v.mean()), 5),
            "A_to_G_mean": round(float(cs_ag_v.mean()), 5),
            "mean_diff_AG_minus_AA": round(float((cs_ag_v - cs_aa_v).mean()), 5),
        }

        # 550-900 Hz band_peak overlap zone & high comb_f0 (>=650 Hz) subgroup
        ov_mask = (df["band_peak_hz"] >= 550.0) & (df["band_peak_hz"] <= 900.0)
        hi_f0_mask = (df["comb_f0_hz"] >= 650.0)
        stage_entry["overlap_550_900hz_bal_sessex_k15"] = {
            grp: round(float(bal_15[(ov_mask & (df["local_outcome"] == grp)).to_numpy()].mean()), 5)
            for grp in ["A->A", "A->G", "G->G", "G->A"]
        }
        stage_entry["high_comb_f0_ge_650hz_bal_sessex_k15"] = {
            grp: round(float(bal_15[(hi_f0_mask & (df["local_outcome"] == grp)).to_numpy()].mean()), 5)
            for grp in ["A->A", "A->G", "G->G", "G->A"]
        }

        summary_by_stage[st] = stage_entry
        print(
            f"   Stage {st:<21s} ({time.perf_counter() - st_t0:.1f}s) | Bal-SessEx 15-NN Gambiae share: "
            f"A->A={stage_entry['balanced_session_excluded_k15_main']['A->A']['mean']:.3f}, "
            f"A->G={stage_entry['balanced_session_excluded_k15_main']['A->G']['mean']:.3f}, "
            f"G->G={stage_entry['balanced_session_excluded_k15_main']['G->G']['mean']:.3f}, "
            f"G->A={stage_entry['balanced_session_excluded_k15_main']['G->A']['mean']:.3f}",
            flush=True,
        )

    print("3. Running full 128x163 flattened log-Mel spectrogram input sensitivity check...")
    spec_sensitivity = run_full_spectrogram_input_sensitivity_check(df, arrays, seed=42)

    print("4. Fitting separate 2D PCA and cosine-UMAP projections on fixed 1,000-clip subset...")
    proj_df, proj_meta = compute_2d_projections_subset(df, arrays, per_group=250, seed=42)
    proj_df.to_csv(CACHE_DIR / "projections_subset1000.csv", index=False)

    np.savez_compressed(
        CACHE_DIR / "anopheles_knn_metrics.npz",
        sample_ids=df["sample_id"].to_numpy(dtype="<U24"),
        **knn_per_clip,
    )

    full_report = {
        "methodology_notes": {
            "similarity_metric": "Cosine similarity (L2-normalized pooled stage activations)",
            "ordinary_vs_session_excluded_effect": (
                "An. arabiensis (3,860) and An. gambiae (9,894) never share a recording session. "
                "In unbalanced k-NN, excluding same-session neighbors removes same-session "
                "within-species candidates, which mechanically increases the gambiae neighbor "
                "fraction for arabiensis queries and slightly reduces it for gambiae queries. "
                "Our primary metric pairs 1-to-1 class balancing with counterbalanced session "
                "exclusion across R=10 deterministic draws so every query faces an exact 50/50 "
                "true-species reference pool with zero same-session neighbors."
            ),
            "bootstrap_ci": "1,000-iteration cluster bootstrap resampling unique session_key clusters.",
        },
        "stages": summary_by_stage,
        "full_spectrogram_vs_time_averaged_input_sensitivity": spec_sensitivity,
        "projections_subset1000_metadata": proj_meta,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    out_json = SUMMARIES_DIR / "representations_knn_summary.json"
    out_json.write_text(json.dumps(full_report, indent=2))
    print(f"5. Saved tracked representation & k-NN summary to {out_json}")


if __name__ == "__main__":
    main()
