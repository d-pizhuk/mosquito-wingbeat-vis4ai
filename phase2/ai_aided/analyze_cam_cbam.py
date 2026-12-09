"""Phase II (AI-aided) Steps 4 & 5 — Techniques B & C:
Exact Stage-4 Contrastive CAM, Signed Stage-3 Contrastive Grad-CAM,
Full-Cohort CBAM Spatial/Channel Gate Analysis, and 7-Condition CBAM Gate Ablation.

Implements and verifies:
1. Mel-frequency and CNN stride/receptive-field coordinate geometry for the 128x163
   log-Mel spectrogram, 16x21 Stage-2 grid, 8x11 Stage-3 grid, and 4x6 Stage-4 grid.
2. Exact Stage-4 signed contrastive CAM (CAM_gambiae - CAM_arabiensis):
   - Raw signed spatial contributions vs L1-normalized signed and unsigned spatial
     allocation across full outcome groups, prediction-consistent recordings,
     primary within-session frequency-matched pairs, and cross-session pairs.
   - Deterministic selection of 4 representative exemplar recordings (no cherry-picking).
3. Signed Stage-3 contrastive Grad-CAM (8x11, gradient-enabled eval mode, no ReLU,
   verified batch-vs-single-sample gradient equivalence and zero hook leaks) on all
   within-session matched pairs, deterministic exemplars, and a balanced reference set.
4. Full 13,754-clip CBAM spatial and channel gate investigation:
   - Spatial saturation statistics, cell-wise mean/min maps (checking border/padding dips),
     and outcome-group comparisons on fixed [0, 1] scale.
   - Channel gate selectivity, between-recording variance, and pre-CBAM vs channel-gated
     vs post-CBAM representation shifts (without multiplying Stage-2/3 channels by
     Stage-4 classifier weights).
5. Temporary inference-time 7-condition CBAM gate ablation (no permanent weight edits,
   consistent spatial-gate recomputation when channel gates are replaced by ones),
   verified first on a 128-clip pilot and executed on a deterministic 2,000-clip
   outcome-stratified Anopheles cohort.

Saves cached exemplar/Grad-CAM/ablation arrays to phase2/ai_aided/cache/ and tracked
JSON summaries to phase2/ai_aided/summaries/cam_cbam_ablation_summary.json.

Run from repository root:
    .venv/bin/python -m phase2.ai_aided.analyze_cam_cbam
"""
from __future__ import annotations

import json
import time

import librosa
import numpy as np
import pandas as pd
import torch

from common.class_names import CLASS_NAMES
from common.inference import load_model
from phase2.ai_aided.analyze_representations import l2_normalize, session_cluster_bootstrap_ci
from phase2.ai_aided.extract_internals import (
    ARABIENSIS_ID,
    CACHE_DIR,
    GAMBIAE_ID,
    outcome_label,
    load_verified_cache,
)
from phase2.ai_aided.pilot_verify import CHECKPOINT_PATH, SUMMARIES_DIR, WAVEFORMS_PATH


def compute_mel_and_grid_geometry(audio_cfg: dict) -> dict:
    """Compute Slaney Mel center frequencies and nominal grid-cell intervals (with RF caveat)."""
    n_mels = int(audio_cfg["n_mels"])        # 128
    f_min = float(audio_cfg["f_min"])        # 0.0
    f_max = float(audio_cfg["f_max"])        # 4000.0
    sr = int(audio_cfg["sample_rate"])       # 8000
    hop = int(audio_cfg["hop_length"])       # 32
    dur = float(audio_cfg["duration_seconds"])  # 0.65
    n_frames = round(sr * dur) // hop + 1    # 163

    mel_centers_hz = librosa.mel_frequencies(n_mels=n_mels + 2, fmin=f_min, fmax=f_max, htk=False)[1:-1]
    frame_times_s = np.arange(n_frames, dtype=np.float64) * hop / sr

    def _describe_rows(n_rows: int, stride_mel: int) -> list[dict]:
        rows = []
        for r in range(n_rows):
            m_lo = r * stride_mel
            m_hi = min(n_mels - 1, (r + 1) * stride_mel - 1)
            m_center = min(n_mels - 1.0, r * stride_mel + (stride_mel - 1) / 2.0)
            hz_center = float(np.interp(m_center, np.arange(n_mels), mel_centers_hz))
            rows.append({
                "row_index": int(r),
                "nominal_mel_bin_span": [int(m_lo), int(m_hi)],
                "nominal_mel_center_hz_range": [
                    round(float(mel_centers_hz[m_lo]), 1),
                    round(float(mel_centers_hz[m_hi]), 1),
                ],
                "nominal_center_hz": round(hz_center, 1),
            })
        return rows

    def _describe_cols(n_cols: int, stride_frames: int) -> list[dict]:
        cols = []
        for c in range(n_cols):
            t_lo = c * stride_frames
            t_hi = min(n_frames - 1, (c + 1) * stride_frames - 1)
            cols.append({
                "col_index": int(c),
                "nominal_frame_span": [int(t_lo), int(t_hi)],
                "nominal_time_s_range": [
                    round(float(frame_times_s[t_lo]), 3),
                    round(float(frame_times_s[t_hi]), 3),
                ],
            })
        return cols

    return {
        "n_mels": n_mels,
        "n_frames": n_frames,
        "mel_scale": "Slaney (librosa htk=False: linear spacing below 1000 Hz, logarithmic above 1000 Hz)",
        "unpadded_signal_time_s_range": [round(100 / sr, 4), round(5100 / sr, 4)],
        "stage4_4x6_rows_mel_geometry": _describe_rows(4, 32),
        "stage4_4x6_cols_time_geometry": _describe_cols(6, 32),
        "stage3_8x11_rows_mel_geometry": _describe_rows(8, 16),
        "stage3_8x11_cols_time_geometry": _describe_cols(11, 16),
        "receptive_field_caveat": (
            "Nominal cell spans reflect downsampling strides (stride 16 at Stage 3, stride 32 at "
            "Stage 4) in Mel-bin and STFT-frame coordinates. Deep ResNet-50 convolutional "
            "receptive fields overlap across neighboring cells and are non-uniform in Hz due to "
            "the Mel scale; coarse cells must not be interpreted as isolated narrowband harmonics."
        ),
        "_mel_centers_hz": mel_centers_hz,
        "_frame_times_s": frame_times_s,
    }


def analyze_stage4_contrastive_cam(
    df: pd.DataFrame,
    arrays: dict[str, np.ndarray],
) -> dict:
    """Compare raw signed contrastive CAMs and L1-normalized spatial allocations."""
    contrast = arrays["contrast_cam_s4"].astype(np.float64)      # [N, 4, 6]
    cam_g = arrays["cam_gambiae_s4"].astype(np.float64)          # [N, 4, 6]
    cam_a = arrays["cam_arabiensis_s4"].astype(np.float64)       # [N, 4, 6]

    abs_sum = np.maximum(np.abs(contrast).sum(axis=(-2, -1), keepdims=True), 1e-12)
    signed_l1_norm = contrast / abs_sum                          # sums in |.| to 1.0 per clip
    unsigned_share = np.abs(contrast) / abs_sum                  # non-negative, sums to 1.0 per clip

    # Row-wise (4 Mel-band rows) signed and unsigned shares
    row_raw_signed = contrast.mean(axis=-1)                      # [N, 4] average over 6 time cols
    row_signed_norm = signed_l1_norm.sum(axis=-1)                # [N, 4] net signed L1 share per row
    row_unsigned_share = unsigned_share.sum(axis=-1)             # [N, 4] fraction of |CAM_g - CAM_a| in each row

    # Concentration metric: top-4 cell share of |CAM_g - CAM_a| out of 24 cells (uniform = 4/24 = 0.1667)
    flat_unsigned = unsigned_share.reshape(len(df), 24)
    top4_share = np.sort(flat_unsigned, axis=1)[:, -4:].sum(axis=1)
    positive_l1_share = np.maximum(signed_l1_norm, 0.0).sum(axis=(-2, -1))

    def _summarize_subset(mask: np.ndarray) -> dict:
        return {
            "n": int(mask.sum()),
            "mean_spatial_contrast_contribution": round(float(contrast[mask].mean()), 5),
            "mean_raw_4x6_map": np.round(contrast[mask].mean(axis=0), 5).tolist(),
            "mean_signed_l1_norm_4x6_map": np.round(signed_l1_norm[mask].mean(axis=0), 5).tolist(),
            "mean_unsigned_share_4x6_map": np.round(unsigned_share[mask].mean(axis=0), 5).tolist(),
            "row_mean_raw_signed": np.round(row_raw_signed[mask].mean(axis=0), 5).tolist(),
            "row_mean_signed_l1_share": np.round(row_signed_norm[mask].mean(axis=0), 5).tolist(),
            "row_mean_unsigned_activity_share": np.round(row_unsigned_share[mask].mean(axis=0), 5).tolist(),
            "mean_positive_gambiae_l1_fraction": round(float(positive_l1_share[mask].mean()), 5),
            "mean_top4_cell_concentration": round(float(top4_share[mask].mean()), 5),
        }

    outcomes = ["A->A", "A->G", "G->G", "G->A"]
    full_groups = {
        grp: _summarize_subset((df["local_outcome"] == grp).to_numpy())
        for grp in outcomes
    }
    consistent_groups = {
        grp: _summarize_subset(((df["local_outcome"] == grp) & df["pred_agree"]).to_numpy())
        for grp in outcomes
    }

    # Primary within-session frequency-matched pairs (A->G vs A->A)
    ws_ag = df.loc[(df["within_session_pair_id"] >= 0) & (df["within_session_role"] == "A->G")].sort_values("within_session_pair_id")
    ws_aa = df.loc[(df["within_session_pair_id"] >= 0) & (df["within_session_role"] == "A->A")].sort_values("within_session_pair_id")
    ag_idx = ws_ag.index.to_numpy()
    aa_idx = ws_aa.index.to_numpy()
    pair_sess = ws_ag["session_key"].to_numpy()

    matched_row_diffs = {}
    for r in range(4):
        matched_row_diffs[f"row_{r}_raw_signed_AG_minus_AA"] = session_cluster_bootstrap_ci(
            row_raw_signed[ag_idx, r] - row_raw_signed[aa_idx, r], pair_sess
        )
        matched_row_diffs[f"row_{r}_signed_l1_share_AG_minus_AA"] = session_cluster_bootstrap_ci(
            row_signed_norm[ag_idx, r] - row_signed_norm[aa_idx, r], pair_sess
        )
        matched_row_diffs[f"row_{r}_unsigned_share_AG_minus_AA"] = session_cluster_bootstrap_ci(
            row_unsigned_share[ag_idx, r] - row_unsigned_share[aa_idx, r], pair_sess
        )

    # Secondary cross-session frequency + SNR-matched check
    cs_ag = df.loc[(df["cross_session_pair_id"] >= 0) & (df["cross_session_role"] == "A->G")].sort_values("cross_session_pair_id")
    cs_aa = df.loc[(df["cross_session_pair_id"] >= 0) & (df["cross_session_role"] == "A->A")].sort_values("cross_session_pair_id")
    cs_ag_i = cs_ag.index.to_numpy()
    cs_aa_i = cs_aa.index.to_numpy()

    return {
        "full_outcome_groups": full_groups,
        "prediction_consistent_outcome_groups": consistent_groups,
        "primary_within_session_freq_matched": {
            "n_pairs": int(len(ag_idx)),
            "A_to_A": _summarize_subset(df.index.isin(aa_idx)),
            "A_to_G": _summarize_subset(df.index.isin(ag_idx)),
            "paired_diff_raw_4x6_AG_minus_AA": np.round(
                (contrast[ag_idx] - contrast[aa_idx]).mean(axis=0), 5
            ).tolist(),
            "paired_diff_signed_l1_4x6_AG_minus_AA": np.round(
                (signed_l1_norm[ag_idx] - signed_l1_norm[aa_idx]).mean(axis=0), 5
            ).tolist(),
            "paired_diff_unsigned_share_4x6_AG_minus_AA": np.round(
                (unsigned_share[ag_idx] - unsigned_share[aa_idx]).mean(axis=0), 5
            ).tolist(),
            "paired_top4_concentration_AG_minus_AA": session_cluster_bootstrap_ci(
                top4_share[ag_idx] - top4_share[aa_idx], pair_sess
            ),
            "row_level_bootstrap_comparisons": matched_row_diffs,
            "individual_class_cam_row_unsigned_share": {
                "A_to_A_cam_arabiensis_rows": np.round(
                    (np.abs(cam_a[aa_idx]) / np.maximum(np.abs(cam_a[aa_idx]).sum((-2, -1), keepdims=True), 1e-12)).sum(-1).mean(0), 5
                ).tolist(),
                "A_to_G_cam_arabiensis_rows": np.round(
                    (np.abs(cam_a[ag_idx]) / np.maximum(np.abs(cam_a[ag_idx]).sum((-2, -1), keepdims=True), 1e-12)).sum(-1).mean(0), 5
                ).tolist(),
                "A_to_A_cam_gambiae_rows": np.round(
                    (np.abs(cam_g[aa_idx]) / np.maximum(np.abs(cam_g[aa_idx]).sum((-2, -1), keepdims=True), 1e-12)).sum(-1).mean(0), 5
                ).tolist(),
                "A_to_G_cam_gambiae_rows": np.round(
                    (np.abs(cam_g[ag_idx]) / np.maximum(np.abs(cam_g[ag_idx]).sum((-2, -1), keepdims=True), 1e-12)).sum(-1).mean(0), 5
                ).tolist(),
            },
        },
        "secondary_cross_session_freq_snr_matched": {
            "n_pairs": int(len(cs_ag_i)),
            "row_raw_signed_AG_minus_AA": np.round(
                (row_raw_signed[cs_ag_i] - row_raw_signed[cs_aa_i]).mean(axis=0), 5
            ).tolist(),
            "row_unsigned_share_AG_minus_AA": np.round(
                (row_unsigned_share[cs_ag_i] - row_unsigned_share[cs_aa_i]).mean(axis=0), 5
            ).tolist(),
        },
    }


def select_deterministic_exemplars(df: pd.DataFrame) -> list[dict]:
    """Select 4 representative recordings strictly by deterministic statistical rule."""
    ws_ag = df.loc[(df["within_session_pair_id"] >= 0) & (df["within_session_role"] == "A->G")].sort_values("within_session_pair_id")
    ws_aa = df.loc[(df["within_session_pair_id"] >= 0) & (df["within_session_role"] == "A->A")].sort_values("within_session_pair_id")

    pairs_df = pd.DataFrame({
        "pair_id": ws_aa["within_session_pair_id"].to_numpy(),
        "aa_idx": ws_aa.index.to_numpy(),
        "ag_idx": ws_ag.index.to_numpy(),
        "aa_margin": ws_aa["local_margin_g_minus_a"].to_numpy(),
        "ag_margin": ws_ag["local_margin_g_minus_a"].to_numpy(),
        "aa_freq": ws_aa["band_peak_hz"].to_numpy(),
        "ag_freq": ws_ag["band_peak_hz"].to_numpy(),
        "both_agree": ws_aa["pred_agree"].to_numpy() & ws_ag["pred_agree"].to_numpy(),
    })
    # Filter to prediction-consistent pairs in the main 650-850 Hz Anopheles overlap zone
    elig = pairs_df.loc[
        pairs_df["both_agree"]
        & (pairs_df["aa_freq"] >= 650.0) & (pairs_df["aa_freq"] <= 850.0)
        & (pairs_df["ag_freq"] >= 650.0) & (pairs_df["ag_freq"] <= 850.0)
    ].copy()
    if elig.empty:
        elig = pairs_df.loc[pairs_df["both_agree"]].copy()

    med_aa_margin = float(elig["aa_margin"].median())
    med_ag_margin = float(elig["ag_margin"].median())
    elig["dist_to_medians"] = np.abs(elig["aa_margin"] - med_aa_margin) + np.abs(elig["ag_margin"] - med_ag_margin)
    chosen_pair = elig.sort_values(["dist_to_medians", "pair_id"]).iloc[0]

    idx_aa = int(chosen_pair["aa_idx"])
    idx_ag = int(chosen_pair["ag_idx"])
    ref_freq = float(df.loc[idx_ag, "band_peak_hz"])

    # High-confidence (>= 0.90) A->G recording near the same frequency
    hi_ag = df.loc[
        (df["local_outcome"] == "A->G")
        & df["pred_agree"]
        & (df["local_confidence"] >= 0.90)
        & (np.abs(df["band_peak_hz"] - ref_freq) <= 35.0)
        & (df.index != idx_ag)
    ].copy()
    if hi_ag.empty:
        hi_ag = df.loc[(df["local_outcome"] == "A->G") & df["pred_agree"] & (df["local_confidence"] >= 0.90)].copy()
    med_hi_conf = float(hi_ag["local_confidence"].median())
    hi_ag["dist"] = np.abs(hi_ag["local_confidence"] - med_hi_conf)
    idx_hi_ag = int(hi_ag.sort_values(["dist", "sample_id"]).index[0])

    # Representative correctly classified An. gambiae (G->G) near the same frequency
    gg_cand = df.loc[
        (df["local_outcome"] == "G->G")
        & df["pred_agree"]
        & (np.abs(df["band_peak_hz"] - ref_freq) <= 15.0)
    ].copy()
    med_gg_margin = float(gg_cand["local_margin_g_minus_a"].median())
    gg_cand["dist"] = np.abs(gg_cand["local_margin_g_minus_a"] - med_gg_margin)
    idx_gg = int(gg_cand.sort_values(["dist", "sample_id"]).index[0])

    specs = [
        ("typical_correct_AA", "Typical correct An. arabiensis (A->A)", idx_aa),
        ("matched_error_AG", "Same-session frequency-matched error (A->G)", idx_ag),
        ("high_conf_error_AG", "High-confidence (>=0.90) error (A->G)", idx_hi_ag),
        ("typical_correct_GG", "Comparable-frequency correct An. gambiae (G->G)", idx_gg),
    ]
    out = []
    for key, label, ix in specs:
        r = df.loc[ix]
        out.append({
            "exemplar_key": key,
            "label": label,
            "anopheles_df_index": ix,
            "sample_id": str(r["sample_id"]),
            "row_idx": int(r["row_idx"]),
            "session_key": str(r["session_key"]),
            "true_species": str(r["true_species"]),
            "local_predicted_species": str(r["local_predicted_species"]),
            "local_outcome": str(r["local_outcome"]),
            "local_confidence": round(float(r["local_confidence"]), 4),
            "local_margin_g_minus_a": round(float(r["local_margin_g_minus_a"]), 4),
            "band_peak_hz": round(float(r["band_peak_hz"]), 2),
            "comb_f0_hz": round(float(r["comb_f0_hz"]), 2),
            "session_snr_db": round(float(r["session_snr_db"]), 2),
        })
    return out


def compute_stage3_signed_gradcam_cohort(
    model: torch.nn.Module,
    device: torch.device,
    df: pd.DataFrame,
    waveforms: np.ndarray,
    exemplars: list[dict],
    batch_size: int = 32,
    seed: int = 42,
) -> tuple[dict, dict]:
    """Compute signed Stage-3 contrastive Grad-CAM (8x11, no ReLU) on matched + reference clips."""
    model.eval()
    rng = np.random.default_rng(seed)

    ws_indices = df.index[df["within_session_pair_id"] >= 0].to_numpy(dtype=np.int64)
    gg_ov = df.index[(df["local_outcome"] == "G->G") & (df["band_peak_hz"] >= 550) & (df["band_peak_hz"] <= 900)].to_numpy()
    ga_ov = df.index[(df["local_outcome"] == "G->A") & (df["band_peak_hz"] >= 550) & (df["band_peak_hz"] <= 900)].to_numpy()
    gg_pick = rng.choice(gg_ov, size=min(200, len(gg_ov)), replace=False)
    ga_pick = rng.choice(ga_ov, size=min(200, len(ga_ov)), replace=False)
    ex_indices = np.array([e["anopheles_df_index"] for e in exemplars], dtype=np.int64)

    target_indices = np.unique(np.concatenate([ws_indices, gg_pick, ga_pick, ex_indices]))
    sub_df = df.loc[target_indices].copy()

    captured: dict[str, torch.Tensor] = {}

    def _hook(module, inputs, output):
        captured["s3"] = output[0] if isinstance(output, tuple) else output

    handle = model.attention["3"].register_forward_hook(_hook)
    gradcams = np.empty((len(sub_df), 8, 11), dtype=np.float32)
    exemplar_specs: dict[str, np.ndarray] = {}
    batch_vs_single_max_diff = 0.0

    try:
        # First verify batch-vs-single-sample Grad-CAM equivalence on 4 clips (eval BN invariance)
        test_rows = sub_df["row_idx"].iloc[:4].to_numpy(dtype=np.int64)
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            x4 = torch.from_numpy(np.array(waveforms[test_rows], dtype=np.float32, copy=True)).to(device)
            logits4 = model(x4)
            act4 = captured["s3"]
            assert act4.requires_grad, "Captured Stage-3 tensor is disconnected from autograd graph!"
            margin4 = (logits4[:, GAMBIAE_ID] - logits4[:, ARABIENSIS_ID]).sum()
            grad4 = torch.autograd.grad(margin4, act4)[0]
            w4 = grad4.mean(dim=(-2, -1), keepdim=True)
            gcam4 = (w4 * act4).sum(dim=1).detach().cpu().numpy()

            single_gcams = []
            for k in range(4):
                model.zero_grad(set_to_none=True)
                x1 = x4[k:k + 1].detach().clone()
                logits1 = model(x1)
                act1 = captured["s3"]
                m1 = (logits1[0, GAMBIAE_ID] - logits1[0, ARABIENSIS_ID])
                g1 = torch.autograd.grad(m1, act1)[0]
                w1 = g1.mean(dim=(-2, -1), keepdim=True)
                single_gcams.append((w1 * act1).sum(dim=1).detach().cpu().numpy()[0])
            single_arr = np.stack(single_gcams, axis=0)
            batch_vs_single_max_diff = float(np.max(np.abs(gcam4 - single_arr)))
            assert batch_vs_single_max_diff < 1e-4, f"Batched Grad-CAM mismatch: {batch_vs_single_max_diff}"

        # Now compute across target_indices
        for start in range(0, len(sub_df), batch_size):
            end = min(start + batch_size, len(sub_df))
            rows = sub_df["row_idx"].iloc[start:end].to_numpy(dtype=np.int64)
            with torch.enable_grad():
                model.zero_grad(set_to_none=True)
                xb = torch.from_numpy(np.array(waveforms[rows], dtype=np.float32, copy=True)).to(device)
                logits_b = model(xb)
                act_b = captured["s3"]
                margin_b = (logits_b[:, GAMBIAE_ID] - logits_b[:, ARABIENSIS_ID]).sum()
                grad_b = torch.autograd.grad(margin_b, act_b)[0]
                alpha_b = grad_b.mean(dim=(-2, -1), keepdim=True)
                gcam_b = (alpha_b * act_b).sum(dim=1).detach().cpu().numpy()
                gradcams[start:end] = gcam_b

        # Also extract exact log-Mel spectrograms for the 4 deterministic exemplars
        with torch.inference_mode():
            ex_rows = np.array([e["row_idx"] for e in exemplars], dtype=np.int64)
            x_ex = torch.from_numpy(np.array(waveforms[ex_rows], dtype=np.float32, copy=True)).to(device)
            mel_ex = model.frontend.spectrogram(x_ex).float().cpu().numpy()
            for i, e in enumerate(exemplars):
                exemplar_specs[f"mel_{e['exemplar_key']}"] = mel_ex[i]
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    leftover = sum(len(m._forward_hooks) for m in model.modules())
    assert leftover == 0, f"Hook leak after Stage-3 Grad-CAM: {leftover}"
    assert np.isfinite(gradcams).all(), "Non-finite values in Stage-3 signed Grad-CAM!"

    idx_to_pos = {int(ix): pos for pos, ix in enumerate(target_indices)}
    ws_ag = df.loc[(df["within_session_pair_id"] >= 0) & (df["within_session_role"] == "A->G")].sort_values("within_session_pair_id")
    ws_aa = df.loc[(df["within_session_pair_id"] >= 0) & (df["within_session_role"] == "A->A")].sort_values("within_session_pair_id")
    pos_ag = np.array([idx_to_pos[int(i)] for i in ws_ag.index], dtype=np.int64)
    pos_aa = np.array([idx_to_pos[int(i)] for i in ws_aa.index], dtype=np.int64)

    gcam_ag = gradcams[pos_ag].astype(np.float64)
    gcam_aa = gradcams[pos_aa].astype(np.float64)
    norm_ag = np.abs(gcam_ag) / np.maximum(np.abs(gcam_ag).sum(axis=(-2, -1), keepdims=True), 1e-12)
    norm_aa = np.abs(gcam_aa) / np.maximum(np.abs(gcam_aa).sum(axis=(-2, -1), keepdims=True), 1e-12)

    gradcam_summary = {
        "n_clips_evaluated": int(len(sub_df)),
        "batch_vs_single_sample_max_abs_diff": batch_vs_single_max_diff,
        "leftover_forward_hooks": leftover,
        "within_session_matched_8x11": {
            "n_pairs": int(len(pos_ag)),
            "A_to_A_mean_raw_8x11": np.round(gcam_aa.mean(axis=0), 5).tolist(),
            "A_to_G_mean_raw_8x11": np.round(gcam_ag.mean(axis=0), 5).tolist(),
            "paired_diff_raw_8x11_AG_minus_AA": np.round((gcam_ag - gcam_aa).mean(axis=0), 5).tolist(),
            "A_to_A_row_unsigned_share_8rows": np.round(norm_aa.sum(axis=-1).mean(axis=0), 5).tolist(),
            "A_to_G_row_unsigned_share_8rows": np.round(norm_ag.sum(axis=-1).mean(axis=0), 5).tolist(),
            "paired_diff_row_unsigned_share_8rows_AG_minus_AA": np.round(
                (norm_ag.sum(axis=-1) - norm_aa.sum(axis=-1)).mean(axis=0), 5
            ).tolist(),
        },
        "note": (
            "Signed Stage-3 contrastive Grad-CAM weights 8x11 post-CBAM activations by spatially "
            "averaged gradients of (z_gambiae - z_arabiensis) without ReLU clipping. It is a "
            "first-order gradient approximation at higher spatial resolution, complementary to "
            "Stage-4's exact linear readout decomposition."
        ),
    }
    cache_payload = {
        "gradcam_sample_ids": sub_df["sample_id"].to_numpy(dtype="<U24"),
        "gradcam_anopheles_indices": target_indices,
        "signed_gradcam_s3": gradcams,
        **exemplar_specs,
    }
    return gradcam_summary, cache_payload


def analyze_full_cohort_cbam(
    df: pd.DataFrame,
    arrays: dict[str, np.ndarray],
) -> dict:
    """Full 13,754-clip CBAM spatial and channel gate analysis."""
    s2_sp = arrays["stage2_spatial"].astype(np.float64)    # [N, 16, 21]
    s3_sp = arrays["stage3_spatial"].astype(np.float64)    # [N, 8, 11]
    s2_ch = arrays["stage2_channel"].astype(np.float64)    # [N, 512]
    s3_ch = arrays["stage3_channel"].astype(np.float64)    # [N, 1024]

    def _gate_stats(arr: np.ndarray) -> dict:
        return {
            "min": round(float(arr.min()), 6),
            "p01": round(float(np.percentile(arr, 1)), 6),
            "p05": round(float(np.percentile(arr, 5)), 6),
            "p10": round(float(np.percentile(arr, 10)), 6),
            "p25": round(float(np.percentile(arr, 25)), 6),
            "median": round(float(np.median(arr)), 6),
            "p75": round(float(np.percentile(arr, 75)), 6),
            "p90": round(float(np.percentile(arr, 90)), 6),
            "max": round(float(arr.max()), 6),
            "mean": round(float(arr.mean()), 6),
            "std": round(float(arr.std()), 6),
            "frac_ge_0_999": round(float((arr >= 0.999).mean()), 6),
            "frac_ge_0_99": round(float((arr >= 0.99).mean()), 6),
            "frac_le_0_01": round(float((arr <= 0.01).mean()), 6),
            "frac_le_0_001": round(float((arr <= 0.001).mean()), 6),
        }

    # Pre-CBAM vs channel-gated vs complete-CBAM pooled representation similarity
    for st_num in (2, 3):
        pre = l2_normalize(arrays[f"stage{st_num}_pre_cbam"])
        chg = l2_normalize(arrays[f"stage{st_num}_channel_gated"])
        post = l2_normalize(arrays[f"stage{st_num}_post_cbam"])
        if st_num == 2:
            cos_pre_chg_s2 = float((pre * chg).sum(axis=1).mean())
            cos_chg_post_s2 = float((chg * post).sum(axis=1).mean())
            cos_pre_post_s2 = float((pre * post).sum(axis=1).mean())
        else:
            cos_pre_chg_s3 = float((pre * chg).sum(axis=1).mean())
            cos_chg_post_s3 = float((chg * post).sum(axis=1).mean())
            cos_pre_post_s3 = float((pre * post).sum(axis=1).mean())

    # Between-recording variation per channel
    s2_ch_between_std = s2_ch.std(axis=0)  # [512]
    s3_ch_between_std = s3_ch.std(axis=0)  # [1024]

    # Spatial cell-by-cell mean and 1st-percentile maps across 13,754 clips
    # (checks whether low values occur only at specific padded borders/corners)
    s2_cell_mean = s2_sp.mean(axis=0)
    s2_cell_p01 = np.percentile(s2_sp, 1, axis=0)
    s2_cell_min = s2_sp.min(axis=0)
    s3_cell_mean = s3_sp.mean(axis=0)
    s3_cell_min = s3_sp.min(axis=0)

    # Compare spatial & channel gates across matched A->A vs A->G and full groups
    ws_ag_idx = df.loc[(df["within_session_pair_id"] >= 0) & (df["within_session_role"] == "A->G")].sort_values("within_session_pair_id").index.to_numpy()
    ws_aa_idx = df.loc[(df["within_session_pair_id"] >= 0) & (df["within_session_role"] == "A->A")].sort_values("within_session_pair_id").index.to_numpy()

    s3_ch_diff_matched = s3_ch[ws_ag_idx].mean(axis=0) - s3_ch[ws_aa_idx].mean(axis=0)
    s2_ch_diff_matched = s2_ch[ws_ag_idx].mean(axis=0) - s2_ch[ws_aa_idx].mean(axis=0)

    # Channel-gated pooled activation summary difference on matched pairs (not final classifier contribution!)
    s3_cg_act = arrays["stage3_channel_gated"].astype(np.float64)
    s3_cg_diff_matched = s3_cg_act[ws_ag_idx].mean(axis=0) - s3_cg_act[ws_aa_idx].mean(axis=0)

    outcomes = ["A->A", "A->G", "G->G", "G->A"]
    per_outcome = {}
    for grp in outcomes:
        m = (df["local_outcome"] == grp).to_numpy()
        per_outcome[grp] = {
            "n": int(m.sum()),
            "stage2_spatial_mean": round(float(s2_sp[m].mean()), 6),
            "stage2_spatial_frac_ge_0_999": round(float((s2_sp[m] >= 0.999).mean()), 6),
            "stage3_spatial_mean": round(float(s3_sp[m].mean()), 6),
            "stage3_spatial_frac_ge_0_999": round(float((s3_sp[m] >= 0.999).mean()), 6),
            "stage2_channel_median": round(float(np.median(s2_ch[m])), 6),
            "stage2_channel_frac_le_0_001": round(float((s2_ch[m] <= 0.001).mean()), 6),
            "stage3_channel_median": round(float(np.median(s3_ch[m])), 6),
            "stage3_channel_frac_le_0_001": round(float((s3_ch[m] <= 0.001).mean()), 6),
        }

    return {
        "n_anopheles_total": int(len(df)),
        "overall_gate_distributions": {
            "stage2_spatial_16x21": _gate_stats(s2_sp),
            "stage3_spatial_8x11": _gate_stats(s3_sp),
            "stage2_channel_512": _gate_stats(s2_ch),
            "stage3_channel_1024": _gate_stats(s3_ch),
        },
        "per_outcome_group": per_outcome,
        "spatial_where_are_nonunit_values": {
            "stage2_16x21_cell_mean_min_and_max": [
                round(float(s2_cell_mean.min()), 6),
                round(float(s2_cell_mean.max()), 6),
            ],
            "stage2_min_cell_coords_row_col": [
                int(x) for x in np.unravel_index(int(np.argmin(s2_cell_mean)), s2_cell_mean.shape)
            ],
            "stage2_16x21_cell_mean_map": np.round(s2_cell_mean, 5).tolist(),
            "stage2_16x21_cell_p01_map": np.round(s2_cell_p01, 5).tolist(),
            "stage2_16x21_cell_global_min_map": np.round(s2_cell_min, 5).tolist(),
            "stage3_8x11_cell_mean_map": np.round(s3_cell_mean, 5).tolist(),
            "stage3_8x11_cell_global_min_map": np.round(s3_cell_min, 5).tolist(),
            "matched_max_abs_cell_diff_stage2_spatial_AG_minus_AA": round(
                float(np.max(np.abs(s2_sp[ws_ag_idx].mean(0) - s2_sp[ws_aa_idx].mean(0)))), 6
            ),
            "matched_max_abs_cell_diff_stage3_spatial_AG_minus_AA": round(
                float(np.max(np.abs(s3_sp[ws_ag_idx].mean(0) - s3_sp[ws_aa_idx].mean(0)))), 6
            ),
        },
        "channel_between_recording_variation": {
            "stage2_512_channel_std_median": round(float(np.median(s2_ch_between_std)), 5),
            "stage2_512_channel_std_p90": round(float(np.percentile(s2_ch_between_std, 90)), 5),
            "stage2_512_channel_std_max": round(float(s2_ch_between_std.max()), 5),
            "stage2_channels_always_off_le_0_01_all_clips": int((s2_ch.max(axis=0) <= 0.01).sum()),
            "stage2_channels_always_on_ge_0_99_all_clips": int((s2_ch.min(axis=0) >= 0.99).sum()),
            "stage3_1024_channel_std_median": round(float(np.median(s3_ch_between_std)), 5),
            "stage3_1024_channel_std_p90": round(float(np.percentile(s3_ch_between_std, 90)), 5),
            "stage3_1024_channel_std_max": round(float(s3_ch_between_std.max()), 5),
            "stage3_channels_always_off_le_0_01_all_clips": int((s3_ch.max(axis=0) <= 0.01).sum()),
            "stage3_channels_always_on_ge_0_99_all_clips": int((s3_ch.min(axis=0) >= 0.99).sum()),
            "matched_AG_minus_AA_max_abs_raw_channel_gate_diff_s2": round(float(np.max(np.abs(s2_ch_diff_matched))), 5),
            "matched_AG_minus_AA_max_abs_raw_channel_gate_diff_s3": round(float(np.max(np.abs(s3_ch_diff_matched))), 5),
            "matched_AG_minus_AA_top5_s3_channels_by_abs_gate_diff": [
                {"channel": int(c), "gate_diff_AG_minus_AA": round(float(s3_ch_diff_matched[c]), 5)}
                for c in np.argsort(-np.abs(s3_ch_diff_matched))[:5]
            ],
            "matched_AG_minus_AA_max_abs_s3_channel_gated_activation_diff": round(
                float(np.max(np.abs(s3_cg_diff_matched))), 5
            ),
        },
        "pre_vs_channel_gated_vs_post_cbam_cosine_similarity": {
            "stage2_cos_pre_vs_channel_gated": round(cos_pre_chg_s2, 6),
            "stage2_cos_channel_gated_vs_post_cbam": round(cos_chg_post_s2, 8),
            "stage2_cos_pre_vs_post_cbam": round(cos_pre_post_s2, 6),
            "stage3_cos_pre_vs_channel_gated": round(cos_pre_chg_s3, 6),
            "stage3_cos_channel_gated_vs_post_cbam": round(cos_chg_post_s3, 8),
            "stage3_cos_pre_vs_post_cbam": round(cos_pre_post_s3, 6),
            "interpretation": (
                "Cosine similarity between channel-gated and complete post-CBAM pooled vectors is "
                "near 1.000000 because spatial gates are nearly uniform (~1.0), whereas channel "
                "gating substantially rotates pre-CBAM pooled representations."
            ),
        },
    }


def forward_with_temporary_cbam_intervention(
    model: torch.nn.Module,
    waveform: torch.Tensor,
    *,
    s2_channel_ones: bool = False,
    s2_spatial_ones: bool = False,
    s3_channel_ones: bool = False,
    s3_spatial_ones: bool = False,
) -> torch.Tensor:
    """Temporary inference-time forward pass with selected CBAM gates replaced by ones.

    Never mutates model parameters or buffers. When a channel gate is replaced by ones,
    `attended = features * 1 = features`, and the subsequent spatial gate is recomputed
    consistently from `attended` (unless that stage's spatial gate is also set to ones).
    """
    image = model.frontend(waveform, augment=False)
    x = image.contiguous(memory_format=torch.channels_last) if image.is_cuda else image
    x = model.backbone.maxpool(model.backbone.relu(model.backbone.bn1(model.backbone.conv1(x))))

    stage_flags = {
        2: (s2_channel_ones, s2_spatial_ones),
        3: (s3_channel_ones, s3_spatial_ones),
    }
    for stage in range(1, 5):
        x = getattr(model.backbone, f"layer{stage}")(x)
        if str(stage) in model.attention:
            cbam = model.attention[str(stage)]
            ch_ones, sp_ones = stage_flags[stage]
            if ch_ones:
                attended = x
            else:
                mean = x.mean(dim=(-2, -1), keepdim=True)
                maximum = x.amax(dim=(-2, -1), keepdim=True)
                channel = torch.sigmoid(cbam.channel_mlp(mean) + cbam.channel_mlp(maximum))
                attended = x * channel

            if sp_ones:
                x = attended
            else:
                spatial_input = torch.cat(
                    (attended.mean(dim=1, keepdim=True), attended.amax(dim=1, keepdim=True)),
                    dim=1,
                )
                spatial = torch.sigmoid(cbam.spatial_conv(spatial_input))
                x = attended * spatial

    return model.classifier(torch.flatten(model.backbone.avgpool(x), 1))


def run_cbam_gate_ablation_experiment(
    model: torch.nn.Module,
    device: torch.device,
    df: pd.DataFrame,
    arrays: dict[str, np.ndarray],
    waveforms: np.ndarray,
    n_cohort: int = 2000,
    batch_size: int = 64,
    seed: int = 42,
) -> dict:
    """Run all 7 temporary CBAM gate-ablation conditions on a stratified 2,000-clip cohort."""
    model.eval()
    rng = np.random.default_rng(seed)

    # Outcome-proportional stratified sample of n_cohort recordings across all 6 local outcomes
    outcomes = ["A->A", "A->G", "A->other", "G->G", "G->A", "G->other"]
    counts = np.array([(df["local_outcome"] == g).sum() for g in outcomes], dtype=np.float64)
    desired = counts * n_cohort / len(df)
    quotas = np.maximum(1, np.floor(desired).astype(int))
    while quotas.sum() > n_cohort:
        elig = np.where(quotas > 1)[0]
        quotas[elig[np.argmax(quotas[elig] - desired[elig])]] -= 1
    while quotas.sum() < n_cohort:
        quotas[int(np.argmax(desired - quotas))] += 1

    picked = []
    for grp, q in zip(outcomes, quotas):
        cand = np.where((df["local_outcome"] == grp).to_numpy())[0]
        picked.append(np.sort(rng.choice(cand, size=int(q), replace=False)))
    sub_idx = np.sort(np.concatenate(picked))
    sub_df = df.iloc[sub_idx].copy().reset_index(drop=True)
    orig_cached_logits = arrays["local_logits"][sub_idx]

    # Step A: Pilot verification on 128 clips that unmodified intervention reproduces exact logits
    pilot_rows = sub_df["row_idx"].iloc[:128].to_numpy(dtype=np.int64)
    with torch.inference_mode():
        xp = torch.from_numpy(np.array(waveforms[pilot_rows], dtype=np.float32, copy=True)).to(device)
        std_logits = model(xp).float()
        int_logits = forward_with_temporary_cbam_intervention(model, xp).float()
        pilot_unmodified_max_diff = float((std_logits - int_logits).abs().max().item())
        torch.testing.assert_close(std_logits, int_logits, rtol=1e-5, atol=1e-6)

    conditions = [
        ("1_original", "Original unmodified model", dict(s2_channel_ones=False, s2_spatial_ones=False, s3_channel_ones=False, s3_spatial_ones=False)),
        ("2_s2_spatial_ones", "Stage-2 spatial gate = 1", dict(s2_channel_ones=False, s2_spatial_ones=True, s3_channel_ones=False, s3_spatial_ones=False)),
        ("3_s3_spatial_ones", "Stage-3 spatial gate = 1", dict(s2_channel_ones=False, s2_spatial_ones=False, s3_channel_ones=False, s3_spatial_ones=True)),
        ("4_both_spatial_ones", "Both Stage-2 & Stage-3 spatial gates = 1", dict(s2_channel_ones=False, s2_spatial_ones=True, s3_channel_ones=False, s3_spatial_ones=True)),
        ("5_s2_channel_ones", "Stage-2 channel gate = 1 (spatial recomputed)", dict(s2_channel_ones=True, s2_spatial_ones=False, s3_channel_ones=False, s3_spatial_ones=False)),
        ("6_s3_channel_ones", "Stage-3 channel gate = 1 (spatial recomputed)", dict(s2_channel_ones=False, s2_spatial_ones=False, s3_channel_ones=True, s3_spatial_ones=False)),
        ("7_both_channel_ones", "Both Stage-2 & Stage-3 channel gates = 1 (spatial recomputed)", dict(s2_channel_ones=True, s2_spatial_ones=False, s3_channel_ones=True, s3_spatial_ones=False)),
    ]

    true_cls = sub_df["true_class"].to_numpy(dtype=np.int64)
    base_preds = orig_cached_logits.argmax(axis=1)
    base_margin = orig_cached_logits[:, GAMBIAE_ID] - orig_cached_logits[:, ARABIENSIS_ID]

    results = {}
    for key, desc, flags in conditions:
        t0 = time.perf_counter()
        if key == "1_original":
            logits_c = orig_cached_logits.copy()
        else:
            logits_c = np.empty((len(sub_df), 6), dtype=np.float32)
            with torch.inference_mode():
                for start in range(0, len(sub_df), batch_size):
                    end = min(start + batch_size, len(sub_df))
                    rows = sub_df["row_idx"].iloc[start:end].to_numpy(dtype=np.int64)
                    xb = torch.from_numpy(np.array(waveforms[rows], dtype=np.float32, copy=True)).to(device)
                    logits_c[start:end] = forward_with_temporary_cbam_intervention(
                        model, xb, **flags
                    ).float().cpu().numpy()

        probs_c = torch.from_numpy(logits_c).softmax(dim=1).numpy()
        preds_c = probs_c.argmax(axis=1)
        conf_c = probs_c.max(axis=1)
        margin_c = logits_c[:, GAMBIAE_ID] - logits_c[:, ARABIENSIS_ID]
        delta_margin = margin_c - base_margin

        outcomes_c = [outcome_label(int(t), int(p)) for t, p in zip(true_cls, preds_c)]
        arab_m = true_cls == ARABIENSIS_ID
        gamb_m = true_cls == GAMBIAE_ID

        results[key] = {
            "description": desc,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "overall_accuracy": round(float((preds_c == true_cls).mean()), 5),
            "arabiensis_recall": round(float((preds_c[arab_m] == ARABIENSIS_ID).mean()), 5),
            "gambiae_recall": round(float((preds_c[gamb_m] == GAMBIAE_ID).mean()), 5),
            "prediction_changed_vs_original_count": int((preds_c != base_preds).sum()),
            "prediction_changed_vs_original_frac": round(float((preds_c != base_preds).mean()), 5),
            "outcome_counts": {g: int(sum(1 for o in outcomes_c if o == g)) for g in outcomes},
            "predicted_species_counts": {
                CLASS_NAMES[c]: int((preds_c == c).sum()) for c in range(len(CLASS_NAMES))
            },
            "mean_confidence": round(float(conf_c.mean()), 5),
            "median_confidence": round(float(np.median(conf_c)), 5),
            "mean_margin_g_minus_a_arabiensis": round(float(margin_c[arab_m].mean()), 5),
            "mean_margin_g_minus_a_gambiae": round(float(margin_c[gamb_m].mean()), 5),
            "delta_margin_vs_original": {
                "mean": round(float(delta_margin.mean()), 5),
                "median": round(float(np.median(delta_margin)), 5),
                "mean_abs": round(float(np.abs(delta_margin).mean()), 5),
                "max_abs": round(float(np.abs(delta_margin).max()), 5),
            },
        }
        print(
            f"   Ablation {key:<22s} | acc={results[key]['overall_accuracy']:.4f}, "
            f"A_rec={results[key]['arabiensis_recall']:.4f}, G_rec={results[key]['gambiae_recall']:.4f}, "
            f"flipped={results[key]['prediction_changed_vs_original_count']}/{len(sub_df)}, "
            f"mean|dMargin|={results[key]['delta_margin_vs_original']['mean_abs']:.4f}",
            flush=True,
        )

    return {
        "n_cohort": int(len(sub_df)),
        "sampling": "Deterministic outcome-proportional stratified sample across all 13,754 Anopheles clips (seed=42)",
        "arabiensis_count": int((true_cls == ARABIENSIS_ID).sum()),
        "gambiae_count": int((true_cls == GAMBIAE_ID).sum()),
        "pilot_128_unmodified_max_abs_logit_diff": pilot_unmodified_max_diff,
        "intervention_semantics": (
            "Temporary inference-time intervention only; model weights and buffers are untouched. "
            "When a channel gate is replaced with ones, `attended = features * 1`, and that stage's "
            "spatial gate is recomputed consistently from `attended`. Results measure the trained "
            "network's sensitivity to disabling gates, NOT how a newly trained network without CBAM "
            "would behave."
        ),
        "conditions": results,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("1. Loading verified 13,754-clip Anopheles cache and model...")
    df, arrays, cache_meta = load_verified_cache()
    model, _, device = load_model(CHECKPOINT_PATH, device="cpu")
    waveforms = np.load(WAVEFORMS_PATH, mmap_mode="r", allow_pickle=False)

    print("2. Computing Mel-frequency and receptive-field grid geometry...")
    geom = compute_mel_and_grid_geometry(cache_meta["audio_config"])
    mel_centers = geom.pop("_mel_centers_hz")
    frame_times = geom.pop("_frame_times_s")

    print("3. Analyzing exact Stage-4 contrastive CAMs (raw vs normalized spatial allocation)...")
    cam_s4_summary = analyze_stage4_contrastive_cam(df, arrays)
    exemplars = select_deterministic_exemplars(df)

    print("4. Computing signed Stage-3 contrastive Grad-CAM (8x11) on matched + reference cohort...")
    gradcam_summary, gradcam_cache = compute_stage3_signed_gradcam_cohort(
        model, device, df, waveforms, exemplars, batch_size=32, seed=42
    )

    print("5. Analyzing full-cohort CBAM spatial & channel gate distributions...")
    cbam_summary = analyze_full_cohort_cbam(df, arrays)

    print("6. Running 7-condition temporary inference-time CBAM gate ablation (n=2,000 stratified)...")
    ablation_summary = run_cbam_gate_ablation_experiment(
        model, device, df, arrays, waveforms, n_cohort=2000, batch_size=64, seed=42
    )

    np.savez_compressed(
        CACHE_DIR / "cam_gradcam_exemplars.npz",
        mel_centers_hz=mel_centers,
        frame_times_s=frame_times,
        **gradcam_cache,
    )

    report = {
        "mel_and_grid_geometry": geom,
        "deterministic_exemplars": exemplars,
        "stage4_exact_contrastive_cam": cam_s4_summary,
        "stage3_signed_contrastive_gradcam": gradcam_summary,
        "cbam_full_cohort_analysis": cbam_summary,
        "cbam_7condition_gate_ablation": ablation_summary,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    out_path = SUMMARIES_DIR / "cam_cbam_ablation_summary.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"7. Saved tracked CAM/CBAM/ablation summary to {out_path}")


if __name__ == "__main__":
    main()
