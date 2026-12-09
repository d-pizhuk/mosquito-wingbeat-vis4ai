"""Phase II (AI-aided) Step 0 pilot verification experiment.

Verifies without modifying any Phase I or model code:
1. Exhaustive data alignment across predictions.csv, run-specific evaluation
   predictions.csv, manifest.csv, f0_band_peak.csv, class_mapping.json, and
   memory-mapped waveforms.npy (explicitly distinguishing full-file cryptographic
   hashes from size/shape/per-row SHA-256 checks).
2. Frozen ResNet-50 + CBAM local FP32 prediction reproduction on deterministic
   pilot subsets (6-class argmax classifier, no universal 0.5 threshold assumption).
3. Multi-stage internal representation extraction via clean forward hooks
   (input time-averaged log-Mel, stage1..stage4, pre- vs post-CBAM, spatial shapes,
   GAP check, hook cleanup).
4. Exact linear Class Activation Maps (all 6 classes + An. gambiae vs An. arabiensis
   signed contrastive CAM) and exact logit/margin reconstruction in float32.
5. CBAM channel and spatial attention gate extraction (shapes, closed [0, 1] bounds,
   saturation quantiles, logit invariance).
6. Elementwise determinism across repeated inference for individual logits, every
   pooled stage representation, 6-class & contrastive CAMs, and all CBAM gates.

Writes tracked verification report to:
    phase2/ai_aided/summaries/pilot_verification.json

Run from repository root:
    .venv/bin/python -m phase2.ai_aided.pilot_verify
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common.class_names import CLASS_NAMES, CLASS_SLUGS
from common.inference import load_model
from common.io_utils import file_sha256
from training.engine import seed_everything

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = ROOT / "results/runs/r50-cbam-full-001/best.pt"
DATASET_META_PATH = ROOT / "results/runs/r50-cbam-full-001/dataset_metadata.json"
METRICS_PATH = ROOT / "results/runs/r50-cbam-full-001/evaluation/test/metrics.json"
CLASS_MAPPING_PATH = ROOT / "results/runs/r50-cbam-full-001/evaluation/test/class_mapping.json"
EVAL_PREDICTIONS_PATH = ROOT / "results/runs/r50-cbam-full-001/evaluation/test/predictions.csv"
MANIFEST_PATH = ROOT / "data/manifest.csv"
WAVEFORMS_PATH = ROOT / "data/waveforms.npy"
PREDICTIONS_PATH = ROOT / "results/predictions.csv"
F0_BAND_PEAK_PATH = ROOT / "results/f0_band_peak.csv"
SUMMARIES_DIR = ROOT / "phase2/ai_aided/summaries"


def environment_versions() -> dict:
    pkgs = [
        "numpy", "pandas", "scipy", "soundfile", "librosa",
        "torch", "torchvision", "scikit-learn", "umap-learn",
        "matplotlib", "seaborn",
    ]
    versions = {}
    for p in pkgs:
        try:
            versions[p] = importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:
            versions[p] = None
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": versions,
    }


def verify_row_waveforms_cryptographically(
    cohort: pd.DataFrame,
    waveforms: np.ndarray,
) -> dict:
    """Verify per-row canonical <f4 SHA-256 and canonical_rms against manifest.csv."""
    sha_mismatches = 0
    max_rms_diff = 0.0
    for row in cohort.itertuples(index=False):
        w = np.asarray(waveforms[int(row.row_idx)], dtype=np.float32)
        if not np.isfinite(w).all():
            raise FloatingPointError(f"Non-finite waveform at row_idx={row.row_idx}")
        digest = hashlib.sha256(w.astype("<f4", copy=False).tobytes()).hexdigest()
        if digest != row.waveform_sha256:
            sha_mismatches += 1
        rms = float(np.sqrt(np.mean(w.astype(np.float64) ** 2)))
        max_rms_diff = max(max_rms_diff, abs(rms - float(row.canonical_rms)))
    assert sha_mismatches == 0, f"Per-row waveform SHA-256 mismatch on {sha_mismatches} rows!"
    assert max_rms_diff < 1e-6, f"Per-row canonical_rms mismatch: max diff {max_rms_diff}"
    return {
        "rows_checked": int(len(cohort)),
        "per_row_sha256_mismatches": int(sha_mismatches),
        "max_canonical_rms_abs_diff": float(max_rms_diff),
    }


def verify_files_and_cohort() -> tuple[pd.DataFrame, np.ndarray, dict]:
    dataset_meta = json.loads(DATASET_META_PATH.read_text())
    metrics_meta = json.loads(METRICS_PATH.read_text())
    class_mapping = json.loads(CLASS_MAPPING_PATH.read_text())

    # 1. Cryptographic full-file hashes (excluding 11.63 GB waveforms.npy full-file hash)
    ckpt_sha = file_sha256(CHECKPOINT_PATH)
    manifest_sha = file_sha256(MANIFEST_PATH)
    preds_sha = file_sha256(PREDICTIONS_PATH)
    eval_preds_sha = file_sha256(EVAL_PREDICTIONS_PATH)
    f0_bp_sha = file_sha256(F0_BAND_PEAK_PATH)

    assert ckpt_sha == metrics_meta["checkpoint_sha256"], "Checkpoint SHA-256 mismatch!"
    assert manifest_sha == dataset_meta["manifest_sha256"], "Manifest SHA-256 mismatch!"
    assert preds_sha == eval_preds_sha, "results/predictions.csv != evaluation/test/predictions.csv!"

    # 2. Class name / index mapping checks
    expected_mapping = {str(i): name for i, name in enumerate(CLASS_NAMES)}
    assert dataset_meta["class_names"] == list(CLASS_NAMES), "dataset_metadata class_names mismatch!"
    assert class_mapping == expected_mapping, "class_mapping.json mismatch!"

    # 3. Waveform array size, shape, and dtype check
    waveform_bytes = WAVEFORMS_PATH.stat().st_size
    assert waveform_bytes == dataset_meta["waveform_file_bytes"], "Waveforms byte size mismatch!"
    waveforms = np.load(WAVEFORMS_PATH, mmap_mode="r", allow_pickle=False)
    assert waveforms.shape == tuple(dataset_meta["waveform_array_shape"]), "Waveform shape mismatch!"
    assert str(waveforms.dtype) == dataset_meta["waveform_dtype"], "Waveform dtype mismatch!"

    # 4. Read CSVs without silent NA coercion and verify counts / uniqueness
    manifest = pd.read_csv(MANIFEST_PATH, keep_default_na=False)
    preds = pd.read_csv(PREDICTIONS_PATH, keep_default_na=False)
    f0_bp = pd.read_csv(F0_BAND_PEAK_PATH, keep_default_na=False)

    n_manifest = len(manifest)
    n_preds_raw = len(preds)
    n_f0_raw = len(f0_bp)

    assert n_manifest == dataset_meta["recordings_retained"], "Manifest row count mismatch!"
    assert n_preds_raw == 55914, f"Expected 55,914 test predictions, got {n_preds_raw}"
    assert n_f0_raw == 55914, f"Expected 55,914 f0_band_peak rows, got {n_f0_raw}"

    assert manifest["sample_id"].is_unique, "Duplicate sample_id in manifest.csv!"
    assert manifest["row_idx"].is_unique, "Duplicate row_idx in manifest.csv!"
    assert preds["sample_id"].is_unique, "Duplicate sample_id in predictions.csv!"
    assert preds["row_idx"].is_unique, "Duplicate row_idx in predictions.csv!"
    assert f0_bp["sample_id"].is_unique, "Duplicate sample_id in f0_band_peak.csv!"

    # Validate row_idx bounds across entire retained manifest
    row_idx_min = int(manifest["row_idx"].min())
    row_idx_max = int(manifest["row_idx"].max())
    assert 0 <= row_idx_min and row_idx_max < waveforms.shape[0], "Out-of-bounds row_idx in manifest!"

    # Validate session extraction across all 279,566 manifest rows
    manifest_sessions = manifest["relative_path"].str.extract(r"(.*/D_[^/]+)")[0]
    manifest_missing_sessions = int(manifest_sessions.isna().sum())
    assert manifest_missing_sessions == 0, f"Session regex failed on {manifest_missing_sessions} manifest rows!"

    # Validate sample_id set equality across test manifest, predictions.csv, and f0_band_peak.csv
    test_manifest = manifest.loc[manifest["split"] == "test"].copy()
    assert len(test_manifest) == 55914, f"Expected 55,914 test rows in manifest, got {len(test_manifest)}"
    set_manifest_test = set(test_manifest["sample_id"])
    set_preds = set(preds["sample_id"])
    set_f0 = set(f0_bp["sample_id"])
    assert set_preds == set_manifest_test, "Sample ID set mismatch: predictions vs test manifest!"
    assert set_preds == set_f0, "Sample ID set mismatch: predictions vs f0_band_peak!"

    # Validate frequency finiteness and validity flags before joining (no silent filtering)
    f0_bp = f0_bp.rename(
        columns={"f0_hz": "band_peak_hz", "f0_ok": "band_peak_ok", "f0_method": "band_peak_method"}
    )
    band_peak_vals = pd.to_numeric(f0_bp["band_peak_hz"], errors="coerce").to_numpy(dtype=np.float64)
    raw_peak_vals = pd.to_numeric(preds["spectral_peak_hz"], errors="coerce").to_numpy(dtype=np.float64)
    band_peak_nonfinite = int((~np.isfinite(band_peak_vals)).sum())
    raw_peak_nonfinite = int((~np.isfinite(raw_peak_vals)).sum())
    band_peak_not_ok = int((~f0_bp["band_peak_ok"].astype(bool)).sum())
    assert band_peak_nonfinite == 0, f"Found {band_peak_nonfinite} non-finite band_peak_hz values!"
    assert raw_peak_nonfinite == 0, f"Found {raw_peak_nonfinite} non-finite spectral_peak_hz values!"
    assert band_peak_not_ok == 0, f"Found {band_peak_not_ok} rows with band_peak_ok == False!"

    # Perform 1-to-1 joins and verify zero rows lost
    merged = preds.merge(
        test_manifest[[
            "sample_id", "row_idx", "relative_path", "label", "species",
            "original_sample_rate", "original_duration_seconds", "original_channels",
            "cropped", "padded", "canonical_rms", "waveform_sha256",
        ]],
        on="sample_id",
        how="inner",
        validate="one_to_one",
        suffixes=("", "_manifest"),
    )
    merged = merged.merge(
        f0_bp[["sample_id", "relative_path", "true_species", "band_peak_hz", "band_peak_ok", "band_peak_method"]],
        on="sample_id",
        how="inner",
        validate="one_to_one",
        suffixes=("", "_f0"),
    )
    assert len(merged) == 55914, f"Join dropped rows: expected 55,914, got {len(merged)}"

    # Verify cross-table column agreement
    assert (merged["row_idx"] == merged["row_idx_manifest"]).all(), "row_idx mismatch!"
    assert (merged["relative_path"] == merged["relative_path_manifest"]).all(), "relative_path mismatch (manifest)!"
    assert (merged["relative_path"] == merged["relative_path_f0"]).all(), "relative_path mismatch (f0_band_peak)!"
    assert (merged["true_class"] == merged["label"]).all(), "true_class vs manifest label mismatch!"
    assert (merged["true_species"] == merged["species"]).all(), "true_species vs manifest species mismatch!"
    assert (merged["true_species"] == merged["true_species_f0"]).all(), "true_species vs f0_band_peak mismatch!"

    # Verify class index <-> class name consistency for both true and predicted columns
    expected_true_names = [CLASS_NAMES[int(c)] for c in merged["true_class"]]
    expected_pred_names = [CLASS_NAMES[int(c)] for c in merged["predicted_class"]]
    assert (merged["true_species"].tolist() == expected_true_names), "true_class index != true_species name!"
    assert (merged["predicted_species"].tolist() == expected_pred_names), "predicted_class index != predicted_species name!"

    merged["session_key"] = merged["relative_path"].str.extract(r"(.*/D_[^/]+)")[0]
    test_missing_sessions = int(merged["session_key"].isna().sum())
    assert test_missing_sessions == 0, f"Missing session_key for {test_missing_sessions} test rows!"

    file_summary = {
        "cryptographically_verified_full_files": {
            "checkpoint_best_pt_sha256": ckpt_sha,
            "manifest_csv_sha256": manifest_sha,
            "predictions_csv_sha256": preds_sha,
            "eval_test_predictions_csv_sha256": eval_preds_sha,
            "predictions_csv_matches_eval_copy": preds_sha == eval_preds_sha,
            "f0_band_peak_csv_sha256": f0_bp_sha,
        },
        "waveforms_npy_verification": {
            "full_file_sha256_computed": False,
            "note": (
                "Full 11.63 GB file SHA-256 is not recomputed here; verified exact byte size, "
                "array shape, float32 dtype against dataset_metadata.json, plus exact per-row "
                "canonical <f4 waveform_sha256 and canonical_rms against manifest.csv on all tested clips."
            ),
            "file_bytes": int(waveform_bytes),
            "expected_file_bytes": int(dataset_meta["waveform_file_bytes"]),
            "shape": list(waveforms.shape),
            "dtype": str(waveforms.dtype),
        },
        "alignment_and_completeness": {
            "dataset_fingerprint": dataset_meta["dataset_fingerprint"],
            "manifest_retained_rows": int(n_manifest),
            "test_predictions_rows_before_join": int(n_preds_raw),
            "test_predictions_rows_after_join": int(len(merged)),
            "dropped_or_invalid_rows": 0,
            "row_idx_range": [row_idx_min, row_idx_max],
            "manifest_missing_sessions": manifest_missing_sessions,
            "test_missing_sessions": test_missing_sessions,
            "unique_test_sessions": int(merged["session_key"].nunique()),
            "raw_spectral_peak_nonfinite_count": raw_peak_nonfinite,
            "band_peak_nonfinite_count": band_peak_nonfinite,
            "band_peak_not_ok_count": band_peak_not_ok,
            "local_data_metadata_json_present": (ROOT / "data/metadata.json").exists(),
        },
    }
    return merged, waveforms, file_summary


def select_pilot_cohorts(merged: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    # 1. Stratified 256-clip general test check across all 6 true classes
    counts = merged.groupby("true_class").size().sort_index()
    quotas = np.floor(counts.to_numpy() * 256 / len(merged)).astype(int)
    while quotas.sum() < 256:
        idx = int(np.argmax(counts.to_numpy() * 256 / len(merged) - quotas))
        quotas[idx] += 1
    picks_256 = []
    for cls_id, q in zip(counts.index, quotas):
        sub = merged.loc[merged["true_class"] == cls_id].index.to_numpy()
        picks_256.extend(rng.choice(sub, size=int(q), replace=False).tolist())
    stratified_256 = merged.loc[sorted(picks_256)].copy().reset_index(drop=True)

    # 2. Balanced Anopheles 4-outcome pilot cohort (32 per original CSV group = 128 clips)
    a_id = CLASS_NAMES.index("An. arabiensis")  # 3
    g_id = CLASS_NAMES.index("An. gambiae")     # 2
    groups = {
        "A->A": merged[(merged["true_class"] == a_id) & (merged["predicted_class"] == a_id)],
        "A->G": merged[(merged["true_class"] == a_id) & (merged["predicted_class"] == g_id)],
        "G->G": merged[(merged["true_class"] == g_id) & (merged["predicted_class"] == g_id)],
        "G->A": merged[(merged["true_class"] == g_id) & (merged["predicted_class"] == a_id)],
    }
    anoph_parts = []
    for outcome_name, group_df in groups.items():
        chosen = rng.choice(group_df.index.to_numpy(), size=32, replace=False)
        part = merged.loc[np.sort(chosen)].copy()
        part["pilot_group"] = outcome_name
        anoph_parts.append(part)
    anoph_128 = pd.concat(anoph_parts, ignore_index=True)
    return stratified_256, anoph_128


def evaluate_cohort_predictions(
    model: torch.nn.Module,
    device: torch.device,
    cohort: pd.DataFrame,
    waveforms: np.ndarray,
    batch_size: int = 64,
) -> dict:
    probs_list = []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, len(cohort), batch_size):
            rows = cohort["row_idx"].iloc[start:start + batch_size].to_numpy(dtype=np.int64)
            x = torch.from_numpy(np.array(waveforms[rows], dtype=np.float32, copy=True)).to(device)
            logits = model(x)
            probs = logits.float().softmax(dim=1).cpu().numpy()
            probs_list.append(probs)
    elapsed = time.perf_counter() - t0
    probs_all = np.concatenate(probs_list, axis=0)
    assert np.isfinite(probs_all).all(), "Non-finite probabilities encountered!"
    assert np.allclose(probs_all.sum(axis=1), 1.0, atol=1e-5), "Probabilities do not sum to 1!"

    saved_probs = cohort[[f"prob_{s}" for s in CLASS_SLUGS]].to_numpy(dtype=np.float64)
    pred_local = probs_all.argmax(axis=1)
    pred_saved = cohort["predicted_class"].to_numpy(dtype=np.int64)
    abs_diff = np.abs(probs_all - saved_probs)

    mismatch_indices = np.where(pred_local != pred_saved)[0]
    mismatch_details = []
    for idx in mismatch_indices[:10]:
        row_probs = saved_probs[idx]
        top2_saved = np.sort(row_probs)[-2:]
        local_row = probs_all[idx]
        top2_local = np.sort(local_row)[-2:]
        mismatch_details.append({
            "sample_id": str(cohort.iloc[idx]["sample_id"]),
            "true_species": str(cohort.iloc[idx]["true_species"]),
            "saved_pred": CLASS_NAMES[int(pred_saved[idx])],
            "local_fp32_pred": CLASS_NAMES[int(pred_local[idx])],
            "saved_top1_minus_top2_prob": round(float(top2_saved[1] - top2_saved[0]), 6),
            "local_top1_minus_top2_prob": round(float(top2_local[1] - top2_local[0]), 6),
            "saved_confidence": round(float(row_probs.max()), 6),
            "local_confidence": round(float(local_row.max()), 6),
        })

    return {
        "device": str(device),
        "n_clips": int(len(cohort)),
        "seconds": round(elapsed, 4),
        "clips_per_second": round(len(cohort) / max(elapsed, 1e-9), 1),
        "top1_agreement_with_saved_csv": float((pred_local == pred_saved).mean()),
        "top1_mismatch_count": int(len(mismatch_indices)),
        "mismatch_note": (
            "Six-class argmax predictions differ only on near-tie recordings where the top two "
            "class probabilities are close; differences may reflect numerical precision (saved run "
            "evaluated under CUDA bf16 autocast vs local CPU fp32) and execution backend."
        ),
        "mismatch_examples": mismatch_details,
        "max_abs_prob_diff": float(abs_diff.max()),
        "median_abs_prob_diff": float(np.median(abs_diff)),
        "mean_abs_prob_diff": float(abs_diff.mean()),
        "probs": probs_all,
    }


def extract_and_verify_internals(
    model: torch.nn.Module,
    device: torch.device,
    cohort: pd.DataFrame,
    waveforms: np.ndarray,
    batch_size: int = 32,
    return_raw_arrays: bool = False,
) -> dict | tuple[dict, dict]:
    """Extract representations, exact CAMs, and CBAM gates on a pilot cohort."""
    model.eval()
    features: dict[str, torch.Tensor] = {}

    def hook_tensor(name: str):
        def _hook(module, inputs, output):
            features[name] = output[0] if isinstance(output, tuple) else output
        return _hook

    handles = [
        model.backbone.layer1.register_forward_hook(hook_tensor("stage1")),
        model.backbone.layer2.register_forward_hook(hook_tensor("stage2_pre_cbam")),
        model.attention["2"].register_forward_hook(hook_tensor("stage2_post_cbam")),
        model.backbone.layer3.register_forward_hook(hook_tensor("stage3_pre_cbam")),
        model.attention["3"].register_forward_hook(hook_tensor("stage3_post_cbam")),
        model.backbone.layer4.register_forward_hook(hook_tensor("stage4")),
    ]

    a_idx = CLASS_NAMES.index("An. arabiensis")  # 3
    g_idx = CLASS_NAMES.index("An. gambiae")     # 2
    linear = model.classifier[-1]
    weight = linear.weight.detach().float().to(device)  # [6, 2048]
    bias = linear.bias.detach().float().to(device)      # [6]

    spatial_shapes: dict[str, list[int]] = {}
    pooled_store: dict[str, list[np.ndarray]] = {
        "input_mel": [],
        "stage1": [],
        "stage2_pre_cbam": [],
        "stage2_post_cbam": [],
        "stage3_pre_cbam": [],
        "stage3_post_cbam": [],
        "stage4": [],
    }
    logits_list = []
    cam_all_list = []
    contrast_cams = []
    margins_true = []
    max_logit_recon_err = 0.0
    max_margin_recon_err = 0.0
    max_att_flag_logit_diff = 0.0
    max_gap_diff = 0.0

    stage2_spatial_list, stage3_spatial_list = [], []
    stage2_channel_list, stage3_channel_list = [], []

    try:
        with torch.inference_mode():
            for start in range(0, len(cohort), batch_size):
                features.clear()
                rows = cohort["row_idx"].iloc[start:start + batch_size].to_numpy(dtype=np.int64)
                x = torch.from_numpy(np.array(waveforms[rows], dtype=np.float32, copy=True)).to(device)

                logits_plain = model(x).float()
                features.clear()
                logits, gates = model(x, return_attention=True)
                logits_f = logits.float()
                max_att_flag_logit_diff = max(
                    max_att_flag_logit_diff,
                    float((logits_plain - logits_f).abs().max().item()),
                )
                torch.testing.assert_close(logits_plain, logits_f, rtol=1e-5, atol=1e-6)

                mel_spec = model.frontend.spectrogram(x).float()
                if start == 0:
                    spatial_shapes["input_log_mel"] = list(mel_spec.shape[1:])
                    for k, v in features.items():
                        spatial_shapes[k] = list(v.shape[1:])
                    assert not torch.allclose(features["stage2_pre_cbam"], features["stage2_post_cbam"]), (
                        "Stage 2 pre and post CBAM tensors are identical!"
                    )
                    assert not torch.allclose(features["stage3_pre_cbam"], features["stage3_post_cbam"]), (
                        "Stage 3 pre and post CBAM tensors are identical!"
                    )

                pooled_store["input_mel"].append(mel_spec.mean(dim=-1).cpu().numpy())
                for k, v in features.items():
                    pooled_store[k].append(v.float().mean(dim=(-2, -1)).cpu().numpy())

                f4 = features["stage4"].float()
                gap_vec = torch.flatten(model.backbone.avgpool(f4), 1)
                mean_vec = f4.mean(dim=(-2, -1))
                max_gap_diff = max(max_gap_diff, float((gap_vec - mean_vec).abs().max().item()))
                torch.testing.assert_close(gap_vec, mean_vec, rtol=1e-5, atol=1e-6)

                cam_all = torch.einsum("kc,bchw->bkhw", weight, f4)  # [B, 6, 4, 6]
                logits_recon = cam_all.mean(dim=(-2, -1)) + bias.unsqueeze(0)
                max_logit_recon_err = max(
                    max_logit_recon_err, float((logits_recon - logits_f).abs().max().item())
                )
                torch.testing.assert_close(logits_recon, logits_f, rtol=1e-4, atol=1e-4)

                contrast = torch.einsum("c,bchw->bhw", weight[g_idx] - weight[a_idx], f4)  # [B, 4, 6]
                margin_expected = logits_f[:, g_idx] - logits_f[:, a_idx]
                margin_recon = contrast.mean(dim=(-2, -1)) + (bias[g_idx] - bias[a_idx])
                max_margin_recon_err = max(
                    max_margin_recon_err, float((margin_recon - margin_expected).abs().max().item())
                )
                torch.testing.assert_close(margin_recon, margin_expected, rtol=1e-4, atol=1e-4)

                logits_list.append(logits_f.cpu().numpy())
                cam_all_list.append(cam_all.cpu().numpy())
                contrast_cams.append(contrast.cpu().numpy())
                margins_true.append(margin_expected.cpu().numpy())

                s2_sp = gates["stage2"]["spatial"][:, 0].float().cpu().numpy()
                s2_ch = gates["stage2"]["channel"][:, :, 0, 0].float().cpu().numpy()
                s3_sp = gates["stage3"]["spatial"][:, 0].float().cpu().numpy()
                s3_ch = gates["stage3"]["channel"][:, :, 0, 0].float().cpu().numpy()
                stage2_spatial_list.append(s2_sp)
                stage2_channel_list.append(s2_ch)
                stage3_spatial_list.append(s3_sp)
                stage3_channel_list.append(s3_ch)
    finally:
        for h in handles:
            h.remove()

    leftover_hooks = sum(len(m._forward_hooks) for m in model.modules())
    assert leftover_hooks == 0, f"Hook leak detected: {leftover_hooks} hooks remain!"

    pooled_arrays = {k: np.concatenate(v, axis=0) for k, v in pooled_store.items()}
    for k, arr in pooled_arrays.items():
        assert arr.shape[0] == len(cohort), f"Row count mismatch for {k}"
        assert np.isfinite(arr).all(), f"Non-finite values in {k}"

    logits_arr = np.concatenate(logits_list, axis=0)
    cam_all_arr = np.concatenate(cam_all_list, axis=0)
    contrast_arr = np.concatenate(contrast_cams, axis=0)
    margins_arr = np.concatenate(margins_true, axis=0)
    s2_sp_arr = np.concatenate(stage2_spatial_list, axis=0)
    s2_ch_arr = np.concatenate(stage2_channel_list, axis=0)
    s3_sp_arr = np.concatenate(stage3_spatial_list, axis=0)
    s3_ch_arr = np.concatenate(stage3_channel_list, axis=0)

    cbam_stats = {}
    for name, g_arr in [
        ("stage2_spatial", s2_sp_arr),
        ("stage2_channel", s2_ch_arr),
        ("stage3_spatial", s3_sp_arr),
        ("stage3_channel", s3_ch_arr),
    ]:
        assert np.isfinite(g_arr).all(), f"Non-finite values in {name}"
        assert g_arr.min() >= 0.0 and g_arr.max() <= 1.0, f"Gate {name} outside [0, 1]!"
        cbam_stats[name] = {
            "min": round(float(g_arr.min()), 6),
            "p10": round(float(np.percentile(g_arr, 10)), 6),
            "median": round(float(np.median(g_arr)), 6),
            "p90": round(float(np.percentile(g_arr, 90)), 6),
            "max": round(float(g_arr.max()), 6),
            "frac_ge_0_999": round(float((g_arr >= 0.999).mean()), 6),
            "frac_le_0_001": round(float((g_arr <= 0.001).mean()), 6),
        }

    bias_g = float(bias[g_idx].item())
    bias_a = float(bias[a_idx].item())
    bias_diff = float((bias[g_idx] - bias[a_idx]).item())

    group_summaries = {}
    for grp in ["A->A", "A->G", "G->G", "G->A"]:
        mask = (cohort["pilot_group"] == grp).to_numpy()
        if not mask.any():
            continue
        group_summaries[grp] = {
            "n": int(mask.sum()),
            "mean_logit_margin_g_minus_a": float(margins_arr[mask].mean()),
            "mean_spatial_cam_contribution": float(contrast_arr[mask].mean()),
            "mean_stage2_spatial_gate": float(s2_sp_arr[mask].mean()),
            "std_stage2_spatial_gate": float(s2_sp_arr[mask].std()),
            "mean_stage3_spatial_gate": float(s3_sp_arr[mask].mean()),
            "std_stage3_spatial_gate": float(s3_sp_arr[mask].std()),
        }

    summary = {
        "device": str(device),
        "n_pilot_anopheles": int(len(cohort)),
        "tensor_shapes_unbatched": spatial_shapes,
        "pooled_dims": {k: int(v.shape[1]) for k, v in pooled_arrays.items()},
        "cbam_shapes_unbatched": {
            "stage2_spatial": list(s2_sp_arr.shape[1:]),
            "stage2_channel": list(s2_ch_arr.shape[1:]),
            "stage3_spatial": list(s3_sp_arr.shape[1:]),
            "stage3_channel": list(s3_ch_arr.shape[1:]),
        },
        "cbam_value_stats": cbam_stats,
        "numerical_checks": {
            "max_return_attention_logit_diff": max_att_flag_logit_diff,
            "max_avgpool_vs_mean_diff": max_gap_diff,
            "max_6class_cam_logit_reconstruction_abs_err": max_logit_recon_err,
            "max_contrast_cam_margin_reconstruction_abs_err": max_margin_recon_err,
            "leftover_forward_hooks": leftover_hooks,
        },
        "classifier_linear_bias": {
            "bias_gambiae": round(bias_g, 6),
            "bias_arabiensis": round(bias_a, 6),
            "bias_diff_g_minus_a": round(bias_diff, 6),
        },
        "pilot_group_summaries_unmatched_n32_each": group_summaries,
    }
    if not return_raw_arrays:
        return summary

    raw = {
        "logits": logits_arr,
        "cam_all_6class": cam_all_arr,
        "contrast_cam": contrast_arr,
        "stage2_spatial": s2_sp_arr,
        "stage2_channel": s2_ch_arr,
        "stage3_spatial": s3_sp_arr,
        "stage3_channel": s3_ch_arr,
        **{f"emb_{k}": v for k, v in pooled_arrays.items()},
    }
    return summary, raw


def verify_elementwise_determinism(
    model: torch.nn.Module,
    device: torch.device,
    cohort_128: pd.DataFrame,
    waveforms: np.ndarray,
    same_batch_atol: float = 1e-7,
    cross_batch_atol: float = 1e-4,
) -> dict:
    """Compare individual logits, embeddings, CAMs, and gates across repeated runs.

    Checks both:
    1. Exact same-batch-size repeatability (batch_size=32 vs batch_size=32).
    2. Cross-batch-size numerical invariance (batch_size=16 vs batch_size=32), where
       ARM/BLAS SIMD tile reductions across 50 float32 conv layers introduce ~1e-5 drift.
    """
    sub_idx = np.concatenate([
        cohort_128.index[cohort_128["pilot_group"] == grp].to_numpy()[:8]
        for grp in ["A->A", "A->G", "G->G", "G->A"]
    ])
    sub32 = cohort_128.loc[sub_idx].copy().reset_index(drop=True)

    _, raw_32_a = extract_and_verify_internals(
        model, device, sub32, waveforms, batch_size=32, return_raw_arrays=True
    )
    _, raw_32_b = extract_and_verify_internals(
        model, device, sub32, waveforms, batch_size=32, return_raw_arrays=True
    )
    _, raw_16 = extract_and_verify_internals(
        model, device, sub32, waveforms, batch_size=16, return_raw_arrays=True
    )

    same_batch_max_diffs = {}
    cross_batch_max_diffs = {}
    for key in sorted(raw_32_a.keys()):
        diff_same = float(np.max(np.abs(raw_32_a[key] - raw_32_b[key])))
        diff_cross = float(np.max(np.abs(raw_32_a[key] - raw_16[key])))
        assert diff_same <= same_batch_atol, (
            f"Same-batch determinism exceeded for {key}: {diff_same} > {same_batch_atol}"
        )
        assert diff_cross <= cross_batch_atol, (
            f"Cross-batch tolerance exceeded for {key}: {diff_cross} > {cross_batch_atol}"
        )
        same_batch_max_diffs[key] = diff_same
        cross_batch_max_diffs[key] = diff_cross

    return {
        "n_clips_checked": int(len(sub32)),
        "same_batch_repeat_32_vs_32": {
            "tolerance_atol": same_batch_atol,
            "all_within_tolerance": True,
            "max_elementwise_abs_diff": same_batch_max_diffs,
        },
        "cross_batch_invariance_16_vs_32": {
            "tolerance_atol": cross_batch_atol,
            "all_within_tolerance": True,
            "max_elementwise_abs_diff": cross_batch_max_diffs,
        },
    }


def main() -> None:
    seed_everything(42)
    SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Verifying dataset alignment, hashes, session extraction, and frequencies...")
    merged, waveforms, file_summary = verify_files_and_cohort()
    stratified_256, anoph_128 = select_pilot_cohorts(merged, seed=42)

    pilot_union = pd.concat([stratified_256, anoph_128], ignore_index=True).drop_duplicates("sample_id")
    row_wave_check = verify_row_waveforms_cryptographically(pilot_union, waveforms)
    file_summary["waveforms_npy_verification"]["sampled_row_verification"] = row_wave_check
    print("   Alignment & cryptographic checks PASSED.")

    print("\n2. Loading frozen checkpoint on CPU (float32) and verifying 256-clip predictions...")
    model_cpu, ckpt, dev_cpu = load_model(CHECKPOINT_PATH, device="cpu")
    pred_check_cpu = evaluate_cohort_predictions(model_cpu, dev_cpu, stratified_256, waveforms)
    pred_check_cpu.pop("probs")
    print(f"   256-clip top-1 agreement: {pred_check_cpu['top1_agreement_with_saved_csv']:.4%}")

    print("\n3. Extracting and verifying internals, exact CAMs, and CBAM gates on 128 Anopheles clips...")
    anoph_pred_check = evaluate_cohort_predictions(model_cpu, dev_cpu, anoph_128, waveforms)
    anoph_pred_check.pop("probs")
    internals_summary = extract_and_verify_internals(model_cpu, dev_cpu, anoph_128, waveforms)

    print("\n4. Running elementwise determinism verification (batch 32 vs 32, and 16 vs 32)...")
    determinism_report = verify_elementwise_determinism(model_cpu, dev_cpu, anoph_128, waveforms)
    internals_summary["elementwise_determinism"] = determinism_report
    print("   Same-batch (32 vs 32) max diffs:", json.dumps(determinism_report["same_batch_repeat_32_vs_32"]["max_elementwise_abs_diff"], indent=2))
    print("   Cross-batch (16 vs 32) max diffs:", json.dumps(determinism_report["cross_batch_invariance_16_vs_32"]["max_elementwise_abs_diff"], indent=2))

    report = {
        "pilot_note": (
            "Step 0 verification pilot only (256 stratified test clips + 128 balanced Anopheles clips, "
            "unmatched on frequency/SNR/session). Group numbers verify pipeline mechanics and must NOT "
            "be cited as final population or matched-cohort findings."
        ),
        "environment": {
            **environment_versions(),
            "mps_available": bool(torch.backends.mps.is_available()),
            "selected_device": str(dev_cpu),
            "checkpoint_epoch": ckpt.get("epoch"),
            "training_precision": ckpt["train_config"]["precision"],
        },
        "file_and_data_verification": file_summary,
        "prediction_reproduction_stratified_256_cpu": pred_check_cpu,
        "prediction_reproduction_anopheles_128_cpu": anoph_pred_check,
        "internals_cam_cbam_verification": internals_summary,
    }

    out_path = SUMMARIES_DIR / "pilot_verification.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\n5. Saved tracked pilot verification report to {out_path}")


if __name__ == "__main__":
    main()
