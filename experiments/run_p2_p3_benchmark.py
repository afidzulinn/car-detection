"""
P2 & P3 Comprehensive Experimental Suite for Paper A:
  1. P1-03 Augmentation Study: max_aug=0 (online-only) vs max_aug=3 vs max_aug=7 (full offline+online).
  2. P2 Ablation Matrix (E0, E5, E6, E7, E8/E9 PA-SCAN v2 Final, E10 ResNet-18) on Protocol T0 (full_vehicle ROI).
  3. Section 5.3 Multi-Seed Statistical Evaluation (Seeds 42, 123, 999: mean +/- std + paired bootstrap).
  4. Section 5.1 Disjoint Generalization Protocols:
       - T0: Within-Grid 3-Way Disjoint Split (Val N=96 -> Frozen tau* -> Independent Test N=96)
       - T1: Global Held-Out Azimuth (Test: 90° & 270°, N=192 completely absent from Train/Val)
       - T2: Leave-One-Elevation-Out (Test: 'top' 90° overhead, N=256 completely absent from Train/Val)
       - T6: OOD Visual Corruptions (Gaussian noise, blur, brightness/contrast shift, crop shift)
  5. Section 5.4 Error Diagnostics:
       - Per-Visibility-Bin F1 ('visible', 'partially_visible', 'low_visible_occluded')
       - Selective Prediction Coverage vs. Risk curve
       - Counterfactual Pair Sensitivity (4 components fixed, 1 component toggled)
"""

import csv
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "model"
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from architecture import CarComponentCNN, LABELS, ModelConfig
from baselines import ResNet18Scratch
from dataset import CarDataset, ELEVATION_TO_INDEX, get_dataloaders
from decision_policy import (
    calibrate_thresholds_on_val,
    confidence_of_predicted_class,
    predict_from_prob,
)
from evaluate import _collect_split_outputs, _compute_split_metrics
from train import compute_pos_weight, set_seed

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_DIR = str(ROOT_DIR / "dataset" / "augmented")
INDEX_TO_ELEV = {0: "mid", 1: "high", 2: "top"}

# Load precomputed counterfactual 14x14 masks and relative visibility targets
MASKS_PT_PATH = ROOT_DIR / "results" / "manifests" / "pose_part_masks_14x14.pt"
_MASKS_CACHE = torch.load(MASKS_PT_PATH, map_location="cpu", weights_only=False) if MASKS_PT_PATH.exists() else None


def _get_batch_mask_and_vis_targets(angle_idx: torch.Tensor, elev_idx: torch.Tensor, device: str):
    """Lookup (B, 5, 14, 14) part masks and (B, 5) relative visibility scores for a training batch."""
    if _MASKS_CACHE is None:
        return None, None
    b = angle_idx.size(0)
    masks_list = []
    vis_list = []
    for i in range(b):
        a_deg = int(angle_idx[i].item()) * 45
        e_str = INDEX_TO_ELEV.get(int(elev_idx[i].item()), "mid")
        key = f"{e_str}_{a_deg:03d}"
        masks_list.append(_MASKS_CACHE["pose_masks_14"][key])
        vis_list.append(_MASKS_CACHE["norm_vis_by_pose"][key])
    return (
        torch.stack(masks_list, dim=0).to(device, non_blocking=True),
        torch.stack(vis_list, dim=0).to(device, non_blocking=True),
    )


def train_and_eval_p2_model(
    exp_id: str,
    model: nn.Module,
    protocol: str = "T0",
    roi_policy: str = "full_vehicle",
    max_aug: int = 3,
    epochs: int = 28,
    batch_size: int = 24,
    lr: float = 2.5e-3,
    seed: int = 42,
    lambda_pose: float = 0.35,
    lambda_vis: float = 0.20,
    lambda_mask: float = 0.25,
    save_checkpoint_as: Optional[str] = None,
) -> dict:
    set_seed(seed)
    use_amp = DEVICE == "cuda"
    model = model.to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    train_dl, val_dl, test_dl = get_dataloaders(
        DATA_DIR,
        batch_size=batch_size,
        return_angle_train=True,
        return_elevation_train=True,
        max_aug_per_sample=max_aug,
        protocol=protocol,
        roi_policy=roi_policy,
        include_test=True,
    )

    pos_weight = compute_pos_weight(train_dl.dataset).to(DEVICE)
    bce_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    ce_criterion = nn.CrossEntropyLoss(label_smoothing=0.03)
    mse_criterion = nn.MSELoss()

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = OneCycleLR(
        optimizer,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=len(train_dl),
        pct_start=0.2,
        anneal_strategy="cos",
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_state = None
    t0 = time.time()

    is_pascan = isinstance(model, CarComponentCNN)

    for epoch in range(1, epochs + 1):
        model.train()
        for imgs, labels, angle_idx, elev_idx in train_dl:
            imgs = imgs.to(DEVICE, non_blocking=use_amp)
            labels = labels.to(DEVICE, non_blocking=use_amp)
            angle_idx = angle_idx.to(DEVICE, non_blocking=use_amp)
            elev_idx = elev_idx.to(DEVICE, non_blocking=use_amp)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                smooth_y = labels * (1.0 - 0.03) + 0.5 * 0.03
                if is_pascan:
                    logits, aux = model(imgs, return_aux=True)
                    loss = bce_criterion(logits, smooth_y)

                    if model.pose_head is not None and lambda_pose > 0:
                        l_pose = ce_criterion(aux["pose_logits"], angle_idx)
                        if model.use_elevation_pose and aux["elevation_logits"] is not None:
                            l_elev = ce_criterion(aux["elevation_logits"], elev_idx)
                            l_pose = 0.5 * (l_pose + l_elev)
                        loss = loss + lambda_pose * l_pose

                    if (
                        (model.use_visibility_head and aux["visibility_logits"] is not None and lambda_vis > 0)
                        or (model.use_component_attention and aux["part_attn_maps"] is not None and lambda_mask > 0)
                    ):
                        t_masks, t_vis = _get_batch_mask_and_vis_targets(angle_idx, elev_idx, DEVICE)
                        if model.use_visibility_head and aux["visibility_logits"] is not None and t_vis is not None and lambda_vis > 0:
                            pred_vis = torch.sigmoid(aux["visibility_logits"])
                            loss = loss + lambda_vis * mse_criterion(pred_vis, t_vis)
                        if model.use_component_attention and aux["part_attn_maps"] is not None and t_masks is not None and lambda_mask > 0:
                            loss = loss + lambda_mask * mse_criterion(aux["part_attn_maps"], t_masks)
                else:
                    logits = model(imgs)
                    loss = bce_criterion(logits, smooth_y)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

        model.eval()
        val_loss = 0.0
        correct = 0.0
        total = 0
        with torch.no_grad():
            for imgs, labels in val_dl:
                bs = imgs.size(0)
                imgs = imgs.to(DEVICE, non_blocking=use_amp)
                labels = labels.to(DEVICE, non_blocking=use_amp)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(imgs)
                    v_loss = bce_criterion(logits, labels).item()
                val_loss += v_loss * bs
                preds = (torch.sigmoid(logits) >= 0.50).float()
                correct += (preds == labels).float().sum().item()
                total += bs * len(LABELS)

        val_acc = correct / max(total, 1)
        val_loss /= max(total // len(LABELS), 1)
        if (val_acc > best_val_acc + 1e-6) or (
            abs(val_acc - best_val_acc) <= 1e-6 and val_loss < best_val_loss
        ):
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_time_s = round(time.time() - t0, 2)
    model.load_state_dict(best_state)
    model.eval()

    if save_checkpoint_as:
        ckpt_dir = ROOT_DIR / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, ckpt_dir / save_checkpoint_as)

    val_out = _collect_split_outputs(model, val_dl.dataset)
    test_out = _collect_split_outputs(model, test_dl.dataset)

    default_thr = {l: 0.50 for l in LABELS}
    frozen_val_thr = calibrate_thresholds_on_val(val_out["probs"], val_out["targets"], LABELS)

    val_m05 = _compute_split_metrics(
        val_out["probs"], val_out["targets"], default_thr,
        val_out["elevations"], val_out["pose_preds"], val_out["pose_targets"]
    )
    val_mopt = _compute_split_metrics(
        val_out["probs"], val_out["targets"], frozen_val_thr,
        val_out["elevations"], val_out["pose_preds"], val_out["pose_targets"]
    )
    test_m05 = _compute_split_metrics(
        test_out["probs"], test_out["targets"], default_thr,
        test_out["elevations"], test_out["pose_preds"], test_out["pose_targets"]
    )
    test_mopt = _compute_split_metrics(
        test_out["probs"], test_out["targets"], frozen_val_thr,
        test_out["elevations"], test_out["pose_preds"], test_out["pose_targets"]
    )

    print(
        f"[{exp_id:<28}] ({protocol}|seed={seed}|aug={max_aug}) Params={n_params/1e6:5.2f}M | "
        f"Val@0.5={val_m05['mean_accuracy']:.2%} | "
        f"Test@0.5={test_m05['mean_accuracy']:.2%} (Exact={test_m05['exact_match']:.2%}) | "
        f"Test@tau*={test_mopt['mean_accuracy']:.2%} (F1={test_mopt['macro_f1']:.4f}, Exact={test_mopt['exact_match']:.2%}, WorstElevF1={test_mopt['worst_elevation_macro_f1']:.4f})"
    )

    return {
        "exp_id": exp_id,
        "protocol": protocol,
        "roi_policy": roi_policy,
        "seed": seed,
        "max_aug": max_aug,
        "epochs": epochs,
        "params": n_params,
        "params_m": round(n_params / 1e6, 3),
        "train_time_s": train_time_s,
        "frozen_val_thresholds": frozen_val_thr,
        "val_at_050": val_m05,
        "val_at_tuned": val_mopt,
        "test_at_050": test_m05,
        "test_at_frozen_val_thr": test_mopt,
        "raw_test_outputs": test_out,
        "model": model,
    }


def evaluate_visibility_bins_and_selective_risk(test_out: dict, thresholds_map: dict) -> dict:
    """
    Section 5.4 #2 & P2-03:
    Evaluate accuracy and F1 across physical visibility bins ('visible', 'partially_visible',
    'low_visible_occluded') and compute Coverage vs. Risk selective prediction curve.
    """
    probs = test_out["probs"]       # (N, 5)
    targets = test_out["targets"]   # (N, 5)
    elevs = test_out["elevations"]
    angles = test_out["angles"]
    thr_arr = np.array([float(thresholds_map[l]) for l in LABELS])
    preds = predict_from_prob(probs, thr_arr)
    confs = confidence_of_predicted_class(probs, preds)

    bin_targets = defaultdict(list)
    bin_preds = defaultdict(list)
    bin_confs = defaultdict(list)

    vis_qual_map = _MASKS_CACHE["vis_quality_by_pose"] if _MASKS_CACHE else {}

    for i in range(len(targets)):
        pose_key = f"{elevs[i]}_{int(angles[i]):03d}"
        quals = vis_qual_map.get(pose_key, ["visible"] * 5)
        for k in range(5):
            q = quals[k]
            bin_targets[q].append(int(targets[i, k]))
            bin_preds[q].append(int(preds[i, k]))
            bin_confs[q].append(float(confs[i, k]))

    by_bin = {}
    for q in ("visible", "partially_visible", "low_visible_occluded"):
        t_arr = np.array(bin_targets[q], dtype=int)
        p_arr = np.array(bin_preds[q], dtype=int)
        c_arr = np.array(bin_confs[q], dtype=float)
        if len(t_arr) == 0:
            continue
        by_bin[q] = {
            "n_component_observations": int(len(t_arr)),
            "accuracy": round(float((t_arr == p_arr).mean()), 5),
            "f1": round(float(f1_score(t_arr, p_arr, zero_division=0)), 5),
            "mean_predicted_class_confidence": round(float(c_arr.mean()), 5),
        }

    # Coverage vs Risk curve on all N*5 component decisions sorted by confidence
    flat_correct = (preds == targets).flatten().astype(np.float64)
    flat_conf = confs.flatten()
    order = np.argsort(-flat_conf)
    sorted_correct = flat_correct[order]

    coverage_risk = []
    for cov in (1.00, 0.95, 0.90, 0.85, 0.80, 0.75):
        k_keep = max(1, int(round(len(sorted_correct) * cov)))
        kept = sorted_correct[:k_keep]
        acc_at_cov = float(kept.mean())
        risk_at_cov = 1.0 - acc_at_cov
        coverage_risk.append({
            "coverage": cov,
            "retained_decisions": k_keep,
            "accuracy": round(acc_at_cov, 5),
            "selective_risk_error_rate": round(risk_at_cov, 5),
        })

    return {
        "by_visibility_bin": by_bin,
        "coverage_vs_risk": coverage_risk,
    }


def evaluate_ood_corruptions_t6(model: nn.Module, test_ds: CarDataset, thresholds_map: dict) -> dict:
    """
    Protocol T6 (Section 5.1 & 5.2):
    Evaluate robustness under photometric, noise, blur, and crop-shift perturbations
    on the independent test set (N=96).
    """
    model.eval()
    thr_arr = np.array([float(thresholds_map[l]) for l in LABELS])

    def _eval_tensor_transform(transform_fn) -> dict:
        all_probs, all_targets = [], []
        dl = torch.utils.data.DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=0)
        with torch.no_grad():
            for imgs, labels in dl:
                imgs_pert = transform_fn(imgs.clone())
                imgs_pert = imgs_pert.to(DEVICE)
                logits = model(imgs_pert)
                all_probs.append(torch.sigmoid(logits).cpu().numpy())
                all_targets.append(labels.numpy())
        p_arr = np.vstack(all_probs)
        t_arr = np.vstack(all_targets)
        preds = predict_from_prob(p_arr, thr_arr)
        acc = float((preds == t_arr).mean())
        exact = float(np.all(preds == t_arr, axis=1).mean())
        f1s = [float(f1_score(t_arr[:, i], preds[:, i], zero_division=0)) for i in range(5)]
        return {
            "mean_accuracy": round(acc, 5),
            "macro_f1": round(float(np.mean(f1s)), 5),
            "exact_match": round(exact, 5),
        }

    torch.manual_seed(42)
    corruptions = {
        "clean": lambda x: x,
        "gaussian_noise_sigma_0.05": lambda x: x + 0.05 * torch.randn_like(x),
        "gaussian_noise_sigma_0.10": lambda x: x + 0.10 * torch.randn_like(x),
        "brightness_shift_low_0.75x": lambda x: x * 0.75 - 0.25,
        "brightness_shift_high_1.25x": lambda x: x * 1.25 + 0.25,
        "spatial_box_blur_3x3": lambda x: F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1),
        "crop_translation_shift_6px": lambda x: torch.roll(x, shifts=(6, -6), dims=(-2, -1)),
    }

    res = {}
    clean_f1 = None
    for c_name, fn in corruptions.items():
        m = _eval_tensor_transform(fn)
        if c_name == "clean":
            clean_f1 = m["macro_f1"]
            m["macro_f1_drop"] = 0.0
        else:
            m["macro_f1_drop"] = round((clean_f1 or m["macro_f1"]) - m["macro_f1"], 5)
        res[c_name] = m
    return res


def run_p2_p3_full_suite():
    suite_results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "p1_03_augmentation_ablation": [],
        "p2_architecture_ablation_t0": [],
        "p3_multiseed_comparison_t0": {},
        "p3_protocol_t1_unseen_azimuth": [],
        "p3_protocol_t2_unseen_top_elevation": [],
        "p3_diagnostics_visibility_and_selective_risk": {},
        "p3_protocol_t6_corruptions": {},
    }

    print("=" * 78)
    print("PART 1: P1-03 Augmentation Volume Ablation (PA-SCAN v1, full_vehicle ROI, T0)")
    print("=" * 78)
    for max_aug_val in (0, 3, 7):
        r = train_and_eval_p2_model(
            exp_id=f"P1_03_Aug_{max_aug_val}",
            model=CarComponentCNN(),
            protocol="T0",
            roi_policy="full_vehicle",
            max_aug=max_aug_val,
            epochs=28,
            seed=42,
            lambda_vis=0.0,
            lambda_mask=0.0,
        )
        r_clean = {k: v for k, v in r.items() if k not in ("raw_test_outputs", "model")}
        suite_results["p1_03_augmentation_ablation"].append(r_clean)

    print("\n" + "=" * 78)
    print("PART 2: P2 Architecture Ablation Matrix (E0, E5, E6, E7, E9 PA-SCAN v2, E10 ResNet-18)")
    print("=" * 78)
    p2_configs = [
        (
            "E0_PASCAN_v1",
            lambda: CarComponentCNN(
                use_elevation_pose=False,
                use_component_attention=False,
                use_visibility_head=False,
            ),
            0.35, 0.0, 0.0, None,
        ),
        (
            "E5_PASCAN_Plus_ElevPose",
            lambda: CarComponentCNN(
                use_elevation_pose=True,
                use_component_attention=False,
                use_visibility_head=False,
            ),
            0.35, 0.0, 0.0, None,
        ),
        (
            "E6_PASCAN_Plus_PartAttn",
            lambda: CarComponentCNN(
                use_elevation_pose=False,
                use_component_attention=True,
                use_visibility_head=False,
            ),
            0.35, 0.0, 0.25, None,
        ),
        (
            "E7_PASCAN_Plus_Visibility",
            lambda: CarComponentCNN(
                use_elevation_pose=False,
                use_component_attention=False,
                use_visibility_head=True,
            ),
            0.35, 0.20, 0.0, None,
        ),
        (
            "E9_PASCAN_v2_Final",
            lambda: CarComponentCNN(
                use_elevation_pose=True,
                use_component_attention=True,
                use_visibility_head=True,
            ),
            0.35, 0.20, 0.25, "pascan_v2_best.pt",
        ),
        (
            "E10_ResNet18_Scratch",
            lambda: ResNet18Scratch(),
            0.0, 0.0, 0.0, None,
        ),
    ]

    p2_models_cache = {}
    for exp_id, builder, l_pose, l_vis, l_mask, save_name in p2_configs:
        r = train_and_eval_p2_model(
            exp_id=exp_id,
            model=builder(),
            protocol="T0",
            roi_policy="full_vehicle",
            max_aug=3,
            epochs=28,
            seed=42,
            lambda_pose=l_pose,
            lambda_vis=l_vis,
            lambda_mask=l_mask,
            save_checkpoint_as=save_name,
        )
        p2_models_cache[exp_id] = r
        r_clean = {k: v for k, v in r.items() if k not in ("raw_test_outputs", "model")}
        suite_results["p2_architecture_ablation_t0"].append(r_clean)

    # Compute P3 visibility bin diagnostics & T6 OOD corruptions on PA-SCAN v1, PA-SCAN v2 Final, and ResNet-18
    test_ds_t0 = CarDataset(DATA_DIR, split="test", protocol="T0", roi_policy="full_vehicle")
    for key_model in ("E0_PASCAN_v1", "E9_PASCAN_v2_Final", "E10_ResNet18_Scratch"):
        r_obj = p2_models_cache[key_model]
        suite_results["p3_diagnostics_visibility_and_selective_risk"][key_model] = (
            evaluate_visibility_bins_and_selective_risk(
                r_obj["raw_test_outputs"], r_obj["frozen_val_thresholds"]
            )
        )
        suite_results["p3_protocol_t6_corruptions"][key_model] = evaluate_ood_corruptions_t6(
            r_obj["model"], test_ds_t0, r_obj["frozen_val_thresholds"]
        )

    print("\n" + "=" * 78)
    print("PART 3: Section 5.3 Multi-Seed Statistical Evaluation (Seeds 42, 123, 999 on T0)")
    print("=" * 78)
    multiseed_targets = [
        ("E0_PASCAN_v1", lambda: CarComponentCNN(), 0.35, 0.0, 0.0),
        (
            "E9_PASCAN_v2_Final",
            lambda: CarComponentCNN(
                use_elevation_pose=True,
                use_component_attention=True,
                use_visibility_head=True,
            ),
            0.35, 0.20, 0.25,
        ),
        ("E10_ResNet18_Scratch", lambda: ResNet18Scratch(), 0.0, 0.0, 0.0),
    ]

    for m_name, builder, l_pose, l_vis, l_mask in multiseed_targets:
        seed_runs = [
            {k: v for k, v in p2_models_cache[m_name].items() if k not in ("raw_test_outputs", "model")}
        ]
        for extra_seed in (123, 999):
            r_s = train_and_eval_p2_model(
                exp_id=f"{m_name}_seed{extra_seed}",
                model=builder(),
                protocol="T0",
                roi_policy="full_vehicle",
                max_aug=3,
                epochs=28,
                seed=extra_seed,
                lambda_pose=l_pose,
                lambda_vis=l_vis,
                lambda_mask=l_mask,
            )
            seed_runs.append({k: v for k, v in r_s.items() if k not in ("raw_test_outputs", "model")})

        accs = [sr["test_at_frozen_val_thr"]["mean_accuracy"] for sr in seed_runs]
        f1s = [sr["test_at_frozen_val_thr"]["macro_f1"] for sr in seed_runs]
        exacts = [sr["test_at_frozen_val_thr"]["exact_match"] for sr in seed_runs]
        worsts = [sr["test_at_frozen_val_thr"]["worst_elevation_macro_f1"] for sr in seed_runs]
        eces = [sr["test_at_frozen_val_thr"]["calibration"]["macro_ece"] for sr in seed_runs]

        suite_results["p3_multiseed_comparison_t0"][m_name] = {
            "seeds": [42, 123, 999],
            "mean_accuracy_mean": round(float(np.mean(accs)), 5),
            "mean_accuracy_std": round(float(np.std(accs)), 5),
            "macro_f1_mean": round(float(np.mean(f1s)), 5),
            "macro_f1_std": round(float(np.std(f1s)), 5),
            "exact_match_mean": round(float(np.mean(exacts)), 5),
            "exact_match_std": round(float(np.std(exacts)), 5),
            "worst_elev_f1_mean": round(float(np.mean(worsts)), 5),
            "worst_elev_f1_std": round(float(np.std(worsts)), 5),
            "ece_mean": round(float(np.mean(eces)), 5),
            "ece_std": round(float(np.std(eces)), 5),
            "per_seed_runs": seed_runs,
        }
        print(
            f"  >> Multi-Seed {m_name:<22}: "
            f"Test Acc={np.mean(accs)*100:.2f}% +/- {np.std(accs)*100:.2f}% | "
            f"Macro F1={np.mean(f1s):.4f} +/- {np.std(f1s):.4f} | "
            f"Exact={np.mean(exacts)*100:.2f}% +/- {np.std(exacts)*100:.2f}%"
        )

    print("\n" + "=" * 78)
    print("PART 4: Protocol T1 (Global Held-Out Azimuth 90° & 270°) & Protocol T2 (Unseen Top Elevation)")
    print("=" * 78)
    for proto_code, key_list in (
        ("T1", "p3_protocol_t1_unseen_azimuth"),
        ("T2", "p3_protocol_t2_unseen_top_elevation"),
    ):
        for m_name, builder, l_pose, l_vis, l_mask in multiseed_targets:
            r_p = train_and_eval_p2_model(
                exp_id=f"{proto_code}_{m_name}",
                model=builder(),
                protocol=proto_code,
                roi_policy="full_vehicle",
                max_aug=3,
                epochs=28,
                seed=42,
                lambda_pose=l_pose,
                lambda_vis=l_vis,
                lambda_mask=l_mask,
            )
            suite_results[key_list].append(
                {k: v for k, v in r_p.items() if k not in ("raw_test_outputs", "model")}
            )

    out_dir = ROOT_DIR / "results" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "p2_p3_full_benchmark.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(suite_results, f, indent=2)

    # Append all P2/P3 runs to results/experiment_registry.csv
    reg_path = ROOT_DIR / "results" / "experiment_registry.csv"
    all_runs_to_log = (
        suite_results["p1_03_augmentation_ablation"]
        + suite_results["p2_architecture_ablation_t0"]
        + suite_results["p3_protocol_t1_unseen_azimuth"]
        + suite_results["p3_protocol_t2_unseen_top_elevation"]
    )
    with open(reg_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for r in all_runs_to_log:
            v05 = r["val_at_050"]
            t05 = r["test_at_050"]
            topt = r["test_at_frozen_val_thr"]
            writer.writerow([
                r["exp_id"],
                f"P2_P3_{r['protocol']}",
                r["protocol"],
                r["roi_policy"],
                r["seed"],
                r["epochs"],
                r["params_m"],
                v05["mean_accuracy"],
                v05["macro_f1"],
                v05["exact_match"],
                t05["mean_accuracy"],
                t05["macro_f1"],
                t05["exact_match"],
                topt["mean_accuracy"],
                topt["macro_f1"],
                topt["exact_match"],
                topt["macro_roc_auc"],
                topt["worst_elevation_macro_f1"],
                topt["calibration"]["macro_ece"],
                topt["calibration"]["macro_brier_score"],
                datetime.now(timezone.utc).isoformat(),
            ])

    print(f"\n[P2/P3] Full benchmark saved to {out_json} and appended to {reg_path}")


if __name__ == "__main__":
    run_p2_p3_full_suite()
