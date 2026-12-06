"""
Paper 2 Verified Cross-Paradigm Benchmark:
  Tier 1: Specialist CNN (PA-SCAN v2, 7.64M)
  Tier 2a: Dual-Encoder Vision-Language Model (CLIP ViT-B/32, 151M: Zero-Shot + Leak-Free Linear Probe)
  Tier 2b: Generative Open-Weight VLM (SmolVLM-500M-Instruct, 500M: Zero-Shot + Leak-Free LoRA)
  Tier 3: Open-Vocabulary Spatial Grounding (Grounding DINO Swin-T OGC, 172M vs. Counterfactual Masks M_k)
  Hybrid: Empirical Visibility-Gated Specialist-VLM Cascade (alpha sweep on real predictions)

Strict Research Integrity Controls (AGENTS.md):
  - ZERO Data Leakage: Every adapted model (CLIP probe, SmolVLM LoRA) is trained STRICTLY on
    the matching protocol train split (T0_train -> T0_test/T6; T1_train -> T1_test; T2_train -> T2_test).
  - Zero-shot models never see any vehicle training images and are evaluated directly across T0/T1/T2/T6.
  - Validation-frozen thresholds (tau*) for all probabilistic models.

Output saved to: results/metrics/paper2_vlm_grounding_verified.json
"""

from __future__ import annotations

import gc
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from torchvision import transforms

ROOT_DIR = Path(__file__).resolve().parents[1]
for p in (str(ROOT_DIR), str(ROOT_DIR / "model")):
    if p not in sys.path:
        sys.path.insert(0, p)

from architecture import LABELS, CarComponentCNN, crop_car_roi
from dataset import CarDataset
from decision_policy import predict_from_prob

PREPROCESS_CNN = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

LABEL_PHRASES = {
    "front_left_door": "front left door",
    "front_right_door": "front right door",
    "rear_left_door": "rear left door",
    "rear_right_door": "rear right door",
    "hood": "hood",
}

GDINO_PROMPTS = {
    "front_left_door": "front left door. car door.",
    "front_right_door": "front right door. car door.",
    "rear_left_door": "rear left door. car door.",
    "rear_right_door": "rear right door. car door.",
    "hood": "car hood. bonnet. engine cover.",
}


# ---------------------------------------------------------------------------
# Shared Evaluation & Diagnostic Metrics (FVR, CFR, FOHR, Occluded F1)
# ---------------------------------------------------------------------------
def compute_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    vis_matrix: np.ndarray | None = None,
    valid_flags: list[bool] | None = None,
) -> dict:
    """Compute Mean Acc, Macro F1, Exact Match, Occluded F1, FVR, CFR, FOHR."""
    n = len(y_true)
    mean_acc = float(np.mean(y_true == y_pred)) * 100.0
    exact_match = float(np.mean(np.all(y_true == y_pred, axis=1))) * 100.0
    macro_f1 = float(np.mean([f1_score(y_true[:, k], y_pred[:, k], zero_division=0) for k in range(5)]))

    # FVR: Format Violation Rate
    if valid_flags is not None:
        fvr = (1.0 - float(np.mean(valid_flags))) * 100.0
    else:
        fvr = 0.0

    # CFR: SO(2) Chirality Flip Rate across pairs (FL=0, FR=1) and (RL=2, RR=3)
    cfr_hits = 0
    cfr_eligible = 0
    for i in range(n):
        for l_idx, r_idx in ((0, 1), (2, 3)):
            if y_true[i, l_idx] != y_true[i, r_idx]:
                cfr_eligible += 1
                if y_pred[i, l_idx] == y_true[i, r_idx] and y_pred[i, r_idx] == y_true[i, l_idx]:
                    cfr_hits += 1
    cfr_all = (cfr_hits / max(1, 2 * n)) * 100.0
    cfr_asym = (cfr_hits / max(1, cfr_eligible)) * 100.0

    # FOHR: False-Open Hallucination Rate P(y_hat=1 | y=0)
    closed_mask = (y_true == 0)
    fohr = (float(np.sum((y_pred == 1) & closed_mask)) / max(1, int(np.sum(closed_mask)))) * 100.0

    # Occluded slice F1 (visibility < 0.25 from physical counterfactual visibility matrix)
    occ_f1 = None
    if vis_matrix is not None:
        occ_mask = vis_matrix < 0.25
        if np.sum(occ_mask) > 0:
            occ_f1 = round(float(f1_score(y_true[occ_mask], y_pred[occ_mask], zero_division=0)), 4)

    return {
        "n": int(n),
        "mean_acc_pct": round(mean_acc, 2),
        "macro_f1": round(macro_f1, 4),
        "exact_match_pct": round(exact_match, 2),
        "occluded_f1": occ_f1,
        "fvr_pct": round(fvr, 2),
        "cfr_pct": round(cfr_all, 2),
        "cfr_asym_pct": round(cfr_asym, 2),
        "fohr_pct": round(fohr, 2),
    }


def load_split_records(protocol: str, split: str, add_noise_sigma: float = 0.0, seed: int = 42):
    """Load cropped 224x224 PIL images, GT labels, metadata, and physical visibility vector."""
    ds = CarDataset(
        str(ROOT_DIR / "dataset" / "raw"),
        split=split,
        protocol=protocol,
        roi_policy="full_vehicle",
        preload_cache=False,
    )
    masks_bundle = torch.load(
        ROOT_DIR / "results" / "manifests" / "pose_part_masks_14x14.pt",
        map_location="cpu",
        weights_only=False,
    )
    norm_vis_by_pose = masks_bundle["norm_vis_by_pose"]
    raw_dir = ROOT_DIR / "dataset" / "raw"
    rng = np.random.default_rng(seed)

    images, labels, vis_rows, meta = [], [], [], []
    for rec in ds.data:
        im = Image.open(raw_dir / rec["file"]).convert("RGB")
        crop = crop_car_roi(im, policy="full_vehicle").resize((224, 224), Image.BILINEAR)
        if add_noise_sigma > 0.0:
            arr = np.asarray(crop, dtype=np.float32) / 255.0
            arr = np.clip(arr + rng.normal(0.0, add_noise_sigma, size=arr.shape).astype(np.float32), 0.0, 1.0)
            crop = Image.fromarray((arr * 255.0).astype(np.uint8))
        images.append(crop)
        labels.append([int(rec["labels"][l]) for l in LABELS])
        pkey = f"{rec['elevation']}_{int(rec['angle']):03d}"
        vis_rows.append(norm_vis_by_pose[pkey].numpy().astype(np.float32))
        meta.append({"file": rec["file"], "elevation": rec["elevation"], "angle": int(rec["angle"]), "pkey": pkey})

    return images, np.array(labels, dtype=int), np.stack(vis_rows, axis=0), meta


def tune_thresholds_on_val(val_probs: np.ndarray, val_true: np.ndarray) -> np.ndarray:
    grid = np.linspace(0.15, 0.85, 71)
    best_thrs = []
    for k in range(5):
        best_t, best_f1 = 0.50, -1.0
        for t in grid:
            f1 = f1_score(val_true[:, k], (val_probs[:, k] >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        best_thrs.append(best_t)
    return np.array(best_thrs, dtype=np.float32)


def clear_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


# ---------------------------------------------------------------------------
# Stage A: Specialist PA-SCAN v2 Diagnostics (T0, T6 + verified T1/T2 from benchmark)
# ---------------------------------------------------------------------------
def run_pascan_diagnostics(device: torch.device):
    print("\n[Stage A] PA-SCAN v2 Specialist Diagnostics...")
    ckpt_path = ROOT_DIR / "checkpoints" / "pascan_v2_best.pt"
    model = CarComponentCNN(
        use_elevation_pose=True,
        use_component_attention=True,
        use_visibility_head=True,
    )
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    model = model.to(device).eval()

    p2 = json.loads((ROOT_DIR / "results" / "metrics" / "p2_p3_full_benchmark.json").read_text(encoding="utf-8"))
    e9 = next(r for r in p2["p2_architecture_ablation_t0"] if r["exp_id"] == "E9_PASCAN_v2_Final")
    thr_map = e9.get("val_tuned_thresholds", {l: 0.50 for l in LABELS})
    thrs = np.array([float(thr_map[l]) for l in LABELS], dtype=np.float32)

    out = {}
    cached_t0 = {}
    for tag, proto, sigma in (("T0", "T0", 0.0), ("T6_noise010", "T0", 0.10)):
        imgs, y_true, vis_gt, _ = load_split_records(proto, "test", add_noise_sigma=sigma, seed=42)
        probs_all, vis_all = [], []
        with torch.no_grad():
            for im in imgs:
                t_in = PREPROCESS_CNN(im).unsqueeze(0).to(device)
                logits, aux = model(t_in, return_aux=True)
                probs_all.append(torch.sigmoid(logits).squeeze(0).cpu().numpy())
                vis_all.append(torch.sigmoid(aux["visibility_logits"]).squeeze(0).cpu().numpy())
        probs = np.stack(probs_all)
        vis_pred = np.stack(vis_all)
        preds = (probs >= thrs[None, :]).astype(int)
        out[tag] = compute_diagnostics(y_true, preds, vis_gt)
        if tag == "T0":
            cached_t0 = {"y_true": y_true, "probs": probs, "vis_pred": vis_pred, "vis_gt": vis_gt, "preds": preds, "thrs": thrs}
        print(f"  PA-SCAN v2 [{tag}]: Acc={out[tag]['mean_acc_pct']}% F1={out[tag]['macro_f1']} "
              f"Ex={out[tag]['exact_match_pct']}% CFR={out[tag]['cfr_pct']}% FOHR={out[tag]['fohr_pct']}%")

    del model
    clear_cuda()
    return out, cached_t0


# ---------------------------------------------------------------------------
# Stage B: Zero-Shot Grounding DINO Swin-T vs Counterfactual Part Masks M_k
# ---------------------------------------------------------------------------
def run_grounding_dino_benchmark(device: torch.device):
    print("\n[Stage B] Zero-Shot Grounding DINO (IDEA-Research/grounding-dino-tiny) vs Counterfactual Masks...")
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    model_id = "IDEA-Research/grounding-dino-tiny"
    clear_cuda()
    processor = AutoProcessor.from_pretrained(model_id)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())

    masks_bundle = torch.load(
        ROOT_DIR / "results" / "manifests" / "pose_part_masks_14x14.pt",
        map_location="cpu",
        weights_only=False,
    )
    pose_masks_224 = masks_bundle["pose_masks_224"]
    imgs, y_true, vis_gt, meta = load_split_records("T0", "test")

    # Warmup
    with torch.no_grad():
        inp = processor(images=imgs[0], text="car door.", return_tensors="pt").to(device)
        if dtype == torch.float16:
            inp["pixel_values"] = inp["pixel_values"].half()
        _ = model(**inp)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    per_comp_ious = {l: [] for l in LABELS}
    per_comp_hit50 = {l: [] for l in LABELS}
    per_comp_hit25 = {l: [] for l in LABELS}
    per_comp_detected = {l: [] for l in LABELS}
    vis_ious, occ_ious = [], []
    query_times_ms = []

    # Also test zero-shot state classification with open-component prompts
    zs_open_preds = np.zeros_like(y_true)

    with torch.no_grad():
        for i, im in enumerate(imgs):
            pkey = meta[i]["pkey"]
            gt_masks = pose_masks_224[pkey].numpy()  # (5, 224, 224) float32 in [0, 1]
            for k, lbl in enumerate(LABELS):
                prompt = GDINO_PROMPTS[lbl]
                t0 = time.perf_counter()
                inputs = processor(images=im, text=prompt, return_tensors="pt").to(device)
                if dtype == torch.float16:
                    inputs["pixel_values"] = inputs["pixel_values"].half()
                outputs = model(**inputs)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                query_times_ms.append((time.perf_counter() - t0) * 1000.0)

                res = processor.post_process_grounded_object_detection(
                    outputs,
                    inputs["input_ids"],
                    threshold=0.25,
                    text_threshold=0.20,
                    target_sizes=[(224, 224)],
                )[0]
                boxes = res["boxes"].detach().cpu().numpy()
                scores = res["scores"].detach().cpu().numpy()

                # Zero-shot presence heuristic (score >= 0.35)
                if len(scores) > 0 and float(scores.max()) >= 0.35:
                    zs_open_preds[i, k] = 1

                # Spatial grounding IoU against binarized counterfactual mask M_k (for OPEN parts with nonzero mask)
                if y_true[i, k] == 1:
                    gt_bin = (gt_masks[k] >= 0.20).astype(np.uint8)
                    if gt_bin.sum() >= 10:
                        detected = len(boxes) > 0
                        per_comp_detected[lbl].append(1.0 if detected else 0.0)
                        best_iou = 0.0
                        if detected:
                            # Evaluate top-1 highest-confidence box
                            top_idx = int(np.argmax(scores))
                            x1, y1, x2, y2 = boxes[top_idx]
                            x1 = int(np.clip(np.floor(x1), 0, 223))
                            y1 = int(np.clip(np.floor(y1), 0, 223))
                            x2 = int(np.clip(np.ceil(x2), 1, 224))
                            y2 = int(np.clip(np.ceil(y2), 1, 224))
                            box_mask = np.zeros((224, 224), dtype=np.uint8)
                            box_mask[y1:y2, x1:x2] = 1
                            inter = float(np.logical_and(box_mask, gt_bin).sum())
                            union = float(np.logical_or(box_mask, gt_bin).sum())
                            best_iou = inter / (union + 1e-6)
                        per_comp_ious[lbl].append(best_iou)
                        per_comp_hit50[lbl].append(1.0 if best_iou >= 0.50 else 0.0)
                        per_comp_hit25[lbl].append(1.0 if best_iou >= 0.25 else 0.0)
                        if vis_gt[i, k] >= 0.25:
                            vis_ious.append(best_iou)
                        else:
                            occ_ious.append(best_iou)

    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    all_ious = [v for lst in per_comp_ious.values() for v in lst]
    all_hit50 = [v for lst in per_comp_hit50.values() for v in lst]
    all_hit25 = [v for lst in per_comp_hit25.values() for v in lst]
    all_det = [v for lst in per_comp_detected.values() for v in lst]

    per_query_ms = float(np.mean(query_times_ms))
    per_frame_5q_ms = per_query_ms * 5.0
    zs_diag = compute_diagnostics(y_true, zs_open_preds, vis_gt)

    res_out = {
        "model_id": model_id,
        "params": int(n_params),
        "precision": "FP16" if dtype == torch.float16 else "FP32",
        "peak_vram_mb": round(float(peak_vram_mb), 2),
        "latency_per_query_ms": round(per_query_ms, 2),
        "latency_per_frame_5queries_ms": round(per_frame_5q_ms, 2),
        "fps_5queries": round(1000.0 / per_frame_5q_ms, 2),
        "n_open_mask_instances": len(all_ious),
        "overall_mask_miou": round(float(np.mean(all_ious)) * 100.0, 2),
        "overall_hit_at_050_pct": round(float(np.mean(all_hit50)) * 100.0, 2),
        "overall_hit_at_025_pct": round(float(np.mean(all_hit25)) * 100.0, 2),
        "overall_detection_rate_pct": round(float(np.mean(all_det)) * 100.0, 2),
        "visible_slice_miou_pct": round(float(np.mean(vis_ious)) * 100.0, 2) if vis_ious else 0.0,
        "occluded_slice_miou_pct": round(float(np.mean(occ_ious)) * 100.0, 2) if occ_ious else 0.0,
        "per_component_miou_pct": {l: round(float(np.mean(per_comp_ious[l])) * 100.0, 2) for l in LABELS},
        "zero_shot_presence_diagnostics_t0": zs_diag,
    }
    print(f"  Grounding DINO: mIoU={res_out['overall_mask_miou']}% Hit@0.5={res_out['overall_hit_at_050_pct']}% "
          f"Hit@0.25={res_out['overall_hit_at_025_pct']}% DetRate={res_out['overall_detection_rate_pct']}% "
          f"Lat(5q)={res_out['latency_per_frame_5queries_ms']}ms VRAM={res_out['peak_vram_mb']}MB")

    del model, processor
    clear_cuda()
    return res_out


# ---------------------------------------------------------------------------
# Stage C: CLIP ViT-B/32 (Zero-Shot + Strictly Leak-Free Linear Probes on T0/T1/T2/T6)
# ---------------------------------------------------------------------------
def run_clip_benchmark(device: torch.device):
    print("\n[Stage C] CLIP ViT-B/32 (openai/clip-vit-base-patch32: Zero-Shot + Leak-Free Probes)...")
    from transformers import CLIPModel, CLIPProcessor

    model_id = "openai/clip-vit-base-patch32"
    clear_cuda()
    processor = CLIPProcessor.from_pretrained(model_id)
    model = CLIPModel.from_pretrained(model_id).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())

    # Pre-encode paired open/closed text prompts for zero-shot
    open_texts = [f"a photo of a car with the {LABEL_PHRASES[l]} open" for l in LABELS]
    closed_texts = [f"a photo of a car with the {LABEL_PHRASES[l]} closed" for l in LABELS]
    with torch.no_grad():
        t_open_in = processor(text=open_texts, return_tensors="pt", padding=True).to(device)
        t_closed_in = processor(text=closed_texts, return_tensors="pt", padding=True).to(device)
        out_o = model.get_text_features(**t_open_in)
        out_c = model.get_text_features(**t_closed_in)
        e_open = out_o.pooler_output if hasattr(out_o, "pooler_output") else out_o
        e_closed = out_c.pooler_output if hasattr(out_c, "pooler_output") else out_c
        e_open = e_open / e_open.norm(dim=-1, keepdim=True)
        e_closed = e_closed / e_closed.norm(dim=-1, keepdim=True)
        logit_scale = model.logit_scale.exp().item()

    def encode_images(imgs: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        feats = []
        with torch.no_grad():
            for i in range(0, len(imgs), batch_size):
                batch = imgs[i : i + batch_size]
                inp = processor(images=batch, return_tensors="pt").to(device)
                out_v = model.get_image_features(**inp)
                v = out_v.pooler_output if hasattr(out_v, "pooler_output") else out_v
                v = v / v.norm(dim=-1, keepdim=True)
                feats.append(v.cpu().numpy())
        return np.concatenate(feats, axis=0)

    # Latency benchmark (single frame)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sample_im = load_split_records("T0", "test")[0][0]
    with torch.no_grad():
        for _ in range(15):
            inp = processor(images=sample_im, return_tensors="pt").to(device)
            _ = model.get_image_features(**inp)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        lats = []
        for _ in range(80):
            t0 = time.perf_counter()
            inp = processor(images=sample_im, return_tensors="pt").to(device)
            _ = model.get_image_features(**inp)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            lats.append((time.perf_counter() - t0) * 1000.0)
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    lat_ms = float(np.mean(lats))

    # Zero-shot across T0, T1, T2, T6
    zs_results = {}
    probe_results = {}
    probe_t0_probs = None

    e_o_np = e_open.cpu().numpy()
    e_c_np = e_closed.cpu().numpy()

    for proto in ("T0", "T1", "T2"):
        tr_imgs, tr_y, _, _ = load_split_records(proto, "train")
        va_imgs, va_y, _, _ = load_split_records(proto, "val")
        te_imgs, te_y, te_vis, _ = load_split_records(proto, "test")

        X_tr = encode_images(tr_imgs)
        X_va = encode_images(va_imgs)
        X_te = encode_images(te_imgs)

        # Zero-shot prediction on test
        sim_o = (X_te @ e_o_np.T) * logit_scale
        sim_c = (X_te @ e_c_np.T) * logit_scale
        zs_probs = 1.0 / (1.0 + np.exp(-(sim_o - sim_c)))
        zs_preds = (zs_probs >= 0.50).astype(int)
        zs_results[proto] = compute_diagnostics(te_y, zs_preds, te_vis)
        print(f"  CLIP Zero-Shot [{proto}]: Acc={zs_results[proto]['mean_acc_pct']}% F1={zs_results[proto]['macro_f1']} "
              f"CFR={zs_results[proto]['cfr_pct']}% FOHR={zs_results[proto]['fohr_pct']}%")

        # Strictly leak-free Linear Probe trained on proto_train, thresholds frozen on proto_val
        clfs = []
        va_probs = np.zeros_like(va_y, dtype=np.float32)
        te_probs = np.zeros_like(te_y, dtype=np.float32)
        for k in range(5):
            clf = LogisticRegression(C=10.0, max_iter=1000, random_state=42)
            clf.fit(X_tr, tr_y[:, k])
            clfs.append(clf)
            va_probs[:, k] = clf.predict_proba(X_va)[:, 1]
            te_probs[:, k] = clf.predict_proba(X_te)[:, 1]
        thrs = tune_thresholds_on_val(va_probs, va_y)
        te_preds = (te_probs >= thrs[None, :]).astype(int)
        probe_results[proto] = compute_diagnostics(te_y, te_preds, te_vis)
        print(f"  CLIP Probe     [{proto}]: Acc={probe_results[proto]['mean_acc_pct']}% F1={probe_results[proto]['macro_f1']} "
              f"Ex={probe_results[proto]['exact_match_pct']}% CFR={probe_results[proto]['cfr_pct']}%")

        if proto == "T0":
            probe_t0_probs = te_probs
            # Also evaluate T0 zero-shot and T0-trained probe on T6 noise
            t6_imgs, t6_y, t6_vis, _ = load_split_records("T0", "test", add_noise_sigma=0.10, seed=42)
            X_t6 = encode_images(t6_imgs)
            sim_o6 = (X_t6 @ e_o_np.T) * logit_scale
            sim_c6 = (X_t6 @ e_c_np.T) * logit_scale
            zs_preds6 = (sim_o6 >= sim_c6).astype(int)
            zs_results["T6_noise010"] = compute_diagnostics(t6_y, zs_preds6, t6_vis)

            t6_probs = np.stack([clfs[k].predict_proba(X_t6)[:, 1] for k in range(5)], axis=1)
            t6_preds = (t6_probs >= thrs[None, :]).astype(int)
            probe_results["T6_noise010"] = compute_diagnostics(t6_y, t6_preds, t6_vis)
            print(f"  CLIP Probe     [T6]: Acc={probe_results['T6_noise010']['mean_acc_pct']}% F1={probe_results['T6_noise010']['macro_f1']}")

    del model, processor
    clear_cuda()
    return {
        "model_id": model_id,
        "params": int(n_params),
        "precision": "FP32",
        "peak_vram_mb": round(float(peak_vram_mb), 2),
        "latency_ms": round(lat_ms, 2),
        "fps": round(1000.0 / lat_ms, 1),
        "zero_shot": zs_results,
        "linear_probe": probe_results,
    }, probe_t0_probs


# ---------------------------------------------------------------------------
# Stage D: Generative Open-Weight VLM (SmolVLM-500M-Instruct: Zero-Shot + LoRA)
# ---------------------------------------------------------------------------
VLM_PROMPT = (
    "Inspect this vehicle and report the binary state (1=open, 0=closed) of all 5 components "
    "as a single compact JSON object with keys FL, FR, RL, RR, HOOD. "
    "Example: {\"FL\":0,\"FR\":1,\"RL\":0,\"RR\":0,\"HOOD\":1}"
)


def labels_to_json(lbl_vec: np.ndarray) -> str:
    return (
        f'{{"FL":{int(lbl_vec[0])},"FR":{int(lbl_vec[1])},'
        f'"RL":{int(lbl_vec[2])},"RR":{int(lbl_vec[3])},"HOOD":{int(lbl_vec[4])}}}'
    )


def parse_vlm_output(text: str) -> tuple[np.ndarray, bool]:
    """Strict schema parser returning (pred_vec[5], is_valid_format)."""
    # Try strict JSON extraction first
    m = re.search(r"\{[^{}]*\}", text)
    if m:
        try:
            obj = json.loads(m.group(0))
            keys = ("FL", "FR", "RL", "RR", "HOOD")
            if all(k in obj and obj[k] in (0, 1, "0", "1", True, False) for k in keys):
                vec = np.array([int(obj[k]) for k in keys], dtype=int)
                return vec, True
        except Exception:
            pass
    # Fallback regex for partial salvage (marked as format violation: valid=False)
    vec = np.zeros(5, dtype=int)
    for idx, k in enumerate(("FL", "FR", "RL", "RR", "HOOD")):
        mk = re.search(rf'"{k}"\s*:\s*([01])', text)
        if mk:
            vec[idx] = int(mk.group(1))
    return vec, False


def eval_smolvlm_split(
    model,
    processor,
    imgs: list[Image.Image],
    y_true: np.ndarray,
    vis_gt: np.ndarray,
    device: torch.device,
    batch_size: int = 8,
    measure_single_latency: bool = False,
):
    preds, valids = [], []
    sample_outputs = []
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": VLM_PROMPT}]}]
    prompt_str = processor.apply_chat_template(messages, add_generation_prompt=True)

    # Left-padding required for batched causal generation
    orig_side = processor.tokenizer.padding_side
    processor.tokenizer.padding_side = "left"
    model.eval()

    mean_lat_ms, mean_tpot_ms, mean_tok = None, None, None
    with torch.no_grad():
        if measure_single_latency:
            lats, tpots, toks = [], [], []
            for im in imgs[:12]:
                inp1 = processor(text=prompt_str, images=[im], return_tensors="pt").to(device)
                if "pixel_values" in inp1 and hasattr(model, "dtype"):
                    inp1["pixel_values"] = inp1["pixel_values"].to(dtype=model.dtype)
                t0 = time.perf_counter()
                g1 = model.generate(**inp1, max_new_tokens=32, do_sample=False)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                dt = (time.perf_counter() - t0) * 1000.0
                nt = max(1, int(g1.shape[1] - inp1["input_ids"].shape[1]))
                lats.append(dt)
                tpots.append(dt / nt)
                toks.append(nt)
            mean_lat_ms = round(float(np.mean(lats)), 1)
            mean_tpot_ms = round(float(np.mean(tpots)), 2)
            mean_tok = round(float(np.mean(toks)), 1)

        for start in range(0, len(imgs), batch_size):
            batch_imgs = imgs[start : start + batch_size]
            batch_texts = [prompt_str] * len(batch_imgs)
            inputs = processor(
                text=batch_texts,
                images=[[im] for im in batch_imgs],
                padding=True,
                return_tensors="pt",
            ).to(device)
            if "pixel_values" in inputs and hasattr(model, "dtype"):
                inputs["pixel_values"] = inputs["pixel_values"].to(dtype=model.dtype)
            in_len = inputs["input_ids"].shape[1]
            gen_ids = model.generate(
                **inputs,
                max_new_tokens=32,
                do_sample=False,
            )
            for b in range(len(batch_imgs)):
                new_tokens = gen_ids[b, in_len:]
                txt = processor.decode(new_tokens, skip_special_tokens=True).strip()
                if len(sample_outputs) < 2:
                    sample_outputs.append(txt[:160])
                vec, ok = parse_vlm_output(txt)
                preds.append(vec)
                valids.append(ok)

    processor.tokenizer.padding_side = orig_side
    y_pred = np.stack(preds, axis=0)
    diag = compute_diagnostics(y_true, y_pred, vis_gt, valid_flags=valids)
    diag["sample_outputs"] = sample_outputs
    if mean_lat_ms is not None:
        diag["mean_latency_ms"] = mean_lat_ms
        diag["mean_tpot_ms"] = mean_tpot_ms
        diag["mean_output_tokens"] = mean_tok
    return diag, y_pred


def train_smolvlm_lora(base_model_id: str, processor, proto: str, device: torch.device, epochs: int = 3):
    """Strictly leak-free LoRA SFT with assistant-only loss masking on proto_train."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText

    clear_cuda()
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    model = AutoModelForImageTextToText.from_pretrained(base_model_id, torch_dtype=dtype).to(device)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    tr_imgs, tr_y, _, _ = load_split_records(proto, "train")
    prompt_msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": VLM_PROMPT}]}]
    prompt_only = processor.apply_chat_template(prompt_msgs, add_generation_prompt=True)
    # Prompt token length is constant across all 224x224 single-tile images!
    prompt_len = processor(text=prompt_only, images=[tr_imgs[0]], return_tensors="pt")["input_ids"].shape[1]

    orig_side = processor.tokenizer.padding_side
    processor.tokenizer.padding_side = "right"
    pad_id = processor.tokenizer.pad_token_id

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=0.01)
    model.train()

    batch_size = 4
    grad_accum = 2  # effective batch size = 8
    t_train_start = time.perf_counter()
    rng = np.random.default_rng(42)

    for ep in range(epochs):
        order = rng.permutation(len(tr_imgs))
        optimizer.zero_grad(set_to_none=True)
        ep_loss = 0.0
        n_batches = 0
        for step, start in enumerate(range(0, len(order), batch_size)):
            idxs = order[start : start + batch_size]
            b_imgs = [[tr_imgs[int(i)]] for i in idxs]
            b_texts = []
            for i in idxs:
                ans = labels_to_json(tr_y[int(i)])
                full_msgs = [
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": VLM_PROMPT}]},
                    {"role": "assistant", "content": [{"type": "text", "text": ans}]},
                ]
                b_texts.append(processor.apply_chat_template(full_msgs, add_generation_prompt=False))

            inp_full = processor(text=b_texts, images=b_imgs, padding=True, return_tensors="pt").to(device)
            if "pixel_values" in inp_full:
                inp_full["pixel_values"] = inp_full["pixel_values"].to(dtype=dtype)

            # Response-only loss masking (Eq. sft_mask): ignore prompt, image, and pad tokens (-100)
            labels = inp_full["input_ids"].clone()
            labels[:, :prompt_len] = -100
            if pad_id is not None:
                labels[labels == pad_id] = -100

            out = model(**inp_full, labels=labels)
            loss = out.loss / grad_accum
            loss.backward()
            ep_loss += float(out.loss.detach().cpu())
            n_batches += 1

            if (step + 1) % grad_accum == 0 or (start + batch_size) >= len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        print(f"    SmolVLM LoRA [{proto}] Epoch {ep+1}/{epochs} avg_loss={ep_loss/max(1,n_batches):.4f}", flush=True)

    processor.tokenizer.padding_side = orig_side
    train_sec = round(time.perf_counter() - t_train_start, 1)
    return model, trainable, total, train_sec


def run_smolvlm_benchmark(device: torch.device):
    print("\n[Stage D] Generative VLM (HuggingFaceTB/SmolVLM-500M-Instruct: Zero-Shot + Leak-Free LoRA)...")
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model_id = "HuggingFaceTB/SmolVLM-500M-Instruct"
    clear_cuda()
    processor = AutoProcessor.from_pretrained(model_id)
    if hasattr(processor, "image_processor") and hasattr(processor.image_processor, "do_image_splitting"):
        processor.image_processor.do_image_splitting = False

    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    base_model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
    n_params = sum(p.numel() for p in base_model.parameters())

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    zs_results = {}
    for tag, proto, sigma in (("T0", "T0", 0.0), ("T1", "T1", 0.0), ("T2", "T2", 0.0), ("T6_noise010", "T0", 0.10)):
        imgs, y_true, vis_gt, _ = load_split_records(proto, "test", add_noise_sigma=sigma, seed=42)
        diag, _ = eval_smolvlm_split(
            base_model, processor, imgs, y_true, vis_gt, device,
            batch_size=8, measure_single_latency=(tag == "T0"),
        )
        zs_results[tag] = diag
        print(f"  SmolVLM Zero-Shot [{tag:11s}]: Acc={diag['mean_acc_pct']}% F1={diag['macro_f1']} "
              f"FVR={diag['fvr_pct']}% CFR={diag['cfr_pct']}% FOHR={diag['fohr_pct']}% "
              f"Sample={diag['sample_outputs'][0][:65]!r}", flush=True)

    zs_peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    del base_model
    clear_cuda()

    lora_results = {}
    lora_t0_preds = None
    lora_meta = {}
    for proto, epochs in (("T0", 3), ("T1", 2), ("T2", 2)):
        lora_model, n_train, n_tot, tr_sec = train_smolvlm_lora(model_id, processor, proto, device, epochs=epochs)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        imgs, y_true, vis_gt, _ = load_split_records(proto, "test")
        diag, preds = eval_smolvlm_split(
            lora_model, processor, imgs, y_true, vis_gt, device,
            batch_size=8, measure_single_latency=(proto == "T0"),
        )
        lora_peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
        diag["train_time_sec"] = tr_sec
        diag["epochs"] = epochs
        lora_results[proto] = diag
        if proto == "T0":
            lora_meta = {
                "trainable_params": int(n_train),
                "total_params": int(n_tot),
                "trainable_pct": round(100.0 * n_train / n_tot, 2),
                "inference_peak_vram_mb": round(float(lora_peak_vram_mb), 2),
            }
        print(f"  SmolVLM LoRA      [{proto:11s}]: Acc={diag['mean_acc_pct']}% F1={diag['macro_f1']} "
              f"Ex={diag['exact_match_pct']}% FVR={diag['fvr_pct']}% CFR={diag['cfr_pct']}% "
              f"Sample={diag['sample_outputs'][0][:65]!r}", flush=True)

        if proto == "T0":
            lora_t0_preds = preds
            t6_imgs, t6_y, t6_vis, _ = load_split_records("T0", "test", add_noise_sigma=0.10, seed=42)
            diag6, _ = eval_smolvlm_split(lora_model, processor, t6_imgs, t6_y, t6_vis, device, batch_size=8)
            lora_results["T6_noise010"] = diag6
            print(f"  SmolVLM LoRA      [T6_noise010]: Acc={diag6['mean_acc_pct']}% F1={diag6['macro_f1']} FVR={diag6['fvr_pct']}%", flush=True)

        del lora_model
        clear_cuda()

    return {
        "model_id": model_id,
        "params": int(n_params),
        "precision": "BF16" if dtype == torch.bfloat16 else "FP16",
        "zero_shot_peak_vram_mb": round(float(zs_peak_vram_mb), 2),
        "lora_meta": lora_meta,
        "zero_shot": zs_results,
        "lora_sft": lora_results,
    }, lora_t0_preds


# ---------------------------------------------------------------------------
# Stage E: Empirical Visibility-Gated Hybrid Cascade Sweep on Real T0 Predictions
# ---------------------------------------------------------------------------
def run_cascade_sweep(cached_t0: dict, lora_t0_preds: np.ndarray, vlm_lat_ms: float, cnn_lat_ms: float = 6.01):
    print("\n[Stage E] Empirical Visibility-Gated Hybrid Cascade Sweep (T0, N=96)...")
    y_true = cached_t0["y_true"]
    cnn_probs = cached_t0["probs"]
    cnn_preds = cached_t0["preds"]
    vis_pred = cached_t0["vis_pred"]
    vis_gt = cached_t0["vis_gt"]
    thrs = cached_t0["thrs"]

    # Rank each frame by escalation priority: lowest predicted visibility OR smallest decision margin
    min_vis = np.min(vis_pred, axis=1)
    min_margin = np.min(np.abs(cnn_probs - thrs[None, :]), axis=1)
    # Combined normalized risk score (higher = more uncertain/occluded -> escalate first)
    risk_score = (1.0 - min_vis) + (1.0 - np.clip(min_margin * 2.0, 0.0, 1.0))
    order = np.argsort(-risk_score)  # descending risk

    sweep = []
    n = len(y_true)
    for alpha in (0.00, 0.10, 0.15, 0.25, 0.50, 1.00):
        k_esc = int(round(alpha * n))
        esc_idx = set(order[:k_esc].tolist())
        # Two cascade policies:
        # (1) Replace: escalated frames use VLM output directly
        # (2) Ensemble/Tie-break: escalated frames average CNN prediction with VLM only on low-margin components
        preds_replace = cnn_preds.copy()
        preds_vis_only = cnn_preds.copy()
        for i in esc_idx:
            preds_replace[i] = lora_t0_preds[i]
            # Selective component override: only override components with low predicted visibility or tight margin
            for c in range(5):
                if vis_pred[i, c] < 0.30 or abs(cnn_probs[i, c] - thrs[c]) < 0.20:
                    preds_vis_only[i, c] = lora_t0_preds[i, c]

        d_rep = compute_diagnostics(y_true, preds_replace, vis_gt)
        d_sel = compute_diagnostics(y_true, preds_vis_only, vis_gt)
        exp_lat = cnn_lat_ms + alpha * vlm_lat_ms
        row = {
            "alpha": alpha,
            "n_escalated": k_esc,
            "expected_latency_ms": round(exp_lat, 2),
            "effective_fps": round(1000.0 / exp_lat, 1),
            "full_frame_override": d_rep,
            "component_selective_override": d_sel,
        }
        sweep.append(row)
        print(f"  alpha={alpha:.2f} (n={k_esc:2d}) | Lat={exp_lat:6.1f}ms ({row['effective_fps']:5.1f} FPS) | "
              f"FullOverride Acc={d_rep['mean_acc_pct']}% F1={d_rep['macro_f1']} | "
              f"CompSelect Acc={d_sel['mean_acc_pct']}% F1={d_sel['macro_f1']} OccF1={d_sel['occluded_f1']}")
    return sweep


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Paper 2 Real Cross-Paradigm Benchmark on: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")

    pascan_diag, cached_t0 = run_pascan_diagnostics(device)
    gdino_res = run_grounding_dino_benchmark(device)
    clip_res, _ = run_clip_benchmark(device)
    smolvlm_res, lora_t0_preds = run_smolvlm_benchmark(device)
    cascade_res = run_cascade_sweep(
        cached_t0,
        lora_t0_preds,
        vlm_lat_ms=smolvlm_res["lora_sft"]["T0"]["mean_latency_ms"],
        cnn_lat_ms=6.01,
    )

    out = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "pascan_v2_diagnostics": pascan_diag,
        "grounding_dino_swint": gdino_res,
        "clip_vit_b32": clip_res,
        "smolvlm_500m_instruct": smolvlm_res,
        "empirical_visibility_gated_cascade_t0": cascade_res,
    }
    out_path = ROOT_DIR / "results" / "metrics" / "paper2_vlm_grounding_verified.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved verified Paper 2 metrics to: {out_path}")


if __name__ == "__main__":
    main()
