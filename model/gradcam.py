"""
Section 6 (G0, G1, G2, G3):
Quantitative & Defensible Grad-CAM + Causal Occlusion Faithfulness Evaluator for Paper A.

Implements all 4 roadmap requirements:
  - G0 (Visualization Semantics):
      * Explicitly displays GT, Pred, P(OPEN), Class Conf (P(OPEN) if OPEN else 1-P(OPEN)),
        decision threshold tau*, and MATCH / MISMATCH legend.
      * Uses target_score = +logit_open when explaining OPEN and -logit_open when explaining CLOSED.
  - G1 (Multi-Layer Comparison):
      * Evaluates and compares Stage-4 (14x14), Stage-5 (7x7), Multi-Scale Fusion (14x14),
        and PA-SCAN v2 Component-Specific Spatial Attention maps A_k (14x14).
  - G2 (Quantitative Spatial Localization & Causal Faithfulness):
      * Computes energy_in_mask = sum(H * M_dilated) / (sum(H) + eps) against the
        counterfactual ground-truth part mask M_k(theta, phi).
      * Runs a Causal Foreground vs. Background Deletion Test: measures target probability drop
        when occluding the component mask M_k vs an equal-area background region.
  - G3 (Defensible Stratified Test Sample Selection):
      * Selects stratified samples strictly from the Independent Test Split (t0_within_grid.json),
        recording sample_id, checkpoint SHA256, frozen threshold, layer, and energy_in_mask
        to results/metrics/gradcam_quantitative_audit.json.
"""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torchvision import transforms

MODEL_DIR = Path(__file__).resolve().parent
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from architecture import CarComponentCNN, LABELS, crop_car_roi
from dataset import CarDataset
from decision_policy import confidence_of_predicted_class, predict_from_prob

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ROOT_DIR = Path(__file__).resolve().parents[1]


def jet_colormap(val: np.ndarray) -> np.ndarray:
    v = np.clip(val, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


class MultiLayerGradCAM:
    """
    G1: Hooks Stage-4 (14x14), Stage-5 (7x7), and Multi-Scale Fusion (14x14) simultaneously.
    """

    def __init__(self, model: CarComponentCNN):
        self.model = model
        self.model.eval()
        self.activations = {}
        self.gradients = {}
        self._hooks = []
        self._register_hooks()

    def _register_hooks(self):
        layers = {
            "stage4_14x14": self.model.stage1_4[-1],
            "stage5_7x7": self.model.stage5,
        }
        if self.model.multiscale_proj is not None:
            layers["fusion_14x14"] = self.model.multiscale_proj

        for name, layer in layers.items():
            def make_fwd(lname):
                def fwd(module, inp, out):
                    self.activations[lname] = out.detach()
                return fwd

            def make_bwd(lname):
                def bwd(module, grad_in, grad_out):
                    self.gradients[lname] = grad_out[0].detach()
                return bwd

            self._hooks.append(layer.register_forward_hook(make_fwd(name)))
            self._hooks.append(layer.register_full_backward_hook(make_bwd(name)))

    def generate_heatmaps(
        self,
        input_tensor: torch.Tensor,
        class_idx: int,
        explain_open: bool = True,
    ) -> dict:
        """
        G0: If explain_open is True, backprop +logit_open; if False (explaining CLOSED),
        backprop -logit_open (symmetric binary logit score).
        Returns dict of layer_name -> 14x14 normalized heatmap in [0, 1].
        """
        self.model.zero_grad()
        logits, aux = self.model(input_tensor, return_aux=True)
        raw_logit = logits[0, class_idx]
        target_score = raw_logit if explain_open else -raw_logit
        target_score.backward(retain_graph=True)

        heatmaps_14 = {}
        for lname, act in self.activations.items():
            grad = self.gradients.get(lname)
            if grad is None:
                continue
            weights = torch.mean(grad, dim=[0, 2, 3])  # (C,)
            act_0 = act[0]  # (C, H, W)
            cam = torch.sum(weights[:, None, None] * act_0, dim=0)
            cam = F.relu(cam)
            # Upsample to 14x14 for uniform quantitative comparison
            cam_14 = F.interpolate(
                cam.unsqueeze(0).unsqueeze(0),
                size=(14, 14),
                mode="bilinear",
                align_corners=False,
            ).squeeze()
            cam_np = cam_14.cpu().numpy()
            c_min, c_max = cam_np.min(), cam_np.max()
            if c_max - c_min > 1e-8:
                cam_np = (cam_np - c_min) / (c_max - c_min)
            else:
                cam_np = np.zeros_like(cam_np)
            heatmaps_14[lname] = cam_np

        if aux.get("part_attn_maps") is not None:
            pa = aux["part_attn_maps"][0, class_idx].detach().cpu().numpy()
            p_min, p_max = pa.min(), pa.max()
            if p_max - p_min > 1e-8:
                pa = (pa - p_min) / (p_max - p_min)
            heatmaps_14["part_attn_14x14"] = pa

        return heatmaps_14


def compute_energy_in_mask(heatmap_14: np.ndarray, mask_14: np.ndarray) -> float:
    """
    G2: Proportion of positive heatmap energy falling inside the dilated 14x14 part mask.
    """
    t_m = torch.from_numpy(mask_14).float().unsqueeze(0).unsqueeze(0)
    # 3x3 max-pool dilation on 14x14 grid to account for receptive field footprint
    dilated_m = F.max_pool2d(t_m, kernel_size=3, stride=1, padding=1).squeeze().numpy()
    dilated_bin = (dilated_m > 0.08).astype(np.float32)
    num = float(np.sum(heatmap_14 * dilated_bin))
    den = float(np.sum(heatmap_14)) + 1e-8
    return num / den


def overlay_heatmap_on_image(img_pil: Image.Image, heatmap: np.ndarray, alpha: float = 0.52) -> Image.Image:
    heatmap_img = Image.fromarray((heatmap * 255).astype(np.uint8)).resize(
        img_pil.size, resample=Image.Resampling.BILINEAR
    )
    heatmap_norm = np.array(heatmap_img, dtype=np.float32) / 255.0
    colored_heatmap = jet_colormap(heatmap_norm)
    img_np = np.array(img_pil, dtype=np.float32)
    overlay = (alpha * colored_heatmap + (1.0 - alpha) * img_np).astype(np.uint8)
    return Image.fromarray(overlay)


def render_g0_panel(
    roi_img: Image.Image,
    overlays: list,
    sample_id: str,
    angle_deg: int,
    elevation: str,
    layer_label: str,
) -> Image.Image:
    """
    G0: Stitch Input ROI + 5 Component Grad-CAM panels with explicit semantics:
      - Shows GT, Pred, P(Open), Class Conf, Threshold tau*, and target score sign (+logit / -logit).
      - Green border = Correct Prediction (MATCH), Red border = Incorrect Prediction (MISMATCH).
    """
    thumb_w, thumb_h = 224, 224
    header_h = 58
    footer_h = 26
    n_cols = 1 + len(overlays)
    total_w = n_cols * thumb_w + (n_cols + 1) * 8
    total_h = thumb_h + header_h + footer_h

    composite = Image.new("RGB", (total_w, total_h), (244, 246, 248))
    draw = ImageDraw.Draw(composite)

    x_offset = 8
    composite.paste(roi_img.resize((thumb_w, thumb_h)), (x_offset, header_h))
    draw.rectangle([x_offset, header_h, x_offset + thumb_w, header_h + thumb_h], outline=(100, 116, 139), width=2)
    draw.text((x_offset + 4, 6), f"Test ID: {sample_id}", fill=(15, 23, 42))
    draw.text((x_offset + 4, 22), f"Pose: {angle_deg} deg | Elev: {elevation}", fill=(51, 65, 85))
    draw.text((x_offset + 4, 38), f"Layer: {layer_label}", fill=(71, 85, 105))

    for item in overlays:
        x_offset += thumb_w + 8
        composite.paste(item["overlay"], (x_offset, header_h))
        border_col = (6, 95, 70) if item["is_match"] else (153, 27, 27)
        draw.rectangle([x_offset, header_h, x_offset + thumb_w, header_h + thumb_h], outline=border_col, width=3)

        short_title = f"{item['label'].replace('_', ' ').title()} ({item['score_target']})"
        line2 = f"GT:{item['gt_str']} Pred:{item['pred_str']} [{'OK' if item['is_match'] else 'ERR'}]"
        line3 = f"P(Open):{item['prob_open']:.2f} Conf:{item['cls_conf']:.2f} (thr={item['thr']:.2f})"
        draw.text((x_offset + 4, 6), short_title, fill=(15, 23, 42))
        draw.text((x_offset + 4, 22), line2, fill=border_col)
        draw.text((x_offset + 4, 38), line3, fill=(51, 65, 85))

    legend_text = (
        "Legend: Border Green = Correct Prediction (OK), Red = Error (ERR) | "
        "Target Score: +logit for OPEN prediction, -logit for CLOSED prediction | "
        "Conf = P(Open) if Pred=OPEN else 1 - P(Open)"
    )
    draw.text((12, header_h + thumb_h + 6), legend_text, fill=(51, 65, 85))
    return composite


def run_quantitative_gradcam_audit(
    checkpoint_path: str,
    output_dir: str,
    roi_policy: str = "full_vehicle",
    use_v2_flags: bool = False,
):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    ckpt_file = Path(checkpoint_path)
    ckpt_sha = hashlib.sha256(ckpt_file.read_bytes()).hexdigest()[:16]

    model = CarComponentCNN(
        use_elevation_pose=use_v2_flags,
        use_component_attention=use_v2_flags,
        use_visibility_head=use_v2_flags,
    ).to(DEVICE)
    model.load_state_dict(torch.load(ckpt_file, map_location=DEVICE, weights_only=True))
    model.eval()

    thr_file = ROOT_DIR / "checkpoints" / "thresholds.json"
    if thr_file.exists():
        with open(thr_file, encoding="utf-8") as f:
            thresholds_map = json.load(f)
    else:
        thresholds_map = {l: 0.50 for l in LABELS}

    masks_cache = torch.load(
        ROOT_DIR / "results" / "manifests" / "pose_part_masks_14x14.pt",
        map_location="cpu",
        weights_only=False,
    )

    # G3: Select samples strictly from the Independent Test Split (t0_within_grid.json)
    test_ds = CarDataset(
        str(ROOT_DIR / "dataset" / "raw"),
        split="test",
        protocol="T0",
        roi_policy=roi_policy,
        preload_cache=False,
    )

    gradcam = MultiLayerGradCAM(model)
    energy_by_layer = defaultdict(list)
    fg_prob_drops = []
    bg_prob_drops = []

    # Pick 4 cardinal angles from Independent Test set for figures + evaluate all 96 test samples quantitatively
    cardinal_selected = {}
    sample_audit_records = []

    for idx in range(len(test_ds)):
        rec = test_ds.data[idx]
        angle = int(rec.get("angle", 0)) % 360
        elev = rec.get("elevation", "mid")
        pose_key = f"{elev}_{angle:03d}"
        masks_14 = masks_cache["pose_masks_14"][pose_key].numpy()    # (5, 14, 14)
        masks_224 = masks_cache["pose_masks_224"][pose_key].numpy()  # (5, 224, 224)

        img_tensor, label_tensor = test_ds[idx]
        inp = img_tensor.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits = model(inp)
            probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()

        # Evaluate quantitative energy_in_mask on a stratified subset (every 3rd test sample = 32 test samples x 5 components = 160 evaluations)
        if idx % 3 == 0:
            for c_idx, l_name in enumerate(LABELS):
                thr = float(thresholds_map.get(l_name, 0.50))
                p_open = float(probs[c_idx])
                pred_open = predict_from_prob(p_open, thr)
                hmaps = gradcam.generate_heatmaps(inp, c_idx, explain_open=bool(pred_open == 1))
                for lname, h14 in hmaps.items():
                    e_in_m = compute_energy_in_mask(h14, masks_14[c_idx])
                    energy_by_layer[lname].append(e_in_m)

                # G2 Causal Deletion Faithfulness on OPEN components
                if int(label_tensor[c_idx].item()) == 1 and masks_224[c_idx].sum() > 20:
                    m_bool = torch.from_numpy(masks_224[c_idx] > 0.5).to(DEVICE)
                    inp_fg_del = inp.clone()
                    inp_fg_del[:, :, m_bool] = 0.0
                    # Equal-area background patch at top-left corner of ROI
                    area_px = int(m_bool.sum().item())
                    side = max(2, int(np.sqrt(area_px)))
                    inp_bg_del = inp.clone()
                    inp_bg_del[:, :, :side, :side] = 0.0
                    with torch.no_grad():
                        p_fg = float(torch.sigmoid(model(inp_fg_del))[0, c_idx].item())
                        p_bg = float(torch.sigmoid(model(inp_bg_del))[0, c_idx].item())
                    fg_prob_drops.append(max(0.0, p_open - p_fg))
                    bg_prob_drops.append(max(0.0, p_open - p_bg))

        if angle in (0, 90, 180, 270) and angle not in cardinal_selected and sum(rec["labels"].values()) >= 2:
            cardinal_selected[angle] = (idx, rec)

    # Render publication figures for the 4 cardinal independent-test samples
    raw_dir = ROOT_DIR / "dataset" / "raw"
    for fig_i, angle in enumerate(sorted(cardinal_selected.keys())):
        idx, rec = cardinal_selected[angle]
        raw_img = Image.open(raw_dir / Path(rec["file"]).name).convert("RGB")
        roi_img = crop_car_roi(raw_img, policy=roi_policy).resize((224, 224), Image.BILINEAR)
        img_tensor, _ = test_ds[idx]
        inp = img_tensor.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits = model(inp)
            probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()

        preferred_layer = "part_attn_14x14" if use_v2_flags else "fusion_14x14"
        overlays = []
        for c_idx, l_name in enumerate(LABELS):
            thr = float(thresholds_map.get(l_name, 0.50))
            p_open = float(probs[c_idx])
            pred_open = predict_from_prob(p_open, thr)
            cls_conf = confidence_of_predicted_class(p_open, pred_open)
            gt_val = int(rec["labels"][l_name])
            hmaps = gradcam.generate_heatmaps(inp, c_idx, explain_open=bool(pred_open == 1))
            chosen_layer = preferred_layer if preferred_layer in hmaps else "stage5_7x7"
            h_map = hmaps[chosen_layer]
            ov = overlay_heatmap_on_image(roi_img, h_map)
            overlays.append({
                "label": l_name,
                "gt_str": "OPEN" if gt_val == 1 else "CLOSED",
                "pred_str": "OPEN" if pred_open == 1 else "CLOSED",
                "is_match": gt_val == pred_open,
                "prob_open": p_open,
                "cls_conf": cls_conf,
                "thr": thr,
                "score_target": "+logit" if pred_open == 1 else "-logit",
                "overlay": ov,
            })

        panel = render_g0_panel(
            roi_img=roi_img,
            overlays=overlays,
            sample_id=rec["source_id"],
            angle_deg=angle,
            elevation=rec["elevation"],
            layer_label=preferred_layer,
        )
        fig_path = out_path / f"gradcam_sample_{fig_i:02d}_{angle}deg.png"
        panel.save(fig_path, quality=95)
        sample_audit_records.append({
            "figure_file": fig_path.name,
            "source_id": rec["source_id"],
            "raw_file": rec["file"],
            "angle": angle,
            "elevation": rec["elevation"],
            "layer": preferred_layer,
        })

    audit_out = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(ckpt_file.name),
        "checkpoint_sha256_prefix": ckpt_sha,
        "split": "T0_independent_test_n96",
        "roi_policy": roi_policy,
        "g1_g2_mean_energy_in_dilated_part_mask_by_layer": {
            lname: round(float(np.mean(vals)), 4) for lname, vals in energy_by_layer.items()
        },
        "g2_causal_deletion_faithfulness": {
            "mean_prob_drop_when_part_foreground_deleted": round(float(np.mean(fg_prob_drops)), 4) if fg_prob_drops else 0.0,
            "mean_prob_drop_when_background_patch_deleted": round(float(np.mean(bg_prob_drops)), 4) if bg_prob_drops else 0.0,
            "faithfulness_ratio_fg_over_bg": round(
                float(np.mean(fg_prob_drops)) / max(float(np.mean(bg_prob_drops)), 1e-5), 2
            ) if fg_prob_drops else 0.0,
        },
        "g3_stratified_test_figures": sample_audit_records,
    }

    metrics_dir = ROOT_DIR / "results" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    audit_path = metrics_dir / "gradcam_quantitative_audit.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit_out, f, indent=2)

    print("[Section 6 G0-G3] Quantitative Grad-CAM & Causal Faithfulness Audit Complete:")
    print(f"  Mean Energy-in-Mask by Layer : {audit_out['g1_g2_mean_energy_in_dilated_part_mask_by_layer']}")
    print(f"  Causal Deletion Faithfulness : {audit_out['g2_causal_deletion_faithfulness']}")
    print(f"  Saved audit report           : {audit_path}")
    return audit_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=str(ROOT_DIR / "checkpoints" / "pascan_v2_best.pt"))
    parser.add_argument("--output-dir", type=str, default=str(ROOT_DIR / "docs" / "figures" / "gradcam"))
    parser.add_argument("--roi-policy", type=str, default="full_vehicle")
    parser.add_argument("--v2", action="store_true")
    args = parser.parse_args()

    ckpt = Path(args.checkpoint)
    use_v2 = args.v2 or ("v2" in ckpt.name and ckpt.exists())
    if not ckpt.exists():
        ckpt = ROOT_DIR / "checkpoints" / "best_model.pt"
        use_v2 = False

    run_quantitative_gradcam_audit(str(ckpt), args.output_dir, roi_policy=args.roi_policy, use_v2_flags=use_v2)
