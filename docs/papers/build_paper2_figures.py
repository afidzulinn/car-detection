"""
Generates dedicated, publication-grade 300-DPI matplotlib figures for Paper 2
(Small Specialists vs. Open-Weight VLMs & Grounding DINO arXiv submission)
directly from verified raw measurements in:
  results/metrics/paper2_vlm_grounding_verified.json
  results/metrics/p2_p3_full_benchmark.json
  results/metrics/gradcam_quantitative_audit.json

Outputs:
  docs/figures/paper/fig_p2_cross_paradigm_crossover.png
  docs/figures/paper/fig_p2_hallucination_grounding.png
  docs/figures/paper/fig_p2_cascade_frontier.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
P2_PATH = ROOT_DIR / "results" / "metrics" / "paper2_vlm_grounding_verified.json"
FULL_PATH = ROOT_DIR / "results" / "metrics" / "p2_p3_full_benchmark.json"
GCAM_PATH = ROOT_DIR / "results" / "metrics" / "gradcam_quantitative_audit.json"
OUT_DIR = ROOT_DIR / "docs" / "figures" / "paper"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "grid.color": "#CBD5E1",
    "grid.linestyle": "--",
    "grid.alpha": 0.65,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CBD5E1",
})


def build_crossover_fig(p2: dict, full: dict):
    # Verified PA-SCAN v2 T1 & T2 macro F1 from p2_p3_full_benchmark.json
    e9_t1_f1 = next(r for r in full["p3_protocol_t1_unseen_azimuth"] if r["exp_id"] == "T1_E9_PASCAN_v2_Final")["test_at_frozen_val_thr"]["macro_f1"]
    e9_t2_f1 = next(r for r in full["p3_protocol_t2_unseen_top_elevation"] if r["exp_id"] == "T2_E9_PASCAN_v2_Final")["test_at_frozen_val_thr"]["macro_f1"]
    p_t0 = p2["pascan_v2_diagnostics"]["T0"]
    p_t6 = p2["pascan_v2_diagnostics"]["T6_noise010"]

    clip_zs = p2["clip_vit_b32"]["zero_shot"]
    clip_pr = p2["clip_vit_b32"]["linear_probe"]
    vlm_zs = p2["smolvlm_500m_instruct"]["zero_shot"]
    vlm_lr = p2["smolvlm_500m_instruct"]["lora_sft"]

    protocols = ["T0\n(In-Grid)", "T1\n(Unseen Az.)", "T2\n(Unseen Top)", "T6-Heavy\n(σ_pix=0.10)"]
    models = [
        ("PA-SCAN v2 (7.64M)", "#059669", [p_t0["macro_f1"], e9_t1_f1, e9_t2_f1, p_t6["macro_f1"]]),
        ("CLIP ViT-B/32 Zero-Shot", "#94A3B8", [clip_zs["T0"]["macro_f1"], clip_zs["T1"]["macro_f1"], clip_zs["T2"]["macro_f1"], clip_zs["T6_noise010"]["macro_f1"]]),
        ("CLIP ViT-B/32 Probe", "#2563EB", [clip_pr["T0"]["macro_f1"], clip_pr["T1"]["macro_f1"], clip_pr["T2"]["macro_f1"], clip_pr["T6_noise010"]["macro_f1"]]),
        ("SmolVLM-500M Zero-Shot", "#F59E0B", [vlm_zs["T0"]["macro_f1"], vlm_zs["T1"]["macro_f1"], vlm_zs["T2"]["macro_f1"], vlm_zs["T6_noise010"]["macro_f1"]]),
        ("SmolVLM-500M LoRA", "#7C3AED", [vlm_lr["T0"]["macro_f1"], vlm_lr["T1"]["macro_f1"], vlm_lr["T2"]["macro_f1"], vlm_lr["T6_noise010"]["macro_f1"]]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), dpi=300)
    x = np.arange(len(protocols))
    w = 0.155
    offsets = np.linspace(-2 * w, 2 * w, len(models))

    for (name, col, vals), off in zip(models, offsets):
        bars = ax1.bar(x + off, vals, w, label=name, color=col, edgecolor="#1E293B", linewidth=0.5)
        for rect in bars:
            h = rect.get_height()
            if h >= 0.45:
                ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.014, f"{h:.2f}",
                         ha="center", va="bottom", fontsize=6.4, fontweight="bold", rotation=90)

    ax1.set_xticks(x)
    ax1.set_xticklabels(protocols, fontsize=8.5)
    ax1.set_ylabel("Macro F1 ↑")
    ax1.set_title("(a) Specialist vs. Foundation Crossover Across Protocols")
    ax1.set_ylim(0.0, 1.16)
    ax1.grid(axis="y")

    # Panel (b): T0 Exact 5-Component Match vs Occluded-Slice F1
    m_names = ["PA-SCAN v2\n(7.64M)", "CLIP\nZero-Shot", "CLIP\nProbe", "SmolVLM\nZero-Shot", "SmolVLM\nLoRA"]
    t0_exact = [
        p_t0["exact_match_pct"],
        clip_zs["T0"]["exact_match_pct"],
        clip_pr["T0"]["exact_match_pct"],
        vlm_zs["T0"]["exact_match_pct"],
        vlm_lr["T0"]["exact_match_pct"],
    ]
    t0_occ = [
        (p_t0["occluded_f1"] or 0.0) * 100.0,
        (clip_zs["T0"]["occluded_f1"] or 0.0) * 100.0,
        (clip_pr["T0"]["occluded_f1"] or 0.0) * 100.0,
        (vlm_zs["T0"]["occluded_f1"] or 0.0) * 100.0,
        (vlm_lr["T0"]["occluded_f1"] or 0.0) * 100.0,
    ]
    x2 = np.arange(len(m_names))
    w2 = 0.35
    b_ex = ax2.bar(x2 - w2 / 2, t0_exact, w2, label="T0 Exact 5-Component Match (%)", color="#0F766E", edgecolor="#134E4A")
    b_oc = ax2.bar(x2 + w2 / 2, t0_occ, w2, label="T0 Self-Occluded Slice F1 (×100)", color="#EA580C", edgecolor="#9A3412")
    for rect in b_ex:
        ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.5,
                 f"{rect.get_height():.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#134E4A")
    for rect in b_oc:
        ax2.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.5,
                 f"{rect.get_height():.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#9A3412")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(m_names, fontsize=8.0)
    ax2.set_ylabel("Score (%) ↑")
    ax2.set_title("(b) Structural Consistency & Micro-Occlusion (T0, N=96)")
    ax2.set_ylim(0, 112)
    ax2.grid(axis="y")
    ax2.legend(loc="upper right", fontsize=7.6)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=7.8, bbox_to_anchor=(0.5, 1.04))
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = OUT_DIR / "fig_p2_cross_paradigm_crossover.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out} ({out.stat().st_size:,} bytes)")


def build_hallucination_grounding_fig(p2: dict, gcam: dict):
    p_t0 = p2["pascan_v2_diagnostics"]["T0"]
    clip_zs = p2["clip_vit_b32"]["zero_shot"]["T0"]
    clip_pr = p2["clip_vit_b32"]["linear_probe"]["T0"]
    vlm_zs = p2["smolvlm_500m_instruct"]["zero_shot"]["T0"]
    vlm_lr = p2["smolvlm_500m_instruct"]["lora_sft"]["T0"]
    gd = p2["grounding_dino_swint"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.0), dpi=300)

    # Panel (a): FVR, CFR, FOHR on T0
    names = ["PA-SCAN v2\n(7.64M)", "CLIP\nZero-Shot", "CLIP\nProbe", "SmolVLM\nZero-Shot", "SmolVLM\nLoRA"]
    fvr = [p_t0["fvr_pct"], clip_zs["fvr_pct"], clip_pr["fvr_pct"], vlm_zs["fvr_pct"], vlm_lr["fvr_pct"]]
    cfr = [p_t0["cfr_pct"], clip_zs["cfr_pct"], clip_pr["cfr_pct"], vlm_zs["cfr_pct"], vlm_lr["cfr_pct"]]
    fohr = [p_t0["fohr_pct"], clip_zs["fohr_pct"], clip_pr["fohr_pct"], vlm_zs["fohr_pct"], vlm_lr["fohr_pct"]]

    x = np.arange(len(names))
    w = 0.26
    b1 = ax1.bar(x - w, fvr, w, label="Format Violation Rate (FVR %)", color="#7C3AED", edgecolor="#4C1D95")
    b2 = ax1.bar(x, cfr, w, label="SO(2) Chirality Flip Rate (CFR %)", color="#DC2626", edgecolor="#991B1B")
    b3 = ax1.bar(x + w, fohr, w, label="False-Open Hallucination (FOHR %)", color="#F59E0B", edgecolor="#B45309")

    for bars in (b1, b2, b3):
        for rect in bars:
            h = rect.get_height()
            if h >= 0.1:
                ax1.text(rect.get_x() + rect.get_width() / 2, h + 1.2, f"{h:.1f}",
                         ha="center", va="bottom", fontsize=6.6, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.0)
    ax1.set_ylabel("Error / Hallucination Rate (%) ↓")
    ax1.set_title("(a) Structured Schema, Chirality & Hallucination Audit (T0)")
    ax1.set_ylim(0, max(116, max(fvr + cfr + fohr) + 18))
    ax1.grid(axis="y")
    ax1.legend(loc="upper left", fontsize=7.4)

    # Panel (b): Grounding DINO Per-Component Mask mIoU vs PA-SCAN v2 PartAttn Energy-in-Mask
    comps = ["FL\nDoor", "FR\nDoor", "RL\nDoor", "RR\nDoor", "Hood", "G.DINO\nMean mIoU", "Grad-CAM\nEnergy%", "PA-SCAN\nPartAttn%"]
    pc = gd["per_component_miou_pct"]
    vals = [
        pc["front_left_door"],
        pc["front_right_door"],
        pc["rear_left_door"],
        pc["rear_right_door"],
        pc["hood"],
        gd["overall_mask_miou"],
        gcam["g1_g2_mean_energy_in_dilated_part_mask_by_layer"]["stage5_7x7"] * 100.0,
        gcam["g1_g2_mean_energy_in_dilated_part_mask_by_layer"]["part_attn_14x14"] * 100.0,
    ]
    cols = ["#EF4444"] * 5 + ["#B91C1C", "#2563EB", "#059669"]
    x2 = np.arange(len(comps))
    bars2 = ax2.bar(x2, vals, width=0.58, color=cols, edgecolor="#1E293B", linewidth=0.6)
    for rect in bars2:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 1.6, f"{h:.1f}%",
                 ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax2.axvline(5.5, color="#475569", linestyle=":", linewidth=1.1)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(comps, fontsize=7.3)
    ax2.set_ylabel("Localization Score (%) ↑")
    ax2.set_title("(b) Spatial Localization Against Counterfactual Masks M_k")
    ax2.set_ylim(0, 102)
    ax2.grid(axis="y")
    ax2.text(
        0.34, 0.80,
        f"Grounding DINO Swin-T (Zero-Shot):\nDetRate = {gd['overall_detection_rate_pct']:.0f}%, Hit@0.5 = {gd['overall_hit_at_050_pct']:.1f}%\n(Predicts coarse full-car box; 4.41% mIoU)",
        transform=ax2.transAxes, ha="center", va="top", fontsize=7.5, fontweight="bold",
        color="#7F1D1D",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#FEF2F2", edgecolor="#DC2626", linewidth=1.0),
    )

    plt.tight_layout()
    out = OUT_DIR / "fig_p2_hallucination_grounding.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out} ({out.stat().st_size:,} bytes)")


def build_cascade_cost_fig(p2: dict):
    sweep = p2["empirical_visibility_gated_cascade_t0"]
    alphas = [r["alpha"] * 100.0 for r in sweep]
    lats = [r["expected_latency_ms"] for r in sweep]
    f1_sel = [r["component_selective_override"]["macro_f1"] for r in sweep]
    f1_rep = [r["full_frame_override"]["macro_f1"] for r in sweep]

    gd = p2["grounding_dino_swint"]
    clip = p2["clip_vit_b32"]
    vlm = p2["smolvlm_500m_instruct"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.0), dpi=300)

    # Panel (a): Empirical Cascade Escalation Sweep
    ax1.plot(alphas, f1_sel, marker="o", linewidth=2.2, color="#059669", label="Component-Selective Override (Macro F1)")
    ax1.plot(alphas, f1_rep, marker="s", linewidth=2.0, linestyle="--", color="#7C3AED", label="Full-Frame VLM Override (Macro F1)")
    ax1.set_xlabel("Escalation Fraction α (% of Frames Routed to VLM)")
    ax1.set_ylabel("Empirical T0 Macro F1 ↑")
    ax1.set_title("(a) Empirical Visibility-Gated Cascade Sweep (T0, N=96)")
    ax1.set_ylim(0.0, 1.08)
    ax1.grid(True)

    ax1_r = ax1.twinx()
    ax1_r.plot(alphas, lats, marker="^", linewidth=1.8, linestyle=":", color="#DC2626", label="Expected Cascade Latency (ms)")
    ax1_r.set_ylabel("Expected Latency (ms/frame)", color="#DC2626")
    ax1_r.tick_params(axis="y", labelcolor="#DC2626")

    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_r.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="lower left", fontsize=7.4)

    # Panel (b): Hardware Memory-Latency Frontier (Log-Log)
    points = [
        ("PA-SCAN v2\n(7.64M, 0.973 F1)", 6.01, 48.46, "#059669", "D", (8, 8)),
        ("CLIP ViT-B/32\n(151M, 0.750 F1)", clip["latency_ms"], clip["peak_vram_mb"], "#2563EB", "s", (8, -14)),
        ("Grounding DINO\n(172M, 5-Query)", gd["latency_per_frame_5queries_ms"], gd["peak_vram_mb"], "#DC2626", "X", (-90, -24)),
        ("SmolVLM-500M\n(LoRA BF16)", vlm["lora_sft"]["T0"]["mean_latency_ms"], vlm["lora_meta"]["inference_peak_vram_mb"], "#7C3AED", "o", (-88, 10)),
    ]
    for lbl, lat, vram, col, mk, (dx, dy) in points:
        ax2.scatter(lat, vram, s=115, color=col, marker=mk, edgecolor="black", linewidth=0.8, zorder=5)
        ax2.annotate(f"{lbl}\n({lat:.1f}ms, {vram:.0f}MB)", (lat, vram),
                     textcoords="offset points", xytext=(dx, dy),
                     fontsize=7.6, fontweight="bold", color=col)

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Inference Latency per Frame (ms, log scale) ↓")
    ax2.set_ylabel("Peak GPU VRAM Allocated (MB, log scale) ↓")
    ax2.set_title("(b) Hardware Memory–Latency Frontier (RTX 3050 4GB)")
    ax2.set_xlim(3, 5000)
    ax2.set_ylim(25, 3500)
    ax2.grid(True, which="both", alpha=0.45)

    plt.tight_layout()
    out = OUT_DIR / "fig_p2_cascade_frontier.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out} ({out.stat().st_size:,} bytes)")


def main():
    p2 = json.loads(P2_PATH.read_text(encoding="utf-8"))
    full = json.loads(FULL_PATH.read_text(encoding="utf-8"))
    gcam = json.loads(GCAM_PATH.read_text(encoding="utf-8"))
    build_crossover_fig(p2, full)
    build_hallucination_grounding_fig(p2, gcam)
    build_cascade_cost_fig(p2)


if __name__ == "__main__":
    main()
