"""
Measures verified hardware latency, peak VRAM, and exact MACs of PA-SCAN v2 (7.64M)
on this machine, AND computes exact T0 Independent Test (N=96) per-azimuth accuracy &
exact match using checkpoints/pascan_v2_best.pt with its frozen validation thresholds.
Saves to results/metrics/arxiv_v2_verified_audit.json.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parents[1]
for p in (str(ROOT_DIR), str(ROOT_DIR / "model")):
    if p not in sys.path:
        sys.path.insert(0, p)

from architecture import CarComponentCNN, LABELS
from dataset import CarDataset
from decision_policy import predict_from_prob


def count_macs(model: nn.Module) -> int:
    total = [0]
    hooks = []

    def conv_hook(mod, inp, out):
        # out: (B, Cout, H, W)
        cout, h, w = out.shape[1], out.shape[2], out.shape[3]
        cin = mod.in_channels // mod.groups
        kh, kw = mod.kernel_size
        total[0] += cout * h * w * cin * kh * kw

    def lin_hook(mod, inp, out):
        total[0] += mod.in_features * mod.out_features

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin_hook))

    model_cpu = model.to("cpu").eval()
    with torch.no_grad():
        _ = model_cpu(torch.randn(1, 3, 224, 224))
    for h in hooks:
        h.remove()
    return total[0]


def benchmark_latency(model: nn.Module, device: torch.device, use_amp: bool, n_warmup: int = 20, n_iters: int = 100):
    model = model.to(device).eval()
    x = torch.randn(1, 3, 224, 224, device=device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    with torch.no_grad():
        for _ in range(n_warmup):
            if use_amp and device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    _ = model(x)
            else:
                _ = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            if use_amp and device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    _ = model(x)
            else:
                _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append((time.perf_counter() - t0) * 1000.0)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else 0.0
    mean_ms = float(np.mean(times))
    std_ms = float(np.std(times, ddof=1))
    return {
        "mean_ms": round(mean_ms, 2),
        "std_ms": round(std_ms, 2),
        "fps": round(1000.0 / mean_ms, 1),
        "peak_vram_mb": round(peak_mb, 2),
    }


def main():
    ckpt_path = ROOT_DIR / "checkpoints" / "pascan_v2_best.pt"
    model = CarComponentCNN(
        use_elevation_pose=True,
        use_component_attention=True,
        use_visibility_head=True,
    )
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    n_params = sum(p.numel() for p in model.parameters())
    macs = count_macs(model)

    # Load exact frozen validation thresholds for E9_PASCAN_v2_Final from p2_p3_full_benchmark.json
    p2 = json.loads((ROOT_DIR / "results" / "metrics" / "p2_p3_full_benchmark.json").read_text(encoding="utf-8"))
    e9 = next(r for r in p2["p2_architecture_ablation_t0"] if r["exp_id"] == "E9_PASCAN_v2_Final")
    thresholds = e9.get("val_tuned_thresholds", {l: 0.50 for l in LABELS})

    has_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if has_cuda else "cpu")
    model = model.to(device).eval()

    test_ds = CarDataset(
        str(ROOT_DIR / "dataset" / "raw"),
        split="test",
        protocol="T0",
        roi_policy="full_vehicle",
        preload_cache=False,
    )

    by_ang_acc = defaultdict(list)
    by_ang_exact = defaultdict(list)
    by_elev_acc = defaultdict(list)
    by_elev_exact = defaultdict(list)
    all_acc, all_exact = [], []

    with torch.no_grad():
        for idx in range(len(test_ds)):
            img_t, lbl_t = test_ds[idx]
            rec = test_ds.data[idx]
            logits = model(img_t.unsqueeze(0).to(device))
            probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
            gt = lbl_t.numpy().astype(int)
            preds = np.array([predict_from_prob(float(probs[i]), float(thresholds[LABELS[i]])) for i in range(5)], dtype=int)

            lbl_acc = float(np.mean(preds == gt))
            ex = float(np.all(preds == gt))
            ang = int(rec["angle"])
            elev = str(rec["elevation"])
            by_ang_acc[ang].append(lbl_acc)
            by_ang_exact[ang].append(ex)
            by_elev_acc[elev].append(lbl_acc)
            by_elev_exact[elev].append(ex)
            all_acc.append(lbl_acc)
            all_exact.append(ex)

    hw = {"cpu_fp32": benchmark_latency(model, torch.device("cpu"), use_amp=False, n_warmup=5, n_iters=30)}
    if has_cuda:
        hw["gpu_fp32"] = benchmark_latency(model, torch.device("cuda"), use_amp=False, n_warmup=25, n_iters=120)
        hw["gpu_fp16_amp"] = benchmark_latency(model, torch.device("cuda"), use_amp=True, n_warmup=25, n_iters=120)

    out = {
        "checkpoint": ckpt_path.name,
        "params": n_params,
        "gmacs": round(macs / 1e9, 3),
        "hardware_device": torch.cuda.get_device_name(0) if has_cuda else "CPU",
        "hardware_benchmark_v2": hw,
        "t0_independent_test_by_azimuth": {
            "n_test": len(all_acc),
            "thresholds": thresholds,
            "overall_mean_acc": round(float(np.mean(all_acc)), 5),
            "overall_exact_match": round(float(np.mean(all_exact)), 5),
            "by_angle": {
                str(a): {
                    "count": len(by_ang_acc[a]),
                    "mean_acc": round(float(np.mean(by_ang_acc[a])), 5),
                    "exact_match": round(float(np.mean(by_ang_exact[a])), 5),
                }
                for a in sorted(by_ang_acc.keys())
            },
            "by_elevation": {
                e: {
                    "count": len(by_elev_acc[e]),
                    "mean_acc": round(float(np.mean(by_elev_acc[e])), 5),
                    "exact_match": round(float(np.mean(by_elev_exact[e])), 5),
                }
                for e in ("mid", "high", "top")
            },
        },
    }
    out_path = ROOT_DIR / "results" / "metrics" / "arxiv_v2_verified_audit.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
