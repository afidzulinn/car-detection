---
description: "Project-wide engineering & research rules for car-detection (PA-SCAN Paper A & Paper B): mandates applying afidzulinn/engineering-book-skills on every task."
---

# AGENTS.md — Car Detection Research Project Rules

Every agent working in this repository (`car-detection`) **MUST** consult and apply the relevant installed skills from **`afidzulinn/engineering-book-skills`** (located under `~/.gemini/config/skills/`) before designing, implementing, training, evaluating, or refactoring any component of this research project.

## Mandatory Skill Routing (`afidzulinn/engineering-book-skills`)

Load the matching `SKILL.md` before modifying code or designing experiments:

| Research / Engineering Task | Mandatory Skill(s) to Load |
| :--- | :--- |
| **CNN architecture, vision backbones, attention, augmentation, Grad-CAM, transfer vs. from-scratch, vision serving** | `ml-for-computer-vision`, `ml-design-patterns` |
| **ROI cropping, pixel-difference counterfactual masks, geometric transforms, OpenCV/Pillow image pipelines** | `opencv`, `computer-vision-python` |
| **Loss formulation, multi-task weighting, optimization stability, continuous/combinatorial vision optimization** | `optimization-graphics-vision` |
| **Statistical validation, multi-seed variance, bootstrap CI, calibration (ECE/Brier), probability/Bayes, linear algebra** | `essential-math-data-science`, `data-science-from-scratch` |
| **Fine-tuning PaliGemma / open-weight VLMs (LoRA/QLoRA, chat templates, dataset synthesis) for Paper B** | `fine-tuning-ai`, `ai-engineering` |
| **Inference latency/throughput profiling (FP32/FP16 AMP, ONNX/TensorRT, VRAM budgeting, real-time serving)** | `ai-engineer-inference` |
| **Data manifests, lineage, versioning, dataset readiness & leakage prevention** | `ai-ready-data`, `data-intensive-systems` |
| **Security & privacy hardening for LLM/VLM/API endpoints (CORS, readiness, prompt safety)** | `llm-privacy-security` |
| **Frontend telemetry dashboard & visual UI changes** | `antislop`, `antislop-ui`, `antislop-human`, `antislop-layoutmobile` (with `DESIGN.md`) |

## Non-Negotiable Research Integrity Rules (Paper A & Paper B)

1. **Zero Data Leakage (`P0-03`, `P1-02`):** Always use the verified disjoint 3-way split manifests in `results/manifests/splits/` (`T0`, `T1`, `T2`). Never mix augmented derivatives of validation or test scenes into training.
2. **Zero Threshold Selection Bias (`P0-04`):** Tune per-label thresholds (`tau*`) strictly on the validation split (`val`), freeze them, and evaluate once on the independent test split (`test`).
3. **Unified Threshold & Confidence Semantics (`P0-08`):** Use `model/decision_policy.py` (`>=` rule) everywhere; always keep `open_probability` (`P(OPEN)`) distinct from `predicted_confidence` (`P(OPEN)` if OPEN else `1 - P(OPEN)`).
4. **No Silent Label Mutation (`P0-02`):** Never mutate dataset labels silently inside `Dataset.__getitem__` or loaders; maintain explicit versioned manifests (`results/manifests/dataset_v2_manifest.json`).
5. **Orthogonal Ablations (`P1-06`):** Each architectural flag in `model/architecture.py` (`ModelConfig`) must isolate one module family at a time.
6. **Honest Reporting & Registry (`P0-07`):** Log every benchmark run to `results/experiment_registry.csv` and never claim unseen-vehicle (`T3`) or real-world generalization without corresponding test data.
7. **Standard Author Metadata for All Papers:** Every paper manuscript (LaTeX, Markdown, HTML, PDF — Paper A, Paper B, arXiv, Elsevier, IEEE, or future submissions) **MUST** use `afidz.ulinnuha@omniateknologi.com` as the corresponding author email (`\ead{afidz.ulinnuha@omniateknologi.com}` in Elsevier `elsarticle` and `\thanks{... afidz.ulinnuha@omniateknologi.com ...}` in `IEEEtran`).
8. **Verification Before Completion:** Run `.\.venv\Scripts\python.exe tests/test_p0_p1_controls.py` before committing or claiming any model, dataset, backend, or extension change is complete.
