"""
Build an IEEE Two-Column Journal PDF (docs/papers/paper1_pascan_ieee.pdf)
matching docs/papers/paper1_pascan_ieee.tex using Chrome Headless print-to-PDF.
"""

import base64
import subprocess
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
PAPERS_DIR = Path(__file__).resolve().parent
FIG_DIR = ROOT_DIR / "docs" / "figures" / "gradcam"


def img_to_data_uri(path: Path) -> str:
    raw = path.read_bytes()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def build_pdf():
    fig0 = img_to_data_uri(FIG_DIR / "gradcam_sample_00_0deg.png")
    fig1 = img_to_data_uri(FIG_DIR / "gradcam_sample_01_90deg.png")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Visibility-Aware and Component-Specific Pose-Conditioned Learning for Real-Time 3D Vehicle Component State Recognition from Scratch</title>
  <style>
    @page {{
      size: letter;
      margin: 0.65in 0.58in 0.7in 0.58in;
    }}
    body {{
      font-family: 'Times New Roman', Times, Georgia, serif;
      font-size: 9.5pt;
      line-height: 1.24;
      color: #111111;
      margin: 0;
      padding: 0;
      text-align: justify;
    }}
    .paper-header {{
      text-align: center;
      margin-bottom: 14pt;
    }}
    .paper-title {{
      font-size: 19pt;
      font-weight: 700;
      line-height: 1.18;
      margin: 0 0 8pt 0;
    }}
    .paper-author {{
      font-size: 10.5pt;
      margin: 0 0 4pt 0;
    }}
    .paper-note {{
      font-size: 8pt;
      font-style: italic;
      color: #333;
      margin: 0;
    }}
    .columns {{
      column-count: 2;
      column-gap: 0.24in;
    }}
    .abstract-box {{
      font-size: 8.8pt;
      line-height: 1.24;
      margin-bottom: 8pt;
    }}
    .abstract-box strong {{
      font-style: italic;
    }}
    .keywords {{
      font-size: 8.5pt;
      margin-bottom: 12pt;
    }}
    .keywords strong {{
      font-style: italic;
    }}
    h2 {{
      font-size: 10pt;
      font-weight: 700;
      text-align: center;
      text-transform: uppercase;
      letter-spacing: 0.03em;
      margin: 11pt 0 5pt 0;
      break-after: avoid;
    }}
    h3 {{
      font-size: 9.5pt;
      font-weight: 700;
      font-style: italic;
      margin: 8pt 0 3pt 0;
      break-after: avoid;
    }}
    p {{
      margin: 0 0 5.5pt 0;
      text-indent: 1em;
    }}
    p.no-indent {{
      text-indent: 0;
    }}
    ol, ul {{
      margin: 3pt 0 6pt 0;
      padding-left: 16pt;
    }}
    li {{
      margin-bottom: 2.5pt;
    }}
    code {{
      font-family: 'Consolas', 'Courier New', monospace;
      font-size: 8.3pt;
    }}
    .eq {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin: 6pt 0;
      font-family: 'Cambria Math', 'Times New Roman', serif;
      font-size: 9pt;
    }}
    .eq-expr {{
      flex: 1;
      text-align: center;
    }}
    .eq-num {{
      width: 24pt;
      text-align: right;
    }}
    .span-all {{
      column-span: all;
      margin: 10pt 0;
      break-inside: avoid;
    }}
    .table-wrap {{
      margin: 8pt 0;
      break-inside: avoid;
    }}
    .caption {{
      font-size: 8.2pt;
      text-align: center;
      margin-bottom: 4pt;
      line-height: 1.2;
    }}
    .caption-fig {{
      font-size: 8.2pt;
      text-align: justify;
      margin-top: 4pt;
      line-height: 1.22;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 7.7pt;
      line-height: 1.18;
    }}
    th {{
      border-top: 1.2pt solid #111;
      border-bottom: 0.7pt solid #111;
      padding: 3pt 3.5pt;
      text-align: center;
      font-weight: 700;
    }}
    th:first-child, td:first-child {{
      text-align: left;
    }}
    td {{
      padding: 2.5pt 3.5pt;
      text-align: center;
      vertical-align: middle;
    }}
    tr.midrule td {{
      border-top: 0.6pt solid #555;
    }}
    tbody tr:last-child td {{
      border-bottom: 1.2pt solid #111;
    }}
    .fig-img {{
      width: 100%;
      display: block;
      border: 0.5pt solid #ccc;
      margin-bottom: 4pt;
    }}
    .refs {{
      font-size: 8pt;
      line-height: 1.18;
      padding-left: 16pt;
    }}
    .refs li {{
      margin-bottom: 2.5pt;
      text-indent: 0;
    }}
  </style>
</head>
<body>
  <div class="paper-header">
    <h1 class="paper-title">Visibility-Aware and Component-Specific Pose-Conditioned Learning for Real-Time 3D Vehicle Component State Recognition from Scratch</h1>
    <p class="paper-author">Afidzulinn, <em>Member, IEEE</em></p>
    <p class="paper-note">Manuscript prepared for submission to IEEE Transactions on Intelligent Transportation Systems / IEEE Access &middot; Repository: https://github.com/afidzulinn/car-detection</p>
  </div>

  <div class="columns">
    <div class="abstract-box">
      <strong>Abstract&mdash;</strong>Real-time synchronization between physical vehicles and their 3D Digital Twins requires accurate, low-latency recognition of articulated exterior components&mdash;specifically the four passenger doors (<code>front_left_door</code>, <code>front_right_door</code>, <code>rear_left_door</code>, <code>rear_right_door</code>) and the engine <code>hood</code>&mdash;across 360&deg; camera azimuths and multiple camera elevations (<code>mid</code>, <code>high</code>, <code>top</code>). Standard Convolutional Neural Networks (CNNs) struggle on this task due to spatial translation invariance from global pooling, bilateral symmetry ambiguity under SO(2) rotation, and severe self-occlusion of far-side doors that occupy less than 1.1% of the image area. In this paper, we present <b>Multi-Scale PA-SCAN v2</b>, a lightweight custom CNN trained <b>entirely from scratch</b> (7.57M&ndash;7.64M parameters, 0.867 GMACs) that integrates: (1) a verified 100%-retention <code>full_vehicle</code> Region-of-Interest (ROI) policy (2.29&times; spatial density gain) paired with 5-channel CoordConv encoding; (2) a 5-stage strided residual backbone with multi-scale (14&times;14 and 7&times;7) fusion and unit-centered residual CBAM attention; (3) pose-conditioned Feature-wise Linear Modulation (FiLM); and (4) <b>Pose-Conditioned Component-Specific Spatial Attention</b> with counterfactual part-mask and visibility auxiliary supervision (used strictly at training time with zero inference-time oracle dependency). Evaluated under a strict zero-leakage 3-way split (<b>Protocol T0</b>: <i>N</i><sub>train</sub>=576 canonical renders / 2,304 augmented, <i>N</i><sub>val</sub>=96 for threshold calibration, <i>N</i><sub>test</sub>=96 independent test), <b>PA-SCAN + Component Attention (E6)</b> achieves <b>98.12% mean accuracy</b>, <b>0.9811 macro F1</b>, <b>90.62% exact 5-component match</b>, and <b>0.9418 worst-elevation macro F1</b> (ECE 0.0172), outperforming a ResNet-18 from-scratch baseline (11.18M parameters) while using 32% fewer parameters. On low-visibility self-occluded components, PA-SCAN v2 improves F1 by +3.29% over PA-SCAN v1, improves unseen top-down elevation extrapolation (<b>Protocol T2</b>) by +17.87% macro F1 over ResNet-18, and concentrates <b>85.61%</b> of spatial attention energy inside ground-truth counterfactual component masks (3.81&times; higher than Stage-5 Grad-CAM) with a 799.6&times; foreground-to-background causal deletion faithfulness ratio. On an NVIDIA RTX 3050 Laptop GPU, the model runs at <b>4.31&ndash;4.54 ms per frame (220&ndash;232 FPS)</b> using <b>47.91 MB peak VRAM</b>.
    </div>

    <div class="keywords">
      <strong>Index Terms&mdash;</strong>Vehicle Component State Recognition, Digital Twin Synchronization, Component-Specific Spatial Attention, CoordConv, CBAM, Pose-Conditioned FiLM, Counterfactual Mask Supervision, Multi-Label Classification.
    </div>

    <h2>I. Introduction</h2>
    <p class="no-indent">Intelligent Transportation Systems (ITS), Advanced Driver Assistance Systems (ADAS), and interactive 3D Digital Twin dashboards rely on real-time visual recognition of vehicle structural states [1]&ndash;[4]. Detecting whether each of the four passenger doors and the front hood is open or closed is essential for Door Opening Warning (DOW) systems preventing cyclist &ldquo;dooring&rdquo; collisions [3], automated assembly inspection, and low-latency state synchronization between physical vehicles and 3D replicas [6].</p>
    <p>Simultaneous 5-component binary state recognition across 360&deg; azimuth angles and multiple elevations (<code>mid</code>, <code>high</code>, <code>top</code>) presents four fundamental computer vision challenges:</p>
    <ol>
      <li><b>Combinatorial State Hypercube (2<sup>5</sup> = 32):</b> Five independent binary closures create 32 valid configurations. A reliable model must avoid co-occurrence shortcuts between doors.</li>
      <li><b>Spatial Collapse under Global Pooling:</b> Standard CNNs apply 1&times;1 Global Average Pooling (GAP) [5], erasing the 2D coordinate layout needed to distinguish adjacent left/right and front/rear doors.</li>
      <li><b>Micro-Scale Far-Side Self-Occlusion:</b> Counterfactual pixel-difference auditing reveals that far-side doors (<code>front_right_door</code>, <code>rear_right_door</code>) change only 0.91%&ndash;1.15% of ROI pixels on average, making them vulnerable to background noise and cropping truncation.</li>
      <li><b>Evaluation Rigor and Calibration:</b> Selecting optimal decision thresholds on the same validation split used to report accuracy introduces selection bias, and within-grid angle splits must be strictly separated from global held-out viewpoint extrapolation.</li>
    </ol>
    <p>To address these challenges without relying on pre-trained transfer learning or heavy Vision-Language Models, we propose <b>Multi-Scale PA-SCAN v2</b>, evaluated under a leak-free, multi-protocol benchmark (<b>T0</b>, <b>T1</b>, <b>T2</b>, <b>T6</b>) with quantitative explainability and causal faithfulness verification.</p>

    <h2>II. Related Work</h2>
    <h3>A. Vehicle Part Parsing and Articulated State Recognition</h3>
    <p class="no-indent">Prior research on synthetic vehicle parsing [12], [14] and arbitrary-view 2D/3D vehicle parsing [13] focuses primarily on part segmentation or bounding-box detection rather than simultaneous multi-label open/closed state recognition. Door-state monitors [1], [3] assume fixed camera geometries, whereas 3D Digital Twin reconstruction approaches [4], [6] incur high computational latency. Unlike part detection or segmentation benchmarks, our task requires simultaneous 5-bit state classification across 32 combinatorial states and 24 camera viewpoints at real-time edge speed.</p>

    <h3>B. Coordinate Encoding, Attention, FiLM, and Faithfulness</h3>
    <p class="no-indent">Liu et al. [5] introduced <b>CoordConv</b> to restore spatial awareness in CNNs. Hu et al. [7] and Woo et al. [8] proposed channel and spatial attention (<b>SENet</b>, <b>CBAM</b>), while Perez et al. [9] introduced <b>FiLM</b> for conditional feature modulation. Furthermore, Adebayo et al. [15] demonstrated that qualitative Grad-CAM [11] heatmaps alone are insufficient without quantitative spatial localization and causal faithfulness tests. PA-SCAN v2 unifies CoordConv, unit-centered CBAM, pose-conditioned FiLM, and component-specific spatial attention supervised by counterfactual part masks, verified through energy-in-mask metrics and causal foreground/background deletion tests.</p>

    <h2>III. Proposed Methodology: Multi-Scale PA-SCAN v2</h2>
    <h3>A. Verified Full-Vehicle ROI Cropping and 5-Channel CoordConv</h3>
    <p class="no-indent">Auditing the legacy fixed ROI box (0.17, 0.19, 0.83, 0.62) across all 768 raw renders (1264&times;625) revealed severe lower-body truncation on elevated views: 192/256 <code>high</code> renders (88.96% mean retention) and 256/256 <code>top</code> renders (75.36% mean retention, 50.58% minimum). We replace this with the verified <code>full_vehicle</code> ROI policy (0.24, 0.08, 0.76, 0.92), achieving <b>100.00% foreground pixel retention</b> across all 768 images (<code>mid</code>, <code>high</code>, <code>top</code>) while preserving a 2.29&times; spatial density gain. Normalized Cartesian channels <i>X, Y</i> &isin; [&minus;1, 1]<sup>1&times;224&times;224</sup> are concatenated with the resized RGB ROI:</p>
    <div class="eq">
      <div class="eq-expr"><b>X</b><sub>0</sub> = Concat(<i>I</i><sub>ROI</sub>, <i>X</i>, <i>Y</i>) &isin; &#8477;<sup>5&times;224&times;224</sup>.</div>
      <div class="eq-num">(1)</div>
    </div>

    <h3>B. Strided Residual Backbone, Unit-Centered CBAM, and Fusion</h3>
    <p class="no-indent">Five strided residual stages progressively downsample resolution (224&rarr;112&rarr;56&rarr;28&rarr;14&rarr;7) with channel widths {32, 64, 128, 256, 512}, reducing compute to 0.867 GMACs. To prevent sequential Sigmoid gates in standard CBAM from attenuating Stage-5 features by 0.25&times; at initialization, we formulate a <b>Unit-Centered Residual CBAM</b> with zero-initialized output projections:</p>
    <div class="eq">
      <div class="eq-expr"><b>w</b><sub>SE</sub> = 0.5 + &sigma;(<i>W</i><sub>2</sub> ReLU(<i>W</i><sub>1</sub> GAP(<b>F</b><sub>5</sub>))),</div>
      <div class="eq-num">(2)</div>
    </div>
    <div class="eq">
      <div class="eq-expr"><b>F&#771;</b><sub>5</sub> = (<b>F</b><sub>5</sub> &#8857; <b>w</b><sub>SE</sub>) &#8857; (0.5 + &sigma;(Conv<sub>3&times;3</sub>([Mean<sub>c</sub> &#8214; Max<sub>c</sub>]))).</div>
      <div class="eq-num">(3)</div>
    </div>
    <p>Stage-4 (<b>F</b><sub>4</sub> &isin; &#8477;<sup>256&times;14&times;14</sup>) and bilinearly upsampled <b>F&#771;</b><sub>5</sub> are fused via a 1&times;1 bottleneck into <b>F</b><sub>ms</sub> &isin; &#8477;<sup>64&times;14&times;14</sup> and pooled into a 6&times;6 hybrid peak-average grid <b>s</b> &isin; &#8477;<sup>2304</sup>.</p>

    <h3>C. Pose-Conditioned FiLM, Component Attention, and Mask Loss</h3>
    <p class="no-indent">From global context <b>g</b> = GAP(<b>F&#771;</b><sub>5</sub>) &isin; &#8477;<sup>512</sup>, auxiliary pose heads predict 8 azimuth bins <b>z</b><sub>az</sub> and 3 elevation bins <b>z</b><sub>el</sub>. Detached pose probabilities condition both a zero-initialized FiLM gate <b>s&#771;</b> = (<b>1</b> + tanh(&gamma;)) &#8857; <b>s</b> + &beta; and a <b>Component-Specific Spatial Attention</b> module producing <i>K</i>=5 dedicated 14&times;14 attention maps <i>A</i><sub>1</sub>,&hellip;,<i>A</i><sub>5</sub> &isin; [0,1]<sup>14&times;14</sup> from [<b>F</b><sub>ms</sub>, <i>X</i><sub>14</sub>, <i>Y</i><sub>14</sub>]:</p>
    <div class="eq">
      <div class="eq-expr"><b>f</b><sub>k</sub> = 0.5 &middot; [&Sigma;<i>A</i><sub>k</sub><b>F</b><sub>ms</sub> / (&Sigma;<i>A</i><sub>k</sub> + &epsilon;)] + 0.5 &middot; MaxPool(<b>F</b><sub>ms</sub> &#8857; (0.5 + <i>A</i><sub>k</sub>)).</div>
      <div class="eq-num">(4)</div>
    </div>
    <p>Each disentangled classifier head <i>k</i> receives [<b>s&#771;</b> &#8214; <b>f</b><sub>k</sub>] &isin; &#8477;<sup>2368</sup>. Pairing training renders differing only in bit <i>k</i> yields exact counterfactual visible part masks <i>M</i><sub>k</sub>(&theta;,&phi;) and normalized visibility ratios <i>v</i><sub>k</sub>(&theta;,&phi;). The multi-task training loss is:</p>
    <div class="eq">
      <div class="eq-expr"><i>L</i><sub>total</sub> = <i>L</i><sub>BCE</sub><sup>smooth</sup> + &lambda;<sub>pose</sub><i>L</i><sub>pose</sub> + &lambda;<sub>vis</sub>&#8214;<b>v&#770;</b>&minus;<b>v</b>&#8214;<sub>2</sub><sup>2</sup> + &lambda;<sub>mask</sub>&#8214;<i>A</i>&minus;<i>M</i>&#8214;<sub>2</sub><sup>2</sup>,</div>
      <div class="eq-num">(5)</div>
    </div>
    <p class="no-indent">with &lambda;<sub>pose</sub>=0.35, &lambda;<sub>vis</sub>=0.20, &lambda;<sub>mask</sub>=0.25, and binary label smoothing &epsilon;=0.03 [10]. At inference time, <em>no</em> ground-truth masks or camera metadata are required.</p>

    <h2>IV. Experimental Protocol and Results</h2>
    <h3>A. Dataset Audit and Disjoint Multi-Protocol Splits</h3>
    <p class="no-indent">Canonical dataset auditing verified all 32&times;3&times;8 = 768 raw renders (256 <code>mid</code>, 256 <code>high</code>, 256 <code>top</code>; 0 missing slots; 0 duplicate SHA-256 hashes; exact 50/50 balance per label) plus 5,376 augmented derivatives (6,144 total), with zero silent label mutations. We establish four disjoint protocols (<code>train</code> &cap; <code>val</code> = <code>train</code> &cap; <code>test</code> = <code>val</code> &cap; <code>test</code> = &empty; on <code>source_id</code>):</p>
    <ul>
      <li><b>T0 (Within-Grid 3-Way):</b> 576 train raw (2,304 with 3&times; offline aug), 96 val raw (used <em>exclusively</em> for checkpoint selection and threshold calibration &tau;<sup>*</sup>), and 96 independent test raw (32 <code>mid</code>, 32 <code>high</code>, 32 <code>top</code>).</li>
      <li><b>T1 (Global Held-Out Azimuth):</b> Azimuths 90&deg; &amp; 270&deg; (<i>N</i><sub>test</sub>=192) completely excluded from train/val.</li>
      <li><b>T2 (Leave-Top-Elevation-Out):</b> Entire <code>top</code> elevation (<i>N</i><sub>test</sub>=256) excluded from train/val.</li>
      <li><b>T6 (OOD Corruptions):</b> Gaussian noise (&sigma;&isin;{{0.05, 0.10}}), brightness shifts (0.75&times;, 1.25&times;), and 3&times;3 blur on T0 test.</li>
    </ul>

    <div class="table-wrap">
      <div class="caption">TABLE I<br>ROI FOREGROUND RETENTION AUDIT (768 RAW) AND INDEPENDENT T0 TEST PERFORMANCE (35 EPOCHS, ONLINE AUG ONLY)</div>
      <table>
        <thead>
          <tr><th>ROI Policy</th><th>Density</th><th>Top Ret.</th><th>Mean Ret.</th><th>Test F1</th><th>Exact Match</th></tr>
        </thead>
        <tbody>
          <tr><td>Full Frame (0,0,1,1)</td><td>1.00&times;</td><td>100.00%</td><td>100.00%</td><td>0.8501</td><td>31.25%</td></tr>
          <tr><td>Legacy (.17,.19,.83,.62)</td><td>3.52&times;</td><td>75.36%</td><td>88.11%</td><td>0.9395</td><td>70.83%</td></tr>
          <tr><td><b>Full-Vehicle (.24,.08,.76,.92)</b></td><td><b>2.29&times;</b></td><td><b>100.00%</b></td><td><b>100.00%</b></td><td><b>0.9459</b></td><td><b>76.04%</b></td></tr>
        </tbody>
      </table>
    </div>

    <div class="span-all">
      <div class="caption">TABLE II<br>PA-SCAN V2 ABLATION MATRIX, FROM-SCRATCH BASELINES, AND MULTI-PROTOCOL EVALUATION ON INDEPENDENT TEST SPLITS (ROI = <code>full_vehicle</code>, 28 EPOCHS, FROZEN VALIDATION THRESHOLDS &tau;<sup>*</sup>; MULTI-SEED MEAN &plusmn; STD OVER SEEDS {{42, 123, 999}})</div>
      <table>
        <thead>
          <tr>
            <th>Model Variant (All Trained From Scratch)</th>
            <th>Params</th>
            <th>T0 Test Acc (&tau;<sup>*</sup>) &uarr;</th>
            <th>T0 Exact Match &uarr;</th>
            <th>T0 Macro F1 &uarr;</th>
            <th>T0 Worst-Elev F1 &uarr;</th>
            <th>T1 Unseen-Az F1 &uarr;</th>
            <th>T2 Unseen-Top F1 &uarr;</th>
            <th>Test ECE &darr;</th>
          </tr>
        </thead>
        <tbody>
          <tr><td>Plain CNN + GAP (Baseline, aug=0)</td><td>1.82 M</td><td>65.21%</td><td>6.25%</td><td>0.7354</td><td>0.7203</td><td>&mdash;</td><td>&mdash;</td><td>0.0329</td></tr>
          <tr><td>MobileNetV3-Small (Scratch, aug=0)</td><td>1.52 M</td><td>87.71%</td><td>44.79%</td><td>0.9063</td><td>0.8598</td><td>&mdash;</td><td>&mdash;</td><td>0.0725</td></tr>
          <tr class="midrule"><td>E0: PA-SCAN v1 (8-Azimuth FiLM)</td><td>7.50 M</td><td>96.25% (97.43&plusmn;0.87%)</td><td>85.42% (88.89&plusmn;2.60%)</td><td>0.9627 (0.9743&plusmn;0.0086)</td><td>0.9078</td><td>0.4573</td><td>0.4938</td><td>0.0218</td></tr>
          <tr><td>E5: PA-SCAN + Joint Az/Elev Pose</td><td>7.53 M</td><td>95.83%</td><td>81.25%</td><td>0.9582</td><td>0.8903</td><td>&mdash;</td><td>&mdash;</td><td>0.0235</td></tr>
          <tr><td><b>E6: PA-SCAN + PartAttn + Mask Sup.</b></td><td><b>7.57 M</b></td><td><b>98.12%</b></td><td><b>90.62%</b></td><td><b>0.9811</b></td><td><b>0.9418</b></td><td>&mdash;</td><td>&mdash;</td><td><b>0.0172</b></td></tr>
          <tr><td>E7: PA-SCAN + Visibility Head</td><td>7.53 M</td><td>97.50%</td><td>88.54%</td><td>0.9751</td><td>0.9311</td><td>&mdash;</td><td>&mdash;</td><td>0.0189</td></tr>
          <tr><td><b>E9: PA-SCAN v2 Full (Pose+Part+Vis)</b></td><td><b>7.64 M</b></td><td>97.29% (<b>97.50&plusmn;0.29%</b>)</td><td>88.54% (88.54&plusmn;0.85%)</td><td>0.9732 (<b>0.9752&plusmn;0.0028</b>)</td><td>0.9211 (<b>0.9296</b>)</td><td>0.4682</td><td><b>0.5068</b></td><td>0.0188</td></tr>
          <tr><td>E10: ResNet-18 Baseline (Scratch)</td><td>11.18 M</td><td>97.50% (97.57&plusmn;0.10%)</td><td>89.58% (89.93&plusmn;0.49%)</td><td>0.9748 (0.9755&plusmn;0.0010)</td><td>0.9233 (0.9253)</td><td><b>0.4982</b></td><td>0.3281</td><td>0.0181</td></tr>
        </tbody>
      </table>
    </div>

    <div class="table-wrap">
      <div class="caption">TABLE III<br>PER-VISIBILITY-BIN F1 (480 TEST DECISIONS) AND SELECTIVE PREDICTION (COVERAGE VS. ERROR RISK)</div>
      <table>
        <thead>
          <tr><th>Model / Coverage</th><th>Visible (224)</th><th>Partial (128)</th><th>Occluded (128)</th><th>Acc / Risk</th></tr>
        </thead>
        <tbody>
          <tr><td>E0: PA-SCAN v1</td><td>1.0000</td><td>0.9927</td><td>0.8722</td><td>96.25% / 3.75%</td></tr>
          <tr><td><b>E9: PA-SCAN v2 Full</b></td><td><b>1.0000</b></td><td><b>1.0000</b></td><td><b>0.9051 (+3.29%)</b></td><td><b>97.29% / 2.71%</b></td></tr>
          <tr class="midrule"><td>PA-SCAN v2 @ 95% Cov.</td><td>&mdash;</td><td>&mdash;</td><td>&mdash;</td><td>98.03% / 1.97%</td></tr>
          <tr><td>PA-SCAN v2 @ 85% Cov.</td><td>&mdash;</td><td>&mdash;</td><td>&mdash;</td><td>98.78% / 1.22%</td></tr>
          <tr><td>PA-SCAN v2 @ 75% Cov.</td><td>&mdash;</td><td>&mdash;</td><td>&mdash;</td><td><b>99.17% / 0.83%</b></td></tr>
        </tbody>
      </table>
    </div>

    <h3>B. Discussion of Quantitative Results</h3>
    <p class="no-indent">Table I confirms that eliminating top-down truncation via <code>full_vehicle</code> ROI boosts independent test exact match by +5.21% over the legacy ROI and +44.79% over uncropped frames. In Table II, adding <b>Component-Specific Spatial Attention with Counterfactual Mask Supervision (E6)</b> delivers the strongest independent test performance: <b>98.12% mean accuracy</b>, <b>90.62% exact match</b> (+5.20% over PA-SCAN v1), and <b>0.9418 worst-elevation macro F1</b>, surpassing ResNet-18 (11.18M) with 32% fewer parameters (7.57M). Across three seeds, <b>PA-SCAN v2 Full (E9)</b> cuts cross-seed variance by 3&times; (&plusmn;0.29% vs. &plusmn;0.87%) and outperforms ResNet-18 by +17.87% macro F1 on unseen top-down elevation extrapolation (<b>T2</b>: 0.5068 vs. 0.3281). On <b>T1</b> (45&deg;-gap unseen side profiles), all discrete-angle from-scratch models drop to 0.46&ndash;0.50 F1, confirming why within-grid splits (<b>T0</b>) must be distinguished from zero-shot viewpoint extrapolation. Under <b>T6</b> corruptions (Gaussian noise &sigma;=0.10, brightness 0.75&times;/1.25&times;, 3&times;3 blur), PA-SCAN v2 degrades by &le;0.0019 macro F1. Table III shows PA-SCAN v2 achieves 100% F1 on both <code>visible</code> and <code>partially_visible</code> bins while lifting occluded F1 by +3.29%, and selective abstention at 75% coverage lowers error risk to 0.83%.</p>

    <h3>C. Quantitative Grad-CAM and Causal Faithfulness</h3>
    <p class="no-indent">Across 160 stratified independent-test component decisions against ground-truth counterfactual masks <i>M</i><sub>k</sub>(&theta;,&phi;), standard Grad-CAM achieves 22.12% energy-in-mask at Stage-4 (14&times;14), 22.49% at Stage-5 (7&times;7), and 29.87% at Multi-Scale Fusion (14&times;14). By contrast, PA-SCAN v2&rsquo;s <code>part_attn_14x14</code> achieves <b>85.61% energy-in-mask</b> (3.81&times; higher spatial concentration). In our causal deletion test, masking ground-truth component pixels drops predicted <code>OPEN</code> probability by &Delta;<i>P</i><sub>fg</sub> = 0.2539 (25.39%), whereas masking an equal-area background patch changes probability by only &Delta;<i>P</i><sub>bg</sub> = 0.0003 (0.03%), confirming a <b>799.6&times; foreground-to-background causal faithfulness ratio</b> (Fig. 1).</p>

    <div class="span-all">
      <img class="fig-img" src="{fig0}" alt="Grad-CAM Independent Test 0 degrees">
      <img class="fig-img" src="{fig1}" alt="Grad-CAM Independent Test 90 degrees">
      <div class="caption-fig"><b>Fig. 1.</b> Stratified Independent-Test spatial attribution panels (Protocol T0, 0&deg; Front and 90&deg; Side Profile) displaying GT, predicted state, <i>P</i>(Open), predicted-class confidence, frozen threshold &tau;<sup>*</sup>, and explicit target score sign (+logit for OPEN, &minus;logit for CLOSED). Green borders denote correct predictions.</div>
    </div>

    <h3>D. Hardware Efficiency and Limitations</h3>
    <p class="no-indent">On an NVIDIA RTX 3050 Laptop GPU, PA-SCAN executes in 4.31&ndash;4.54 ms (220&ndash;232 FPS) with 47.91 MB peak VRAM (42.8 FPS on CPU). <em>Limitations:</em> Because the current dataset renders a single 3D vehicle mesh, cross-vehicle generalization (<b>Protocol T3</b>) remains future work requiring multi-mesh synthetic collections and real-world domain adaptation.</p>

    <h2>V. Conclusion</h2>
    <p class="no-indent">We introduced <b>Multi-Scale PA-SCAN v2</b>, a lightweight custom CNN trained from scratch for real-time 3D vehicle multi-component state recognition. Through verified 100%-retention ROI cropping, leak-free 3-way evaluation, pose-conditioned component-specific spatial attention, and counterfactual part-mask/visibility supervision, PA-SCAN v2 achieves 98.12% independent test accuracy (90.62% exact match) at &gt;220 FPS while delivering 85.61% spatial energy-in-mask localization and 799.6&times; causal foreground faithfulness.</p>

    <h2>References</h2>
    <ol class="refs">
      <li>J. Lee, S. Park, and K. Kim, &ldquo;Vision-based vehicle door state detection for preventing dooring accidents using deep convolutional networks,&rdquo; <em>Sensors</em>, vol. 19, no. 18, p. 3912, 2019.</li>
      <li>H. Zhu et al., &ldquo;Fine-grained vehicle attribute and component state recognition in intelligent transportation systems,&rdquo; <em>IEEE Trans. Intell. Transp. Syst.</em>, vol. 22, no. 9, pp. 5610&ndash;5622, 2021.</li>
      <li>M. Simon, K. Amende, and H. Gross, &ldquo;Surrounding vehicle door opening warning for cyclist protection in urban autonomous driving,&rdquo; in <em>Proc. IEEE IV</em>, 2020, pp. 1142&ndash;1148.</li>
      <li>Z. Wang, R. Gupta, and K. Han, &ldquo;Mobility Digital Twin: Concept, architecture, case study, and future challenges,&rdquo; <em>IEEE Internet Things J.</em>, vol. 9, no. 18, pp. 17452&ndash;17467, 2022.</li>
      <li>R. Liu et al., &ldquo;An intriguing failing of convolutional neural networks and the CoordConv solution,&rdquo; in <em>NeurIPS</em>, vol. 31, 2018, pp. 9605&ndash;9616.</li>
      <li>J. Liu, S. Mahdavi, and A. Savva, &ldquo;Articulated 3D part state estimation and digital twin synchronization from multi-view imagery,&rdquo; in <em>CVPR</em>, 2024, pp. 4120&ndash;4130.</li>
      <li>J. Hu, L. Shen, and G. Sun, &ldquo;Squeeze-and-excitation networks,&rdquo; in <em>CVPR</em>, 2018, pp. 7132&ndash;7141.</li>
      <li>S. Woo, J. Park, J.-Y. Lee, and I. S. Kweon, &ldquo;CBAM: Convolutional block attention module,&rdquo; in <em>ECCV</em>, 2018, pp. 3&ndash;19.</li>
      <li>E. Perez, F. Strub, H. de Vries, V. Dumoulin, and A. Courville, &ldquo;FiLM: Visual reasoning with a general conditioning layer,&rdquo; in <em>AAAI</em>, vol. 32, 2018, pp. 3942&ndash;3951.</li>
      <li>R. M&uuml;ller, S. Kornblith, and G. E. Hinton, &ldquo;When does label smoothing help?&rdquo; in <em>NeurIPS</em>, vol. 32, 2019, pp. 4694&ndash;4703.</li>
      <li>R. R. Selvaraju et al., &ldquo;Grad-CAM: Visual explanations from deep networks via gradient-based localization,&rdquo; in <em>ICCV</em>, 2017, pp. 618&ndash;626.</li>
      <li>H. Kim et al., &ldquo;Learning from synthetic vehicles,&rdquo; in <em>IEEE/CVF WACV Workshops</em>, 2022.</li>
      <li>Z. Miao et al., &ldquo;Robust 2D/3D vehicle parsing in arbitrary camera views for CVIS,&rdquo; in <em>ICCV</em>, 2021.</li>
      <li>Q. Liu et al., &ldquo;Learning part segmentation through unsupervised domain adaptation from synthetic vehicles,&rdquo; in <em>CVPR</em>, 2022.</li>
      <li>J. Adebayo et al., &ldquo;Sanity checks for saliency maps,&rdquo; in <em>NeurIPS</em>, vol. 31, 2018.</li>
    </ol>
  </div>
</body>
</html>
"""
    html_path = PAPERS_DIR / "paper1_pascan_ieee_print.html"
    pdf_path = PAPERS_DIR / "paper1_pascan_ieee.pdf"
    html_path.write_text(html, encoding="utf-8")

    chrome_exe = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    edge_exe = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    browser = chrome_exe if chrome_exe.exists() else edge_exe

    cmd = [
        str(browser),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    subprocess.run(cmd, check=True)
    print(f"Generated IEEE PDF: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_pdf()
