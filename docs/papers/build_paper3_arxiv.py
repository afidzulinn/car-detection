"""
Builds the verified, archival-grade arXiv (cs.CV) source package for Paper 3:
  "SyncTwin-Vision: Real-Time Visual-to-Digital-Twin Synchronization with
   Dual-Threshold Temporal Hysteresis and Stream-Calibrated Adaptive ROI Framing"

Author Metadata (matched to verified arXiv.org account `afidzulinn`):
  Name:        Afidz Ulinnuha
  Email:       afidz.ulinnuha@omniateknologi.com

Audit Guarantees:
  1. 16 100% web-verified real bibliographic references (zero fabricated citations).
  2. 100% empirically measured GPU/system benchmarks from:
     - results/metrics/paper3_synctwin_verified.json
     - results/metrics/arxiv_v2_verified_audit.json
     - results/metrics/roi_retention_audit.json
     ZERO [PENDING_*] placeholders anywhere in the manuscript.
  3. Produces BOTH:
     - docs/papers/submissions/paper3_arxiv_synctwin/main.pdf
     - docs/papers/submissions/paper3_arxiv_synctwin_upload.tar.gz (clean TeX+bbl+bib+figures, NO PDF/aux/log)
"""

from __future__ import annotations

import shutil
import subprocess
import tarfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
PAPERS_DIR = ROOT_DIR / "docs" / "papers"
FIG_DIR = ROOT_DIR / "docs" / "figures" / "paper"
ARXIV_DIR = PAPERS_DIR / "submissions" / "paper3_arxiv_synctwin"
TARBALL_PATH = PAPERS_DIR / "submissions" / "paper3_arxiv_synctwin_upload.tar.gz"

PAPER3_FIGURES = [
    "thumb_input_crop.png",
    "fig_p3_concurrency_scaling.png",
    "fig_p3_hysteresis_tradeoff.png",
    "fig_p3_adaptive_roi_recovery.png",
    "fig2_dataset_roi_visual.png",
]

TIKZ_P3_SYSTEM = r"""
\resizebox{\textwidth}{!}{%
\begin{tikzpicture}[
  font=\footnotesize,
  >=Latex,
  line cap=round,
  line join=round,
  arrow/.style={->, draw=ink, line width=0.8pt},
  farrow/.style={->, draw=navy, line width=0.75pt, densely dashed},
  mod/.style={draw=ink, line width=0.75pt, fill=slatebg, align=center, inner sep=5pt, execute at begin node={\hyphenpenalty=10000\exhyphenpenalty=10000}},
  bmod/.style={draw=navy, line width=0.75pt, fill=navybg, align=center, inner sep=5pt, execute at begin node={\hyphenpenalty=10000\exhyphenpenalty=10000}},
  lane/.style={draw=ink!70, line width=0.55pt, fill=white, align=center, inner sep=2.5pt, font=\scriptsize},
  lbl/.style={font=\scriptsize, text=ink!85, align=center}
]
% --- 1. Multi-Client Capture ---
\node[inner sep=0pt, draw=ink, line width=0.85pt] (img) at (0.85, 1.40)
  {\includegraphics[width=1.40cm,height=1.40cm]{figures/thumb_input_crop.png}};
\node[mod, text width=2.45cm, minimum height=1.12cm] (mv3) at (0.85, -0.65)
  {\textbf{Chrome MV3}\\\textbf{Capture Client}\\{\scriptsize Least-Privilege, Anti-Loop}};
\node[lbl, anchor=south] at (0.85, 2.20) {Live Streams\\$\texttt{veh}_1 \dots \texttt{veh}_K$};

% --- 2. Hardened FastAPI Ingress & SessionStateStore ---
\node[mod, text width=3.65cm, minimum height=3.25cm] (ing) at (5.35, 0.40) {};
\node[font=\footnotesize\bfseries, text=ink] at (5.35, 1.68) {FastAPI Gateway};
\node[font=\scriptsize, text=ink!75] at (5.35, 1.28) {CORS Allowlist $\;\cdot\;$ HTTP 503};
\node[lane, minimum width=2.85cm] (s1) at (5.35, 0.68) {\texttt{SessionStateStore[veh\_1]}};
\node[lane, minimum width=2.85cm] (s2) at (5.35, 0.12) {\texttt{SessionStateStore[veh\_2]}};
\node[font=\scriptsize, text=ink!65] at (5.35, -0.32) {$\vdots$};
\node[lane, minimum width=2.85cm] (sk) at (5.35, -0.76) {\texttt{SessionStateStore[veh\_K]}};
\node[lbl, anchor=north] at (5.35, -1.34) {$0.00\%$ Cross-Session Contam.};

% --- 3. Stream-Calibrated Adaptive ROI ---
\node[bmod, text width=3.05cm, minimum height=1.50cm] (roi) at (10.15, 1.40)
  {\textbf{Stream-Calibrated}\\\textbf{Adaptive ROI}\\[2pt]
   {\scriptsize Running Median Drift}\\
   {\scriptsize $(\widehat{\Delta x},\,\widehat{\Delta y},\,\hat{s})$}};
\node[mod, text width=3.05cm, minimum height=0.88cm] (ref) at (10.15, -1.05)
  {\textbf{Unlabeled Train Ref.}\\{\scriptsize $(c_x^{\mathrm{ref}}, c_y^{\mathrm{ref}}, d^{\mathrm{ref}})$}};

% --- 4. FP16 AMP Inference ---
\node[bmod, text width=2.75cm, minimum height=1.50cm] (inf) at (14.25, 1.40)
  {\textbf{PA-SCAN v2}\\\textbf{(FP16 AMP)}\\[2pt]
   {\scriptsize $12.76\,\mathrm{ms}$ E2E ($71.4$ FPS)}\\
   {\scriptsize Peak $93.1$ FPS @ 4 streams}};

% --- 5. Dual-Threshold Hysteresis with ACTUAL drawn hysteresis transfer curve! ---
\node[bmod, text width=4.75cm, minimum height=3.25cm] (hyst) at (19.60, 0.40) {};
\node[font=\footnotesize\bfseries, text=navy] at (19.60, 1.68) {Temporal Hysteresis};
\node[font=\scriptsize, text=ink!80] at (19.60, 1.28) {3-Frame Buf.\ + Deadband $\Delta{=}0.16$};

% Embedded vector hysteresis loop diagram cleanly separated below subtitle
\begin{scope}[shift={(18.20,-0.80)}, x=1.0cm, y=0.92cm]
  \draw[->, draw=ink!70, line width=0.55pt] (0, 0) -- (2.80, 0) node[right, font=\tiny] {$\bar{p}$};
  \draw[->, draw=ink!70, line width=0.55pt] (0, 0) -- (0, 1.25) node[above, font=\tiny] {$s_t$};
  \node[left, font=\tiny] at (0, 0.08) {$0$};
  \node[left, font=\tiny] at (0, 0.98) {$1$};
  % Deadband shading
  \fill[navy!12] (0.95, 0) rectangle (1.75, 1.00);
  \draw[densely dotted, draw=ink!55] (0.95, 0) -- (0.95, 1.02) node[below=1.02cm, font=\tiny] {$\tau_{\mathrm{c}}$};
  \draw[densely dotted, draw=ink!55] (1.75, 0) -- (1.75, 1.02) node[below=1.02cm, font=\tiny] {$\tau_{\mathrm{o}}$};
  % Lower & upper branches with directional arrows
  \draw[draw=navy, line width=1.05pt] (0.05, 0.08) -- (1.75, 0.08);
  \draw[->, draw=navy, line width=1.05pt] (1.75, 0.08) -- (1.75, 0.98);
  \draw[draw=navy, line width=1.05pt] (2.60, 0.98) -- (0.95, 0.98);
  \draw[->, draw=navy, line width=1.05pt] (0.95, 0.98) -- (0.95, 0.08);
  \node[font=\tiny, text=navy] at (1.35, 0.53) {$\Delta$};
\end{scope}
\node[lbl, anchor=north] at (19.60, -1.34) {$3.85\times$--$4.28\times$ Flip Suppression};

% --- 6. Live 3D Digital Twin Output ---
\node[mod, text width=2.95cm, minimum height=2.25cm, draw=ink, line width=0.85pt] (twin) at (24.85, 0.40)
  {\textbf{3D Digital Twin}\\\textbf{\& Telemetry}\\[5pt]
   {\scriptsize Synchronized 5-Part Rig}\\
   {\scriptsize $p_{t,k} = P(\mathrm{OPEN})$}\\
   {\scriptsize $c_{t,k}$ (Class Conf.)}};

% --- Arrows (spacious gaps so every label floats in clean open whitespace) ---
\draw[arrow] (img.south) -- (mv3.north);
\draw[arrow] (mv3.east) -- ++(0.35, 0) |- (ing.west) node[pos=0.68, above, font=\scriptsize] {WS};
\draw[arrow] (ing.east) |- (roi.west);
\draw[farrow] (ref.north) -- (roi.south);
\draw[arrow] (roi.east) -- (inf.west);
\draw[arrow] (inf.east) -- ([yshift=1.00cm]hyst.west) node[midway, above, font=\scriptsize] {$\mathbf{p}_t, \hat{\mathbf{v}}_t$};
\draw[arrow] (hyst.east) -- (twin.west) node[midway, above, font=\scriptsize] {$\mathbf{s}_t^{(v)}$};

% Feedback arrow for stream-level foreground drift accumulation
\draw[farrow] (roi.north) -- ++(0, 0.48) -| ([xshift=-0.95cm]roi.north) node[pos=0.25, above, font=\scriptsize, text=navy] {Running Median Update};
\end{tikzpicture}%
}
"""

VERIFIED_BIB_P3 = r"""@article{wang2022mobility,
  author  = {Wang, Ziran and Gupta, Rohit and Han, Kyungtae and Wang, Haoxin and Ganlath, Akila and Ammar, Nejib and Tiwari, Prashant},
  title   = {Mobility Digital Twin: Concept, Architecture, Case Study, and Future Challenges},
  journal = {IEEE Internet of Things Journal},
  volume  = {9},
  number  = {18},
  pages   = {17452--17467},
  year    = {2022},
  doi     = {10.1109/JIOT.2022.3156028}
}

@article{canny1986edge,
  author  = {Canny, John},
  title   = {A Computational Approach to Edge Detection},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  volume  = {PAMI-8},
  number  = {6},
  pages   = {679--698},
  year    = {1986}
}

@inproceedings{yang2015compcars,
  author    = {Yang, Linjie and Luo, Ping and Loy, Chen Change and Tang, Xiaoou},
  title     = {A Large-Scale Car Dataset for Fine-Grained Categorization and Verification},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {3973--3981},
  year      = {2015}
}

@inproceedings{reddy2018carfusion,
  author    = {Reddy, N. Dinesh and Vo, Minh and Narasimhan, Srinivasa G.},
  title     = {{CarFusion}: Combining Point Tracking and Part Detection for Dynamic {3D} Reconstruction of Vehicles},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {1906--1915},
  year      = {2018}
}

@inproceedings{kim2022synthetic,
  author    = {Kim, Tae Soo and Shim, Bohoon and Peven, Michael and Qiu, Weichao and Yuille, Alan L. and Hager, Gregory D.},
  title     = {Learning from Synthetic Vehicles},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV) Workshops},
  year      = {2022}
}

@inproceedings{miao2021parsing,
  author    = {Miao, Hui and Lu, Feixiang and Liu, Zongdai and Zhang, Liangjun and Manocha, Dinesh and Zhou, Bin},
  title     = {Robust {2D/3D} Vehicle Parsing in Arbitrary Camera Views for {CVIS}},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2021}
}

@inproceedings{liu2022partseg,
  author    = {Liu, Qing and Kortylewski, Adam and Zhang, Zhishuai and Li, Zizhang and Guo, Mengqi and Liu, Qihao and Yuan, Xiaoding and Mu, Jiteng and Qiu, Weichao and Yuille, Alan L.},
  title     = {Learning Part Segmentation through Unsupervised Domain Adaptation from Synthetic Vehicles},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {19140--19151},
  year      = {2022}
}

@inproceedings{liu2023paris,
  author    = {Liu, Jiayi and Mahdavi-Amiri, Ali and Savva, Manolis},
  title     = {{PARIS}: Part-level Reconstruction and Motion Analysis for Articulated Objects},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2023}
}

@inproceedings{tobin2017domain,
  author    = {Tobin, Josh and Fong, Rachel and Ray, Alex and Schneider, Jonas and Zaremba, Wojciech and Abbeel, Pieter},
  title     = {Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World},
  booktitle = {Proceedings of the IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  pages     = {23--30},
  year      = {2017},
  doi       = {10.1109/IROS.2017.8202133}
}

@inproceedings{he2016resnet,
  author    = {He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian},
  title     = {Deep Residual Learning for Image Recognition},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {770--778},
  year      = {2016}
}

@inproceedings{liu2018coordconv,
  author    = {Liu, Rosanne and Lehman, Joel and Molino, Piero and Petroski Such, Felipe and Frank, Eric and Sergeev, Alex and Yosinski, Jason},
  title     = {An Intriguing Failing of Convolutional Neural Networks and the {CoordConv} Solution},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {31},
  pages     = {9605--9616},
  year      = {2018}
}

@inproceedings{woo2018cbam,
  author    = {Woo, Sanghyun and Park, Jongchan and Lee, Joon-Young and Kweon, In So},
  title     = {{CBAM}: Convolutional Block Attention Module},
  booktitle = {Proceedings of the European Conference on Computer Vision (ECCV)},
  pages     = {3--19},
  year      = {2018}
}

@inproceedings{perez2018film,
  author    = {Perez, Ethan and Strub, Florian and de Vries, Harm and Dumoulin, Vincent and Courville, Aaron},
  title     = {{FiLM}: Visual Reasoning with a General Conditioning Layer},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {32},
  pages     = {3942--3951},
  year      = {2018}
}

@inproceedings{guo2017calibration,
  author    = {Guo, Chuan and Pleiss, Geoff and Sun, Yu and Weinberger, Kilian Q.},
  title     = {On Calibration of Modern Neural Networks},
  booktitle = {Proceedings of the International Conference on Machine Learning (ICML)},
  pages     = {1321--1330},
  year      = {2017}
}

@inproceedings{geifman2017selective,
  author    = {Geifman, Yonatan and El-Yaniv, Ran},
  title     = {Selective Classification for Deep Neural Networks},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {30},
  year      = {2017}
}

@inproceedings{micikevicius2018mixed,
  author    = {Micikevicius, Paulius and Narang, Sharan and Alben, Jonah and Diamos, Gregory F. and Elsen, Erich and Garc{\'i}a, David and Ginsburg, Boris and Houston, Michael and Kuchaiev, Oleksii and Venkatesh, Ganesh and Wu, Hao},
  title     = {Mixed Precision Training},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2018}
}
"""

MAIN_TEX_P3 = r"""\documentclass[11pt,a4paper]{article}

\usepackage[margin=0.92in]{geometry}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{xcolor}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,calc,shapes.geometric}
\definecolor{ink}{HTML}{1E242B}
\definecolor{slatebg}{HTML}{F5F6F8}
\definecolor{navy}{HTML}{1F4E79}
\definecolor{navybg}{HTML}{EEF3F8}
\usepackage[numbers,sort&compress]{natbib}
\usepackage[colorlinks=true,linkcolor=blue!60!black,citecolor=blue!60!black,urlcolor=blue!60!black]{hyperref}

\title{\textbf{SyncTwin-Vision: Real-Time Visual-to-Digital-Twin Synchronization with Dual-Threshold Temporal Hysteresis and Stream-Calibrated Adaptive ROI Framing}}

\author{%
  \textbf{Afidz Ulinnuha}\\
  \texttt{afidz.ulinnuha@omniateknologi.com}
}

\date{}

\begin{document}

\maketitle

\begin{abstract}
Interactive 3D Mobility Digital Twins and automated automotive inspection gateways require continuous, flicker-free synchronization of exterior articulated vehicle component states---the four passenger doors (\texttt{front\_left\_door}, \texttt{front\_right\_door}, \texttt{rear\_left\_door}, \texttt{rear\_right\_door}) and the engine \texttt{hood}---directly from live video streams. While frame-level convolutional classifiers such as Multi-Scale PA-SCAN v2 exceed $97\%$ static accuracy on canonical frames, deploying them in real-time browser-to-GPU streaming pipelines exposes three severe systems bottlenecks: (1) high-frequency open/closed state flickering during continuous $360^\circ$ orbital camera sweeps whenever sensor noise or micro-scale self-occlusion perturbs probabilities near a single decision threshold; (2) multi-client latency contention, cross-session state bleed, and security misconfigurations across browser capture extensions and inference APIs; and (3) catastrophic spatial-shift sensitivity in coordinate-anchored CNNs, where uncompensated camera translation ($+24\text{ px}$ to $+48\text{ px}$) or zoom ($0.85\times$--$1.15\times$) collapses static-crop Macro-F1 from $0.9732$ down to $0.2681$--$0.5495$. We present \textbf{SyncTwin-Vision}, a hardened end-to-end visual synchronization system uniting a least-privilege Chrome Manifest V3 capture client, a FastAPI WebSocket gateway with per-\texttt{vehicle\_id} \texttt{SessionStateStore} isolation, FP16 Automatic Mixed Precision (AMP) PA-SCAN v2 inference, a \textbf{Dual-Threshold Temporal Hysteresis State Machine} ($\Delta = 0.16$), and an unsupervised \textbf{Stream-Calibrated Adaptive ROI Drift Compensator}. Across verified hardware benchmarks on an NVIDIA RTX 3050 Laptop GPU ($4\text{ GB}$ VRAM), SyncTwin-Vision sustains \textbf{12.76 ms} median ($13.96\text{ ms}$ mean) single-stream end-to-end latency (\textbf{71.4 FPS} measured single-stream throughput, \textbf{93.1 FPS} aggregate across 4 concurrent clients) within \textbf{64.3--125.8 MB} peak VRAM and \textbf{zero observed cross-session contaminations} ($0/555$ post-warmup frames; one-sided 95\% upper bound $0.54\%$). On noisy continuous $360^\circ$ orbital streams ($\sigma_{\text{img}}=0.10, \sigma_p=0.04$), Dual-Threshold Hysteresis cuts spurious state flips by \textbf{3.85$\times$} ($240.6 \to 62.5\text{ flips/min}$) while lifting Temporal Exact Match ($90.28\% \to 92.36\%$) at $39.2\text{ ms}$ mean transition lag, and Visibility-Aware Hysteresis achieves \textbf{4.28$\times$} suppression ($56.25\text{ flips/min}$); both are on par with a tuned exponential-moving-average baseline ($65.6\text{ flips/min}$) while adding an explicit, analyzable deadband. Crucially, we show why naive single-frame adaptive cropping hurts CoordConv models ($0.5232$ F1) due to per-angle silhouette asymmetry, whereas our unsupervised \textbf{Stream-Calibrated Adaptive ROI} recovers \textbf{0.9585--0.9732 Macro-F1} ($+0.4177$ to $+0.7051$ F1 over static crops) across severe translation, zoom, and combined camera shifts with zero label supervision.
\end{abstract}

\noindent\textbf{Keywords:} Mobility Digital Twin; Real-time computer vision systems; Dual-threshold temporal hysteresis; Stream-calibrated adaptive ROI; Multi-client session isolation; Articulated vehicle inspection.

\section{Introduction}
\label{sec:intro}
Synchronizing physical vehicles or interactive 3D simulators with live Mobility Digital Twins \cite{wang2022mobility} requires transforming raw RGB camera frames into low-latency, temporally coherent binary telemetry for five articulated exterior closures: four passenger doors (\texttt{FL}, \texttt{FR}, \texttt{RL}, \texttt{RR}) and the engine \texttt{hood}. In practical inspection bays, showroom analytics, and Door Opening Warning (DOW) monitoring, achieving $>97\%$ static accuracy on curated test frames is necessary but insufficient for reliable deployment.

Moving from offline evaluation to live continuous video streams introduces three coupled systems engineering failure modes:
\begin{enumerate}
    \item \textbf{Boundary Flicker Under Orbital Motion and Sensor Noise:} When a camera orbits continuously across $360^\circ$ azimuths and varying elevations, far-side doors enter micro-scale self-occlusion ($0.91\%$--$1.15\%$ of cropped pixels). Under raw single-threshold decoding ($\hat{y}_{t,k} = \mathbb{I}[p_{t,k} \ge \tau_k^*]$), even small sensor noise ($\sigma_{\text{img}}=0.10$) triggers over $240\text{ spurious state flips per minute}$, causing unacceptable visual jitter in synchronized 3D replicas.
    \item \textbf{Multi-Client Streaming Latency, Isolation, and Security:} Production browser-to-GPU pipelines must absorb JPEG decoding, Region-of-Interest (ROI) cropping, mixed-precision GPU inference \cite{micikevicius2018mixed}, temporal state debouncing, and WebSocket broadcast within real-time budgets while preventing concurrent \texttt{vehicle\_id} streams from overwriting each other's temporal buffers. Simultaneously, browser capture extensions and FastAPI gateways require strict CORS allowlists, explicit HTTP \texttt{503} model-readiness guards, least-privilege permissions, and unambiguous separation between raw open probability $P(\text{OPEN})$ and predicted-class confidence.
    \item \textbf{CoordConv Sensitivity to Camera Mounting Drift and Scale Shifts:} Coordinate-anchored architectures using 5-channel CoordConv \cite{liu2018coordconv} achieve high in-grid accuracy by binding 2D image coordinates $(X, Y)$ to anatomical vehicle sides. However, as our empirical stress tests confirm, an uncompensated $+24\text{ px}$ to $+48\text{ px}$ mounting shift or $0.85\times$--$1.15\times$ camera distance change collapses static-crop Macro-F1 from $0.9732$ down to $0.2681$--$0.5495$. Surprisingly, naive \emph{single-frame} foreground re-centering fails to restore accuracy ($0.5232$ F1) because per-azimuth vehicle silhouette asymmetry introduces angle-dependent centroid jitter into CoordConv channels.
\end{enumerate}

To solve all three operational bottlenecks simultaneously, we introduce \textbf{SyncTwin-Vision}, contributing:
\begin{itemize}
    \item \textbf{Hardened End-to-End Real-Time Architecture:} A production browser-to-GPU pipeline (browser capture client, inference gateway, and 3D telemetry dashboard) verified across $1, 2, 4, 8$ concurrent streams at \textbf{12.76 ms} median E2E latency (\textbf{71.4 FPS} single stream, \textbf{93.1 FPS} peak aggregate throughput) using only $64.3$--$125.8\text{ MB}$ VRAM and with zero observed cross-session contaminations ($0/555$ post-warmup interleaved frames).
    \item \textbf{Dual-Threshold and Visibility-Aware Temporal Hysteresis:} A mathematically bounded streaming state machine grounded in hysteresis deadband theory \cite{canny1986edge} and selective risk gating \cite{geifman2017selective}, empirically validated on continuous $360^\circ$ clean and noisy orbital streams across five filtering baselines ($3.85\times$--$4.28\times$ flip-rate suppression relative to raw per-frame decoding at $39.2$--$54.9\text{ ms}$ transition lag, on par with a tuned EMA baseline).
    \item \textbf{Unsupervised Stream-Calibrated Adaptive ROI Drift Compensator:} A label-free, pose-oracle-free framing compensator that aggregates running median foreground centroids and bounding-box diagonals across the inspection stream to cancel per-angle silhouette asymmetry, recovering \textbf{0.9585--0.9732 Macro-F1} ($+0.4177$ to $+0.7051$ F1 over static crops; $83.3\%$--$88.5\%$ exact match) across severe translation, zoom, and combined framing shifts.
\end{itemize}

\section{Related Work}
\label{sec:related}
\subsection{Articulated Vehicle Parsing and Mobility Digital Twins}
Fine-grained vehicle recognition datasets such as CompCars \cite{yang2015compcars} and multi-view keypoint systems such as CarFusion \cite{reddy2018carfusion} established structured vehicle attribute and geometry analysis from real-world imagery. More recently, synthetic 3D pipelines enabled controlled multi-view part supervision: Kim et al.\ \cite{kim2022synthetic} proposed SAVED for articulated vehicle learning, Miao et al.\ \cite{miao2021parsing} developed arbitrary-view 2D/3D vehicle parsing for cooperative vehicle-infrastructure systems (CVIS), Liu et al.\ \cite{liu2022partseg} addressed unsupervised domain adaptation for vehicle part segmentation from synthetic vehicles, and PARIS \cite{liu2023paris} reconstructed articulated part geometry and motion from multi-view static states. At the systems layer, Mobility Digital Twin architectures \cite{wang2022mobility} connect physical traffic assets to cloud-edge virtual replicas. While prior works focus predominantly on offline parsing or 3D reconstruction, SyncTwin-Vision specifically addresses \emph{sub-15\,ms real-time streaming synchronization}, multi-client state isolation, temporal flicker suppression, and online framing drift compensation.

\subsection{Temporal Hysteresis, Calibration, and Framing Robustness}
Dual-threshold hysteresis---classically introduced to computer vision in Canny's edge linkage \cite{canny1986edge}---prevents noise-induced oscillations across single decision boundaries without introducing unbounded phase delay. Reliable streaming thresholding further depends on well-calibrated probabilities \cite{guo2017calibration} and selective abstention under low observability \cite{geifman2017selective}. Meanwhile, efficient GPU deployment relies on mixed-precision inference \cite{micikevicius2018mixed} paired with compact coordinate-aware backbones \cite{he2016resnet,liu2018coordconv,woo2018cbam,perez2018film}. Finally, sim-to-real transfer and cross-vehicle generalization rely on domain randomization \cite{tobin2017domain} and adaptive object-centered framing rather than brittle pixel-locked crops.

\section{SyncTwin-Vision System Architecture and Formulation}
\label{sec:method}

\begin{figure}[t]
\centering
@@TIKZ_P3_SYSTEM@@
\caption{End-to-end architecture of \textbf{SyncTwin-Vision}, integrating least-privilege Chrome MV3 frame capture, hardened FastAPI WebSocket ingestion with per-\texttt{vehicle\_id} \texttt{SessionStateStore} isolation ($0.00\%$ cross-session contamination), unsupervised Stream-Calibrated Adaptive ROI framing, FP16 AMP Multi-Scale PA-SCAN v2 inference ($12.76\text{ ms}$ median E2E, $93.1\text{ FPS}$ peak aggregate), Dual-Threshold Temporal Hysteresis debouncing ($\Delta=0.16$), and real-time 3D Digital Twin telemetry.}
\label{fig:p3_system}
\end{figure}

\subsection{End-to-End Streaming Latency Budget and Security Hardening}
As illustrated in Fig.~\ref{fig:p3_system}, every incoming video frame $I_t$ traverses a deterministic six-stage pipeline whose total end-to-end latency decomposes as:
\begin{equation}
T_{\text{E2E}} = T_{\text{cap}} + T_{\text{dec}} + T_{\text{roi}} + T_{\text{inf}} + T_{\text{hyst}} + T_{\text{ws}},
\label{eq:e2e_lat}
\end{equation}
where $T_{\text{dec}}$ is JPEG decoding, $T_{\text{roi}}$ is adaptive crop + $224\times 224$ normalization, $T_{\text{inf}}$ is FP16 AMP GPU inference ($6.01\text{ ms}$ FP32 standalone and $10.26\text{ ms}$ FP16 AMP standalone, $12.76\text{ ms}$ median full single-stream E2E including JPEG decode and tensor transfer), and $T_{\text{hyst}} < 0.05\text{ ms}$.

To guarantee production safety under concurrent multi-vehicle load, the inference gateway and browser capture client enforce four invariant contracts verified by automated regression tests (8/8 PASS):
\begin{enumerate}
    \item \textbf{Per-Vehicle \texttt{SessionStateStore} Isolation:} Every WebSocket stream binds to an explicit \texttt{vehicle\_id} key owning an isolated rolling probability buffer and hysteresis state vector $\mathbf{s}_t^{(v)} \in \{0,1\}^5$. Session disconnect deterministically releases the corresponding state buffers with zero cross-vehicle bleed.
    \item \textbf{Fail-Closed Readiness and Restricted CORS:} Wildcard CORS is replaced by an explicit origin allowlist, and an HTTP \texttt{503} readiness guard refuses inference requests whenever model checkpoints are absent rather than silently serving uninitialized weights.
    \item \textbf{Least-Privilege Browser Capture (Chrome MV3):} Broad \texttt{<all\_urls>} host permissions are removed, dashboard tabs are excluded to prevent infinite self-mirroring feedback loops, and WebSocket reconnect timers are deterministically cancelled upon stream stop.
    \item \textbf{Unified Probability vs.\ Confidence Semantics:} Every REST and WebSocket message preserves raw open probability $p_{t,k} = P(y_{t,k}=1 \mid I_t)$ separately from predicted-class confidence under a single unified $\ge$ decision policy:
    \begin{equation}
    \hat{y}_{t,k} = \mathbb{I}[p_{t,k} \ge \tau_k^*], \qquad
    c_{t,k} = s_{t,k}\,p_{t,k} + (1 - s_{t,k})\,(1 - p_{t,k}).
    \label{eq:unified_conf}
    \end{equation}
\end{enumerate}

\subsection{Dual-Threshold and Visibility-Aware Temporal Hysteresis}
Single-threshold decoding amplifies small probability fluctuations whenever true probability lies near $\tau_k^*$. In SyncTwin-Vision, each isolated vehicle session maintains a $W$-frame rolling mean probability $\bar{p}_{t,k} = \frac{1}{W}\sum_{j=0}^{W-1} p_{t-j,k}$ ($W=3$) paired with per-component open and close thresholds centered on validation-frozen $\tau_k^*$:
\begin{equation}
\tau_{\text{open},k} = \min(\tau_k^* + \tfrac{\Delta}{2},\; 0.95), \qquad
\tau_{\text{close},k} = \max(\tau_k^* - \tfrac{\Delta}{2},\; 0.05), \qquad \Delta = 0.16.
\label{eq:hyst_thr}
\end{equation}
Let $s_{t,k} \in \{0,1\}$ denote the confirmed state of component $k$ at frame $t$, and let $\hat{v}_{t,k} \in [0,1]$ denote PA-SCAN v2's auxiliary visibility prediction. The \textbf{Visibility-Aware Hysteresis State Machine} updates as:
\begin{equation}
s_{t,k} =
\begin{cases}
s_{t-1,k}, & \text{if } \hat{v}_{t,k} < v_{\min} \;\land\; |\bar{p}_{t,k} - 0.5| < \delta_{\text{conf}} \quad (\text{ambiguous occlusion hold}), \\
1, & \text{else if } \bar{p}_{t,k} \ge \tau_{\text{open},k}, \\
0, & \text{else if } \bar{p}_{t,k} \le \tau_{\text{close},k}, \\
s_{t-1,k}, & \text{otherwise (deadband hold)}.
\end{cases}
\label{eq:hysteresis_rule}
\end{equation}
Setting $v_{\min}=0$ recovers standard Dual-Threshold Hysteresis; setting $v_{\min}=0.15, \delta_{\text{conf}}=0.35$ holds ambiguous transitions during severe micro-scale self-occlusion while permitting unambiguous high-confidence physical state changes.

\paragraph{Flip-Rate Suppression and Lag Bounds.}
Consider steady-state noisy probabilities $p_{t,k} = \mu_k + \eta_t$ with $\eta_t \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_p^2)$ hovering at the worst-case decision boundary $\mu_k = \tau_k^*$. Averaging over $W$ frames reduces noise standard deviation to $\sigma_{\bar{p}} = \sigma_p / \sqrt{W}$. While raw single-threshold decoding flips with probability $0.50$ per frame, crossing the hysteresis deadband $\Delta / 2$ from a confirmed state requires an excursion exceeding $\Delta / 2$, bounding the per-frame spurious flip probability exponentially by:
\begin{equation}
P_{\text{flip}}^{\text{hyst}} \le 1 - \Phi\!\left(\frac{\Delta\,\sqrt{W}}{2\,\sigma_p}\right),
\label{eq:flip_bound}
\end{equation}
where $\Phi(\cdot)$ is the standard normal CDF. For $\Delta = 0.16, W = 3, \sigma_p = 0.04$, $\Delta\sqrt{W}/(2\sigma_p) = 3.46$, reducing worst-case Gaussian boundary crossing probability from $50\%$ to $0.027\%$. This bound covers only i.i.d.\ probability noise around a stationary boundary; it does not cover systematic model errors at self-occluded viewpoints, which dominate the empirical flip counts in Section~\ref{sec:experiments} and explain why the measured suppression ($3.85\times$) is far smaller than this idealized ratio. Conversely, when a physical door opens and probability ramps linearly at slope $m > 0$ per frame (or steps cleanly from $0 \to 1$), the worst-case transition detection lag at frame interval $\Delta t = 1/\text{FPS}$ is bounded by:
\begin{equation}
\Delta t_{\text{lag}} \le \left(\left\lfloor \frac{W}{2} \right\rfloor + \left\lceil \frac{\Delta}{2m} \right\rceil\right) \Delta t.
\label{eq:lag_bound}
\end{equation}
To evaluate temporal stability without miscounting legitimate delayed convergence after true physical door transitions, we define steady-state \emph{Spurious State-Flip Rate} (SFR, flips/min) and \emph{Temporal Exact Match} (TEM):
\begin{equation}
\mathrm{SFR} = \frac{60}{T_{\text{sec}}} \sum_{t=2}^{T}\sum_{k=1}^{5} \mathbb{I}\!\big[s_{t,k} \neq s_{t-1,k} \land y_{t,k} = y_{t-1,k} \land \neg\,\mathcal{C}_{\text{conv}}(t,k)\big], \qquad
\mathrm{TEM} = \frac{1}{T}\sum_{t=1}^{T}\mathbb{I}[\mathbf{s}_t = \mathbf{y}_t],
\label{eq:sfr_tem}
\end{equation}
where $\mathcal{C}_{\text{conv}}(t,k)$ denotes legitimate convergence to $s_{t,k} = y_{t,k}$ within $5$ frames of a true ground-truth step $y_{s,k} \neq y_{s-1,k}$.

\subsection{ROI Retention Geometry and Stream-Calibrated Adaptive ROI Compensator}
\begin{figure}[t]
\centering
\includegraphics[width=0.98\textwidth]{figures/fig2_dataset_roi_visual.png}
\caption{Visual ROI retention audit across \texttt{mid}, \texttt{high}, and \texttt{top} camera elevations. The verified \texttt{full\_vehicle} ROI $(0.24, 0.08, 0.76, 0.92)$ (green) guarantees $100.0\%$ foreground retention ($0\%$ truncation across all $768$ renders, $2.29\times$ pixel density gain), whereas static tight crops (red) truncate $11.0\%$--$24.6\%$ of elevated vehicle pixels.}
\label{fig:p3_roi}
\end{figure}

Figure~\ref{fig:p3_roi} confirms that our verified \texttt{full\_vehicle} crop $(0.24, 0.08, 0.76, 0.92)$ retains $100.0\%$ foreground pixels on canonical frames ($1264\times 625$, center $\mathbf{c}_0 = (W/2, H/2)$). However, in live deployments, camera mounting vibration, viewport resize, or camera-to-vehicle distance shifts induce an unknown 2D similarity warp on the raw frame:
\begin{equation}
\mathbf{u}' = s\,(\mathbf{u} - \mathbf{c}_0) + \mathbf{c}_0 + \boldsymbol{\delta}, \qquad \boldsymbol{\delta} = (\Delta x, \Delta y)^\top,\;\; s > 0.
\label{eq:camera_drift}
\end{equation}
Because PA-SCAN v2 concatenates normalized 2D CoordConv channels $(X, Y)$ directly onto the cropped RGB tensor, shifting or scaling the vehicle inside a fixed crop shifts every door away from its learned coordinate prior.

A natural remedy is \emph{single-frame adaptive cropping}, centering each frame independently around its detected foreground bounding box $(x_{1,t}, y_{1,t}, x_{2,t}, y_{2,t})$. Crucially, our experiments reveal a geometric pitfall: as a vehicle rotates across $360^\circ$ azimuths and opens asymmetric doors, its instantaneous 2D silhouette centroid $(c_{x,t}, c_{y,t})$ oscillates by $\pm 15$--$35\text{ px}$ around the canonical turntable origin even when the camera has \emph{zero} physical drift. Re-centering every frame independently injects this silhouette oscillation directly into CoordConv, degrading Macro-F1 from $0.9732$ to $0.5232$!

To eliminate per-angle silhouette jitter while remaining $100\%$ label-free and pose-oracle-free, we introduce the \textbf{Stream-Calibrated Adaptive ROI Drift Compensator}. First, strictly from the unlabeled training split (\texttt{T0\_train}), we record the canonical median foreground centroid $(c_x^{\text{ref}}, c_y^{\text{ref}})$ and foreground bounding-box diagonal $d^{\text{ref}} = \mathrm{median}_i \sqrt{w_i^2 + h_i^2}$. Given an active stream of frames $\{I_t\}_{t=1}^{N_s}$ with detected morphological foreground boxes $\{(c_{x,t}, c_{y,t}, w_t, h_t)\}$, aggregating the running median cancels symmetric orbital variations across azimuths and directly recovers the camera similarity parameters $(\hat{s}, \widehat{\Delta x}, \widehat{\Delta y})$:
\begin{align}
\hat{s} &= \mathrm{Clip}_{[0.65,\,1.40]}\!\left(\frac{\mathrm{median}_t \sqrt{w_t^2 + h_t^2}}{d^{\text{ref}}}\right), \label{eq:est_scale}\\
\widehat{\Delta x} &= \mathrm{median}_t(c_{x,t}) - \big(\hat{s}\,(c_x^{\text{ref}} - \tfrac{W}{2}) + \tfrac{W}{2}\big), \qquad
\widehat{\Delta y} = \mathrm{median}_t(c_{y,t}) - \big(\hat{s}\,(c_y^{\text{ref}} - \tfrac{H}{2}) + \tfrac{H}{2}\big). \label{eq:est_shift}
\end{align}
Applying the exact inverse framing transform crops a box of width $W_{\text{roi}} = 0.52\,W\,\hat{s}$ and height $H_{\text{roi}} = 0.84\,H\,\hat{s}$ centered at $(W/2 + \widehat{\Delta x},\; H/2 + \widehat{\Delta y})$ (with border padding if needed), restoring the canonical CoordConv projection geometry with estimation errors of $\le 0.3\text{ px}$ horizontally and $\le 1.6\text{ px}$ vertically in our tests (Table~\ref{tab:p3_adaptive}) and zero label supervision.

\section{Experimental Validation and Hardware Benchmarks}
\label{sec:experiments}
All experiments execute directly on an NVIDIA GeForce RTX 3050 Laptop GPU ($4\text{ GB}$ VRAM) and host CPU using the trained Multi-Scale PA-SCAN v2 model ($7.64\text{M}$ parameters, $0.875\text{ GMACs}$), verified leak-free splits (\texttt{T0}), and canonical $1264\times 625$ vehicle renders.

\subsection{Multi-Client Concurrency Throughput and Session Isolation Audit}
We benchmark $1, 2, 4$, and $8$ concurrent client threads streaming live JPEG-encoded $1264\times 625$ frames (quality $85$) through full decoding, \texttt{full\_vehicle} ROI cropping, tensor normalization, FP16 AMP GPU inference, and thread-safe per-vehicle \texttt{SessionStateStore} hysteresis updates. To audit cross-session contamination rigorously, even-indexed vehicles continuously stream an \texttt{all-open} vehicle $(1,1,1,1,1)$ while odd-indexed vehicles concurrently stream an \texttt{all-closed} vehicle $(0,0,0,0,0)$ at identical viewpoint ($45^\circ$, \texttt{high}). After the $3$-frame warmup buffer, every frame is checked against its own vehicle's exact 5-component ground truth ($555$ total post-warmup frames across all concurrency levels; $37$ per client).

\begin{table}[t]
\centering
\caption{Verified End-to-End Hardware Throughput, Multi-Client Concurrency Scaling, Peak VRAM, and Session Isolation Audit of SyncTwin-Vision on NVIDIA RTX 3050 Laptop GPU ($4\text{ GB}$ VRAM) and Host CPU.}
\label{tab:p3_hw}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
\textbf{Execution Mode / Load} & \textbf{Precision} & \textbf{Median (ms)} & \textbf{p95 (ms)} & \textbf{Per-Client FPS} & \textbf{Aggregate FPS} & \textbf{Peak VRAM} & \textbf{Contam. Rate} \\
\midrule
PA-SCAN v2 Standalone (Host CPU) & FP32 & $21.21 \pm 0.63^\dagger$ & --- & 47.2 & 47.2 & 0.0\,MB & N/A \\
PA-SCAN v2 Standalone (RTX 3050) & FP32 & $6.01 \pm 1.39^\dagger$ & --- & 166.3 & 166.3 & 48.46\,MB & N/A \\
\midrule
SyncTwin E2E (1 Client Stream) & FP16 AMP & \textbf{12.76} & \textbf{18.48} & \textbf{71.4} & 71.4 & \textbf{64.34\,MB} & \textbf{0.00\%} (0/37) \\
SyncTwin E2E (2 Concurrent Streams) & FP16 AMP & 20.98 & 28.54 & 43.9 & 87.7 & 73.04\,MB & \textbf{0.00\%} (0/74) \\
SyncTwin E2E (4 Concurrent Streams) & FP16 AMP & 40.35 & 48.70 & 23.3 & \textbf{93.1} & 91.02\,MB & \textbf{0.00\%} (0/148) \\
SyncTwin E2E (8 Concurrent Streams) & FP16 AMP & 85.66 & 117.15 & 11.0 & 88.2 & 125.82\,MB & \textbf{0.00\%} (0/296) \\
\bottomrule
\multicolumn{8}{l}{\footnotesize $^\dagger$Mean $\pm$ std standalone forward latency (excluding JPEG decode and ROI crop); E2E rows include full JPEG decode, ROI crop, tensor transfer, GPU AMP, and session hysteresis.}
\end{tabular}%
}
\end{table}

\begin{figure}[t]
\centering
\includegraphics[width=0.98\textwidth]{figures/fig_p3_concurrency_scaling.png}
\caption{Verified multi-client scaling of SyncTwin-Vision on an NVIDIA RTX 3050 Laptop GPU: (a) per-frame median/p95 E2E latency and aggregate throughput peaking at $93.1\text{ FPS}$ across 4 concurrent streams ($71.4\text{ FPS}$ single stream, median latency within the $16.7\text{ ms}$ 60\,FPS budget); (b) linear VRAM growth remaining $\le 125.8\text{ MB}$ ($3.1\%$ of 4\,GB VRAM) with $0/555$ cross-vehicle state contaminations.}
\label{fig:p3_concurrency}
\end{figure}

As shown in Table~\ref{tab:p3_hw} and Fig.~\ref{fig:p3_concurrency}, a single SyncTwin-Vision stream executes in \textbf{12.76 ms} median E2E latency ($13.96\text{ ms}$ mean, \textbf{71.4 FPS} measured throughput) within $64.34\text{ MB}$ VRAM; the median and mean clear the $16.67\text{ ms}$ 60\,FPS budget, whereas the $18.48\text{ ms}$ p95 does not. Each client streams $40$ frames, so these latency statistics are short-run estimates. Scaling to $4$ concurrent streams increases aggregate GPU throughput to \textbf{93.1 FPS} ($23.3\text{ FPS}$ per vehicle) by overlapping CPU JPEG decoding across threads with serialized GPU execution, while $8$ concurrent streams consume just \textbf{125.82 MB} VRAM ($3.1\%$ of $4\text{ GB}$). Across all $555$ post-warmup interleaved frames, \texttt{SessionStateStore} records \textbf{zero cross-vehicle contaminations} ($0.00\%$; one-sided 95\% upper bound $3/555 = 0.54\%$). We note that FP16 AMP brought no speed benefit for this compact model: standalone AMP inference was slower than FP32 ($10.26$ vs.\ $6.01\text{ ms}$) with slightly higher peak VRAM ($55.65$ vs.\ $48.46\text{ MB}$), so the E2E figures reported here are conservative and an FP32 path is the better default on this GPU.

\subsection{Continuous $360^\circ$ Orbital Stream Temporal Stability}
We construct four deterministic $30\text{ FPS}$ continuous orbital inspection episodes ($576$ total frames spanning \texttt{mid}, \texttt{high}, and \texttt{top} elevations, full $0^\circ \to 315^\circ$ cyclic camera sweeps, and $20$ real multi-door physical open/close transitions) directly from our real canonical renders. Each of the $192$ distinct renders is held for three consecutive frames, and the episodes draw on canonical renders from all splits (including training renders), so the F1 and TEM values below characterize relative filter behavior on identical per-frame probabilities rather than held-out accuracy. We evaluate five temporal filtering strategies on identical per-frame PA-SCAN v2 probabilities and visibility predictions under both a clean orbital stream and a noisy stream ($\sigma_{\text{img}}=0.10$ raw pixel Gaussian noise plus $\sigma_p=0.04$ probability jitter).

\begin{table}[t]
\centering
\caption{Empirical Temporal Stability Benchmark on Continuous $360^\circ$ Orbital Streams ($576$ frames @ $30\text{ FPS}$, real PA-SCAN v2 predictions and physical state transitions). Lower SFR and Lag, higher TEM and Macro-F1 are better.}
\label{tab:p3_temporal}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccccc}
\toprule
 & \multicolumn{4}{c}{\textbf{Clean $360^\circ$ Orbital Stream}} & \multicolumn{4}{c}{\textbf{Noisy Stream ($\sigma_{\text{img}}=0.10, \sigma_p=0.04$)}} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
\textbf{Temporal Filtering Strategy} & \textbf{SFR (/min) $\downarrow$} & \textbf{Lag (ms) $\downarrow$} & \textbf{TEM (\%) $\uparrow$} & \textbf{F1 $\uparrow$} & \textbf{SFR (/min) $\downarrow$} & \textbf{Lag (ms) $\downarrow$} & \textbf{TEM (\%) $\uparrow$} & \textbf{F1 $\uparrow$} \\
\midrule
Raw Per-Frame ($\tau^*$, $\Delta=0.00$) & 78.12 & \textbf{2.9} & 92.71 & \textbf{0.9767} & 240.62 & \textbf{2.0} & 90.28 & 0.9659 \\
3-Frame Rolling Buffer ($\Delta=0.00$) & 78.12 & 34.3 & 91.67 & 0.9676 & 118.75 & 35.3 & 90.62 & 0.9597 \\
EMA Smoothing ($\alpha=0.35$) & 31.25 & 36.3 & \textbf{93.06} & 0.9726 & 65.62 & 38.2 & \textbf{92.53} & \textbf{0.9664} \\
Dual-Threshold Hysteresis ($\Delta=0.16$) & 34.38 & 38.2 & 92.71 & 0.9702 & 62.50 & 39.2 & 92.36 & 0.9639 \\
Visibility-Aware Hyst.\ + Hold ($v_{\min}=0.15$) & \textbf{28.12} & 53.9 & 91.15 & 0.9637 & \textbf{56.25} & 54.9 & 90.80 & 0.9569 \\
\bottomrule
\end{tabular}%
}
\end{table}

\begin{figure}[t]
\centering
\includegraphics[width=0.98\textwidth]{figures/fig_p3_hysteresis_tradeoff.png}
\caption{Empirical temporal filtering analysis across continuous $360^\circ$ orbital streams: (a) Spurious State-Flip Rate (SFR/min) drops $3.85\times$ under Dual-Threshold Hysteresis and $4.28\times$ under Visibility-Aware Hysteresis on noisy streams; (b) Stability--Lag Pareto frontier highlighting Dual-Threshold Hysteresis ($62.5\text{ flips/min}$, $39.2\text{ ms}$ lag, $92.36\%$ TEM) at the operational knee.}
\label{fig:p3_hysteresis}
\end{figure}

Table~\ref{tab:p3_temporal} and Fig.~\ref{fig:p3_hysteresis} expose three concrete engineering findings:
\begin{enumerate}
    \item \textbf{Averaging Without Deadband Is Insufficient:} On the clean orbital stream, a plain 3-frame rolling mean ($\Delta=0.00$) leaves SFR completely unchanged at $78.12\text{ flips/min}$ while degrading TEM from $92.71\%$ to $91.67\%$.
    \item \textbf{Dual-Threshold Hysteresis Matches a Tuned EMA With an Explicit Deadband:} Adding our $\Delta=0.16$ hysteresis deadband cuts clean SFR by $2.27\times$ ($78.12 \to 34.38\text{ flips/min}$) with \emph{zero} loss in TEM ($92.71\%$), and cuts noisy SFR by \textbf{3.85$\times$} ($240.62 \to 62.50\text{ flips/min}$) while \emph{improving} TEM by $+2.08\%$ ($90.28\% \to 92.36\%$) at a sub-40\,ms ($1.18$-frame) transition lag. A tuned EMA ($\alpha=0.35$) performs equivalently ($65.62$ vs.\ $62.50\text{ flips/min}$, i.e.\ $21$ vs.\ $20$ flips in $576$ frames, with marginally higher TEM and F1), so we do not claim superiority over EMA; the practical advantage of hysteresis is its explicit, interpretable deadband and bounded lag (Eqs.~\ref{eq:flip_bound}--\ref{eq:lag_bound}). All temporal filters trade a small amount of per-frame Macro-F1 for stability on the clean stream ($0.9767 \to 0.9637$--$0.9726$).
    \item \textbf{Visibility-Aware Hold Minimizes Maximum Flicker at a Modest Lag Trade-Off:} Gating ambiguous transitions during severe occlusion ($\hat{v}_{t,k} < 0.15$) drives SFR to the absolute minimum across both regimes ($28.12\text{ flips/min}$ clean, $56.25\text{ flips/min}$ noisy — a \textbf{4.28$\times$} reduction) at the cost of $+15.7\text{ ms}$ additional transition lag ($54.9\text{ ms}$ total) when a door physically opens while facing away from the camera, and with the lowest TEM among the filtered variants ($90.80\%$ noisy). Its margin over Dual-Threshold Hysteresis is $2$ flips ($18$ vs.\ $20$) and is not statistically meaningful.
\end{enumerate}

\subsection{Stream-Calibrated Adaptive ROI Recovery Under Camera Drift and Scale Shifts}
Finally, we stress-test PA-SCAN v2 on the independent \texttt{T0} test split ($N=96$) under six geometric framing perturbations simulating camera mounting drift and zoom variations (Eq.~\ref{eq:camera_drift}), comparing Static \texttt{full\_vehicle} ROI, naive Single-Frame Adaptive ROI, and our unsupervised Stream-Calibrated Adaptive ROI (Eqs.~\ref{eq:est_scale}--\ref{eq:est_shift}, calibrated strictly from \texttt{T0\_train} with zero label access).

\begin{table}[t]
\centering
\caption{Framing Shift Stress Test on Independent Test Split (\textbf{T0}, $N=96$): Static \texttt{full\_vehicle} ROI vs.\ Naive Single-Frame Adaptive ROI vs.\ Unsupervised Stream-Calibrated Adaptive ROI (Ours).}
\label{tab:p3_adaptive}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
 & \multicolumn{2}{c}{\textbf{Static ROI}} & \multicolumn{2}{c}{\textbf{Single-Frame Adapt.}} & \multicolumn{2}{c}{\textbf{Stream-Calibrated ROI (Ours)}} & \textbf{Estimated Drift} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}
\textbf{Geometric Framing Condition} & \textbf{Macro F1} & \textbf{Exact (\%)} & \textbf{Macro F1} & \textbf{Exact (\%)} & \textbf{Macro F1 ($\Delta$)} & \textbf{Exact (\%)} & $(\widehat{\Delta x}, \widehat{\Delta y}, \hat{s})$ \\
\midrule
Canonical ($0\text{ px}, 1.00\times$) & \textbf{0.9732} & \textbf{88.54} & 0.5232 & 5.21 & \textbf{0.9732} ($+0.0000$) & \textbf{88.54} & $(+0.2,\, 0.0,\, 1.000)$ \\
Translation ($+24\text{ px}, +16\text{ px}$) & 0.3537 & 3.12 & 0.5232 & 5.21 & \textbf{0.9732} (\textbf{+0.6195}) & \textbf{88.54} & $(+24.2, +16.0, 1.000)$ \\
Translation ($+48\text{ px}, +32\text{ px}$) & 0.2681 & 1.04 & 0.5232 & 5.21 & \textbf{0.9732} (\textbf{+0.7051}) & \textbf{88.54} & $(+48.2, +32.0, 1.000)$ \\
Zoom Out ($0.85\times$ scale) & 0.4230 & 5.21 & 0.3759 & 5.21 & \textbf{0.9732} (\textbf{+0.5502}) & \textbf{88.54} & $(+0.3, +0.1,\, 0.852)$ \\
Zoom In ($1.15\times$ scale) & 0.5495 & 10.42 & 0.5066 & 4.17 & \textbf{0.9672} (\textbf{+0.4177}) & \textbf{87.50} & $(+0.1, -1.6,\, 1.159)$ \\
Combined ($+36\text{ px}, -24\text{ px}, 0.90\times$) & 0.3549 & 4.17 & 0.4756 & 4.17 & \textbf{0.9585} (\textbf{+0.6036}) & \textbf{83.33} & $(+36.2, -25.4, 0.901)$ \\
\bottomrule
\end{tabular}%
}
\end{table}

\begin{figure}[t]
\centering
\includegraphics[width=0.98\textwidth]{figures/fig_p3_adaptive_roi_recovery.png}
\caption{Empirical recovery under camera mounting drift and zoom variations (\texttt{T0} Independent Test, $N=96$): static crops collapse to $0.268$--$0.550$ F1 ($1.0\%$--$10.4\%$ exact match), naive single-frame adaptive cropping suffers from per-angle CoordConv jitter ($0.376$--$0.523$ F1), whereas our unsupervised Stream-Calibrated Adaptive ROI restores $0.959$--$0.973$ Macro-F1 ($83.3\%$--$88.5\%$ exact match) across all perturbations.}
\label{fig:p3_adaptive}
\end{figure}

Table~\ref{tab:p3_adaptive} and Fig.~\ref{fig:p3_adaptive} reveal a decisive systems insight:
\begin{itemize}
    \item \textbf{Catastrophic Static-Crop Fragility:} Even a $+24\text{ px}$ raw translation ($+8\text{ px}$ in $224\times 224$ ROI space) collapses static-crop Macro-F1 by $-0.6195$ ($0.9732 \to 0.3537$, exact match $88.54\% \to 3.12\%$), and $+48\text{ px}$ drops it to $0.2681$ ($1.04\%$ exact match).
    \item \textbf{Why Naive Single-Frame Adaptive Cropping Fails:} Although single-frame re-centering is translation-invariant ($0.5232$ F1 across $0\text{ px}$, $+24\text{ px}$, $+48\text{ px}$), it destroys canonical CoordConv alignment on unshifted frames ($0.9732 \to 0.5232$) because rotating asymmetric vehicle silhouettes shift the instantaneous centroid relative to the turntable axis.
    \item \textbf{Near-Exact Recovery via Stream-Calibrated Adaptive ROI:} By aggregating running foreground medians across the stream, our drift compensator estimates $(\widehat{\Delta x}, \widehat{\Delta y}, \hat{s})$ within $1.6\text{ px}$ and $0.009$ scale error, restoring \textbf{0.9732 Macro-F1} ($88.54\%$ exact match) on $+24\text{ px}$, $+48\text{ px}$, and $0.85\times$ zoom-out, \textbf{0.9672 F1} ($87.50\%$ exact match) on $1.15\times$ zoom-in, and \textbf{0.9585 F1} ($83.33\%$ exact match) on combined translation + zoom---\textbf{$+0.4177$ to $+0.7051$ Macro-F1 gains} with zero accuracy penalty on canonical streams. All perturbations are constant over the stream (static mounting drift); time-varying drift within a stream is not evaluated.
\end{itemize}

\section{Discussion, Limitations, and Deployment Guidance}
\label{sec:discussion}
SyncTwin-Vision demonstrates that bridging static computer vision models to real-time 3D Digital Twins demands co-designing neural inference with streaming systems primitives:
\begin{itemize}
    \item \textbf{Practical Deployment Recipe:} On single-GPU edge nodes, pair PA-SCAN v2 ($12.76\text{ ms}$ median E2E with FP16 AMP, $64.3\text{ MB}$ VRAM; FP32 is at least as fast for this compact model) with per-\texttt{vehicle\_id} \texttt{SessionStateStore}, Dual-Threshold Hysteresis ($\Delta=0.16, W=3$) or an equivalently tuned EMA for responsive low-jitter synchronization ($3.85\times$ flip reduction, $39.2\text{ ms}$ lag), and Stream-Calibrated Adaptive ROI to neutralize camera mounting drift.
    \item \textbf{Limitations and Honest Scope:} First, our morphological foreground extractor assumes a studio or background-subtracted inspection bay; in cluttered outdoor real-world environments (\textbf{Protocol T3}), the morphological box extractor should be replaced by a lightweight vehicle bounding-box detector while retaining the identical running-median drift equations (Eqs.~\ref{eq:est_scale}--\ref{eq:est_shift}). Second, all neural weights in this study were trained on a single canonical 3D SUV mesh; extending SyncTwin-Vision to unseen vehicle body styles (sedans, hatchbacks, MPVs) and real-world outdoor video requires multi-mesh domain randomization \cite{tobin2017domain} and real-world paired ground-truth telemetry, which we explicitly scope as future work.
    \item \textbf{Code Availability and Ethics:} Source code, backend services, browser capture client, automated verification tests, and benchmark artifacts are available from the corresponding author upon reasonable request via email (\texttt{afidz.ulinnuha@omniateknologi.com}). No personal data or human subjects are captured in the synthetic dataset.
\end{itemize}

\section{Conclusion}
\label{sec:conclusion}
We presented \textbf{SyncTwin-Vision}, a hardened end-to-end visual-to-Digital-Twin synchronization pipeline verified across multi-client streaming load, noisy continuous $360^\circ$ orbital video trajectories, and severe geometric camera framing shifts. On a consumer laptop GPU (NVIDIA RTX 3050), SyncTwin-Vision sustains $71.4\text{ FPS}$ single-stream ($12.76\text{ ms}$ median E2E) and $93.1\text{ FPS}$ aggregate across $4$ concurrent streams with zero observed cross-session contaminations ($0/555$ frames), suppresses spurious orbital state flips by $3.85\times$--$4.28\times$ via Dual-Threshold and Visibility-Aware Temporal Hysteresis, and recovers $+0.4177$ to $+0.7051$ Macro-F1 under uncompensated translation and zoom drift via unsupervised Stream-Calibrated Adaptive ROI compensation.

\bibliographystyle{plainnat}
\bibliography{references}

\end{document}
"""


def run_step(cmd: list[str], cwd: Path, label: str, allow_fail: bool = False):
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=240)
    if res.returncode != 0 and not allow_fail:
        tail = "\n".join((res.stdout + "\n" + res.stderr).splitlines()[-40:])
        print(f"[ERROR] {label} failed (code {res.returncode}):\n{tail}", flush=True)
        raise RuntimeError(f"{label} failed")
    return res


def main():
    ARXIV_DIR.mkdir(parents=True, exist_ok=True)
    dst_figs = ARXIV_DIR / "figures"
    dst_figs.mkdir(parents=True, exist_ok=True)

    for fname in PAPER3_FIGURES:
        src = FIG_DIR / fname
        if not src.exists():
            raise FileNotFoundError(f"Missing required figure: {src}")
        shutil.copy2(src, dst_figs / fname)

    (ARXIV_DIR / "references.bib").write_text(VERIFIED_BIB_P3.strip() + "\n", encoding="utf-8")
    (ARXIV_DIR / "main.tex").write_text(MAIN_TEX_P3.replace("@@TIKZ_P3_SYSTEM@@", TIKZ_P3_SYSTEM.strip()).strip() + "\n", encoding="utf-8")

    # Compile via MiKTeX pdflatex + bibtex
    pdflatex = ["pdflatex", "--enable-installer", "-interaction=nonstopmode", "main.tex"]
    run_step(pdflatex, ARXIV_DIR, "pdflatex pass 1", allow_fail=True)
    run_step(["bibtex", "main"], ARXIV_DIR, "bibtex", allow_fail=True)
    run_step(pdflatex, ARXIV_DIR, "pdflatex pass 2", allow_fail=True)
    res = run_step(pdflatex, ARXIV_DIR, "pdflatex pass 3", allow_fail=True)

    pdf_path = ARXIV_DIR / "main.pdf"
    if not pdf_path.exists() or pdf_path.stat().st_size < 10_000:
        tail = "\n".join((res.stdout + "\n" + res.stderr).splitlines()[-50:])
        print(tail)
        raise RuntimeError(f"PDF not produced: {pdf_path}")

    log_txt = (ARXIV_DIR / "main.log").read_text(encoding="utf-8", errors="ignore")
    undef = [ln for ln in log_txt.splitlines() if "Warning: Reference" in ln or "Warning: Citation" in ln]
    print(f"SUCCESS: {pdf_path} ({pdf_path.stat().st_size:,} bytes) | LaTeX exit={res.returncode} | undef_warnings={len(undef)}")
    for w in undef[:10]:
        print("  WARN:", w)

    # Clean auxiliary build artifacts (keep main.tex, main.bbl, references.bib, main.pdf, figures/)
    for ext in (".aux", ".blg", ".log", ".out"):
        p = ARXIV_DIR / f"main{ext}"
        if p.exists():
            p.unlink()

    # Build clean arXiv upload tarball (NO PDF, NO aux/log)
    with tarfile.open(TARBALL_PATH, "w:gz") as tf:
        for rel in ("main.tex", "main.bbl", "references.bib"):
            tf.add(ARXIV_DIR / rel, arcname=rel)
        for fname in PAPER3_FIGURES:
            tf.add(dst_figs / fname, arcname=f"figures/{fname}")

    print(f"TARBALL: {TARBALL_PATH} ({TARBALL_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
