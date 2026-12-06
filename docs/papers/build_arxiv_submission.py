"""
Builds the verified, archival-grade arXiv (cs.CV) source package for Paper 1:
  "PA-SCAN: Visibility-Aware and Component-Specific Pose-Conditioned Learning
   for Robust Vehicle State Recognition"

Author Metadata (matched to verified arXiv.org account `afidzulinn`):
  Name:        Afidz Ulinnuha
  Email:       afidz.ulinnuha@omniateknologi.com

Audit Guarantees:
  1. 18 100% web-verified real bibliographic references (zero fabricated citations).
  2. 100% raw-JSON-audited metrics (exact macro_ece & macro_brier, real measured
     PA-SCAN v2 GPU/CPU latency & 0.875 GMACs, exact T0 Independent Test N=96
     per-azimuth breakdown, honest Protocol T6 photometric + 6-px shift reporting).
  3. Produces BOTH:
     - docs/papers/submissions/paper1_arxiv_cscv/main.pdf  (for visual review)
     - docs/papers/submissions/paper1_arxiv_cscv_upload.tar.gz  (clean TeX+bbl+figures
       archive with NO PDF/aux/log — directly uploadable to arxiv.org/submit).
"""

from __future__ import annotations

import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
PAPERS_DIR = ROOT_DIR / "docs" / "papers"
FIG_DIR = ROOT_DIR / "docs" / "figures" / "paper"
ARXIV_DIR = PAPERS_DIR / "submissions" / "paper1_arxiv_cscv"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

AUTHOR_NAME = "Afidz Ulinnuha"
AUTHOR_EMAIL = "afidz.ulinnuha@omniateknologi.com"

# 18 100% web-verified real references (every single author/venue/year checked)
VERIFIED_BIB = r"""@article{wang2022mobility,
  author  = {Wang, Ziran and Gupta, Rohit and Han, Kyungtae and Wang, Haoxin and Ganlath, Akila and Ammar, Nejib and Tiwari, Prashant},
  title   = {Mobility Digital Twin: Concept, Architecture, Case Study, and Future Challenges},
  journal = {IEEE Internet of Things Journal},
  volume  = {9},
  number  = {18},
  pages   = {17452--17467},
  year    = {2022},
  doi     = {10.1109/JIOT.2022.3156028}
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

@inproceedings{he2016resnet,
  author    = {He, Kaiming and Zhang, Xiangyu and Ren, Shaoqing and Sun, Jian},
  title     = {Deep Residual Learning for Image Recognition},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {770--778},
  year      = {2016}
}

@inproceedings{howard2019mobilenetv3,
  author    = {Howard, Andrew and Sandler, Mark and Chu, Grace and Chen, Liang-Chieh and Chen, Bo and Tan, Mingxing and Wang, Weijun and Zhu, Yukun and Pang, Ruoming and Vasudevan, Vijay and Le, Quoc V. and Adam, Hartwig},
  title     = {Searching for {MobileNetV3}},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages     = {1314--1324},
  year      = {2019}
}

@inproceedings{liu2018coordconv,
  author    = {Liu, Rosanne and Lehman, Joel and Molino, Piero and Petroski Such, Felipe and Frank, Eric and Sergeev, Alex and Yosinski, Jason},
  title     = {An Intriguing Failing of Convolutional Neural Networks and the {CoordConv} Solution},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {31},
  pages     = {9605--9616},
  year      = {2018}
}

@inproceedings{hu2018se,
  author    = {Hu, Jie and Shen, Li and Sun, Gang},
  title     = {Squeeze-and-Excitation Networks},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {7132--7141},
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

@inproceedings{muller2019labelsmoothing,
  author    = {M{\"u}ller, Rafael and Kornblith, Simon and Hinton, Geoffrey E.},
  title     = {When Does Label Smoothing Help?},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {32},
  pages     = {4694--4703},
  year      = {2019}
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

@inproceedings{selvaraju2017gradcam,
  author    = {Selvaraju, Ramprasaath R. and Cogswell, Michael and Das, Abhishek and Vedantam, Ramakrishna and Parikh, Devi and Batra, Dhruv},
  title     = {{Grad-CAM}: Visual Explanations from Deep Networks via Gradient-Based Localization},
  booktitle = {Proceedings of the IEEE International Conference on Computer Vision (ICCV)},
  pages     = {618--626},
  year      = {2017}
}

@inproceedings{adebayo2018sanity,
  author    = {Adebayo, Julius and Gilmer, Justin and Muelly, Michael and Goodfellow, Ian and Hardt, Moritz and Kim, Been},
  title     = {Sanity Checks for Saliency Maps},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {31},
  year      = {2018}
}
"""


TIKZ_P1_ARCH = r"""
\resizebox{\textwidth}{!}{%
\begin{tikzpicture}[
  font=\footnotesize,
  >=Latex,
  line cap=round,
  line join=round,
  arrow/.style={->, draw=ink, line width=0.8pt},
  darrow/.style={->, draw=crim, line width=0.8pt, densely dashed},
  mod/.style={draw=ink, line width=0.75pt, fill=slatebg, align=center, inner sep=5pt, execute at begin node={\hyphenpenalty=10000\exhyphenpenalty=10000}},
  bmod/.style={draw=navy, line width=0.75pt, fill=navybg, align=center, inner sep=5pt, execute at begin node={\hyphenpenalty=10000\exhyphenpenalty=10000}},
  tmod/.style={draw=crim, line width=0.75pt, densely dashed, fill=crimbg, align=center, inner sep=5pt, execute at begin node={\hyphenpenalty=10000\exhyphenpenalty=10000}},
  op/.style={circle, draw=ink, line width=0.75pt, fill=white, inner sep=1pt, minimum size=0.58cm, font=\scriptsize},
  lbl/.style={font=\scriptsize, text=ink!85, align=center}
]
% --- Subtle Stage Header Labels (pure typographic hierarchy, zero pastel containers) ---
\node[font=\footnotesize\bfseries, text=ink!75] at (0.75, 4.30) {(a) ROI + CoordConv};
\node[font=\footnotesize\bfseries, text=ink!75] at (6.80, 4.30) {(b) Strided Backbone \& Fusion};
\node[font=\footnotesize\bfseries, text=navy]   at (15.30, 4.30) {(c) Pose FiLM, Part Attention \& Visibility};
\node[font=\footnotesize\bfseries, text=ink!75] at (20.65, 4.30) {(d) Heads \& Loss};

\draw[draw=ink!20, line width=0.5pt] (2.15, -3.00) -- (2.15, 4.02);
\draw[draw=ink!20, line width=0.5pt] (12.35, -3.00) -- (12.35, 4.02);
\draw[draw=ink!20, line width=0.5pt] (18.25, -3.00) -- (18.25, 4.02);

% --- 1. Real Cropped Vehicle Input + CoordConv Planes ---
\draw[draw=ink!60, fill=slatebg, line width=0.55pt] (-0.28, 0.38) rectangle (1.18, 1.84);
\draw[draw=navy!70, fill=navybg, line width=0.55pt] (-0.14, 0.24) rectangle (1.32, 1.70);
\node[inner sep=0pt, draw=ink, line width=0.85pt] (img) at (0.75, 0.80)
  {\includegraphics[width=1.48cm,height=1.48cm]{figures/thumb_input_crop.png}};
\node[font=\tiny, text=ink!75] at (-0.13, 1.72) {$Y$};
\node[font=\tiny, text=navy]   at (0.01, 1.58) {$X$};
\node[lbl, anchor=north] at (0.75, -0.06) {\texttt{full\_vehicle} ROI\\$+ (X,Y) \in \mathbb{R}^{5\times 224\times 224}$};

% --- 2. Strided Residual Backbone & Multi-Scale Fusion ---
\node[mod, text width=2.40cm, minimum height=1.32cm] (s14) at (3.80, 0.80)
  {\textbf{Stages 1--4}\\Strided ResBlocks\\{\scriptsize $32{\to}64{\to}128{\to}256$}};
\node[lbl, anchor=north] at (3.80, -0.02) {$\mathbf{F}_4 \in \mathbb{R}^{256\times 14\times 14}$};

\node[mod, text width=2.30cm, minimum height=1.22cm] (s5) at (6.95, 0.80)
  {\textbf{Stage 5 + CBAM}\\Unit-Centered\\{\scriptsize $0.5{+}\sigma(\mathrm{SE})\otimes\mathrm{SA}$}};
\node[lbl, anchor=north west] at (7.06, 0.04) {$\tilde{\mathbf{F}}_5 \in \mathbb{R}^{512\times 7\times 7}$};

\node[op] (up)  at (8.85, 0.80) {$\uparrow\!2\times$};
\node[op] (cat) at (9.85, 0.80) {$[\cdot;\cdot]$};
\node[mod, text width=1.65cm, minimum height=1.05cm] (proj) at (11.15, 0.80)
  {\textbf{$1{\times}1$ Conv}\\{\scriptsize $\mathbf{F}_{\mathrm{ms}}$}\\{\scriptsize $64{\times}14{\times}14$}};

% --- 3. Pose-Conditioned FiLM, Component Spatial Attention, Visibility ---
\node[bmod, text width=2.65cm, minimum height=1.12cm] (pose) at (9.85, 3.15)
  {\textbf{Aux Pose Heads}\\$\hat{\mathbf{p}}_{\theta}\,(8),\; \hat{\mathbf{p}}_{\phi}\,(3)$\\{\scriptsize $\mathrm{sg}(\mathbf{p}_{\mathrm{pose}})\in\mathbb{R}^{11}$}};

\node[bmod, text width=4.45cm, minimum height=1.15cm] (film) at (15.40, 3.15)
  {\textbf{Zero-Init FiLM Gate}\\$(1{+}\tanh\boldsymbol{\gamma})\odot\mathbf{s}+\boldsymbol{\beta}$\\{\scriptsize $6{\times}6$ Hybrid Grid ($\mathbf{s}\in\mathbb{R}^{2304}$)}};

\node[bmod, text width=4.45cm, minimum height=1.25cm] (partattn) at (15.40, 0.80)
  {\textbf{Component Spatial Attention}\\$A_1,\dots,A_5 \in [0,1]^{14\times 14}$\\{\scriptsize $\mathbf{f}_k = \sum_{h,w} A_k \odot \mathbf{F}_{\mathrm{ms}} \in \mathbb{R}^{64}$}};

\node[bmod, text width=4.45cm, minimum height=1.08cm] (vis) at (15.40, -2.15)
  {\textbf{Visibility Prediction Head}\\$\hat{\mathbf{v}} = \sigma(\mathrm{MLP}([\mathbf{g};\,\mathbf{p}_{\mathrm{pose}}]))$\\{\scriptsize $\hat{\mathbf{v}} \in [0,1]^5$}};

% --- 4. Disentangled Heads & Loss ---
\node[op] (hcat) at (19.05, 1.98) {$[\cdot;\cdot]$};
\node[mod, text width=2.65cm, minimum height=2.25cm, draw=ink, line width=0.85pt] (heads) at (21.30, 1.98)
  {\textbf{5 Disentangled}\\\textbf{MLP Heads}\\[4pt]
   {\scriptsize $\hat{y}_{\mathrm{FL}},\;\hat{y}_{\mathrm{FR}}$}\\
   {\scriptsize $\hat{y}_{\mathrm{RL}},\;\hat{y}_{\mathrm{RR}},\;\hat{y}_{\mathrm{hood}}$}\\[4pt]
   {\scriptsize $[\tilde{\mathbf{s}};\,\mathbf{f}_k]\in\mathbb{R}^{2368}$}};

\node[tmod, text width=3.55cm, minimum height=1.08cm] (loss) at (20.75, -2.15)
  {\textbf{Multi-Task Objective}\\[2pt]
   {\scriptsize $\mathcal{L}_{\mathrm{cls}} + 0.35\mathcal{L}_{\mathrm{pose}}$}\\
   {\scriptsize $+ 0.20\mathcal{L}_{\mathrm{vis}} + 0.25\mathcal{L}_{\mathrm{mask}}$}};

% --- 5. Training-Only Counterfactual Supervision (cleanly separated at bottom-left) ---
\node[tmod, text width=6.90cm, minimum height=1.08cm] (oracle) at (6.80, -2.15)
  {\textbf{Training-Only Counterfactual Supervision} {\scriptsize (Zero Inference Cost)}\\[2pt]
   {\scriptsize Pixel-Diff Masks $\mathbf{M}_k \in [0,1]^{14\times 14}$ \& Physical Visibility $v_k \in [0,1]$ ($2^5{=}32$ States)}};

% --- Clean Orthogonal Signal Routing (ZERO box or label crossings!) ---
\draw[arrow] (img.east) -- (s14.west);
\draw[arrow] (s14.east) -- (s5.west);
\draw[arrow] (s5.east) -- (up.west);
\draw[arrow] (up.east) -- (cat.west);
\draw[arrow] (cat.east) -- (proj.west);

% Skip F4 -> concat
\draw[arrow] (s14.north) -- ++(0, 0.48) -| (cat.north);

% GAP(F5) = g -> Pose (top)
\draw[arrow] (s5.north) |- (pose.west) node[pos=0.58, above, font=\scriptsize] {$\mathbf{g}=\mathrm{GAP}(\tilde{\mathbf{F}}_5)$};
\draw[arrow] (pose.east) -- (film.west) node[pos=0.45, above, font=\scriptsize] {$\mathbf{p}_{\mathrm{pose}}$};

% Dedicated clean vertical bus at x=12.60 for p_pose -> PartAttn & Visibility
\draw[arrow] (12.60, 3.15) -- (12.60, 1.00) -- ([yshift=0.20cm]partattn.west);
\draw[arrow] (12.60, 1.00) -- (12.60, -1.92) -- ([yshift=0.23cm]vis.west);

% F_ms -> FiLM via open channel y=1.98 (never touches film text!) & F_ms -> PartAttn
\draw[arrow] (proj.north) -- (11.15, 1.98) -| ([xshift=-0.85cm]film.south);
\draw[arrow] (proj.east) -- (partattn.west);

% Global g -> Visibility (routed cleanly through open gap at y=-0.62, never grazes oracle!)
\draw[arrow] (s5.south) -- (6.95, -0.62) -| (12.82, -2.38) -- ([yshift=-0.23cm]vis.west);

% FiLM & PartAttn -> Concat -> 5 Heads
\draw[arrow] (film.east) -| (hcat.north) node[pos=0.30, above, font=\scriptsize] {$\tilde{\mathbf{s}}$};
\draw[arrow] (partattn.east) -| (hcat.south) node[pos=0.30, below, font=\scriptsize] {$\mathbf{f}_1\dots\mathbf{f}_5$};
\draw[arrow] (hcat.east) -- (heads.west);

% Training-Only Dashed Supervision Arrows (clean open channels, zero border touches)
\draw[darrow] (oracle.east) -- (vis.west) node[pos=0.46, below, font=\scriptsize, text=crim] {$\mathcal{L}_{\mathrm{vis}}$};
\draw[darrow] ([xshift=2.55cm]oracle.north) -- (9.35, -1.12) -| ([xshift=-0.35cm]partattn.south)
  node[pos=0.80, right, font=\scriptsize, text=crim] {$\mathcal{L}_{\mathrm{mask}}$};
\draw[darrow] (vis.east) -- (loss.west);
\draw[darrow] (heads.south) -- (loss.north);
\end{tikzpicture}%
}
"""


def build_arxiv_tex() -> str:
    return rf"""\documentclass[11pt,a4paper]{{article}}

\usepackage[margin=0.92in]{{geometry}}
\usepackage{{amsmath,amssymb,amsfonts}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{multirow}}
\usepackage{{xcolor}}
\usepackage{{tikz}}
\usetikzlibrary{{arrows.meta,positioning,calc,fit,backgrounds,shapes.geometric}}
\definecolor{{ink}}{{HTML}}{{1E242B}}
\definecolor{{slatebg}}{{HTML}}{{F5F6F8}}
\definecolor{{navy}}{{HTML}}{{1F4E79}}
\definecolor{{navybg}}{{HTML}}{{EEF3F8}}
\definecolor{{crim}}{{HTML}}{{8E2A2A}}
\definecolor{{crimbg}}{{HTML}}{{FCF2F2}}
\usepackage[numbers,sort&compress]{{natbib}}
\usepackage[colorlinks=true,linkcolor=blue!60!black,citecolor=blue!60!black,urlcolor=blue!60!black]{{hyperref}}

\title{{\textbf{{PA-SCAN: Visibility-Aware and Component-Specific Pose-Conditioned Learning for Robust Vehicle State Recognition}}}}

\author{{%
  \textbf{{{AUTHOR_NAME}}}\\
  \texttt{{{AUTHOR_EMAIL}}}
}}

\date{{}}

\begin{{document}}

\maketitle

\begin{{abstract}}
Real-time synchronization between physical vehicles and interactive 3D Digital Twins requires accurate, low-latency recognition of articulated exterior components---the four passenger doors (\texttt{{front\_left\_door}}, \texttt{{front\_right\_door}}, \texttt{{rear\_left\_door}}, \texttt{{rear\_right\_door}}) and the engine \texttt{{hood}}---across $360^\circ$ orbital camera azimuths and multiple elevations (\texttt{{mid}}, \texttt{{high}}, \texttt{{top}}). Standard Convolutional Neural Networks (CNNs) struggle on this task due to spatial collapse under Global Average Pooling (GAP), bilateral left-right symmetry ambiguity under $SO(2)$ rotation, and micro-scale self-occlusion where far-side doors alter only $0.91\%$--$1.15\%$ of cropped pixels on average. We propose \textbf{{Multi-Scale PA-SCAN v2}}, a lightweight custom CNN trained entirely from scratch ($7.57\text{{M}}$--$7.64\text{{M}}$ parameters, $0.875\text{{ GMACs}}$) integrating four synergistic mechanisms: (1) a verified $100\%$-retention \texttt{{full\_vehicle}} Region-of-Interest (ROI) crop ($2.29\times$ pixel density gain) paired with 5-channel CoordConv; (2) a 5-stage strided residual backbone ($3.84\times$ MACs reduction) with zero-initialized unit-centered residual CBAM; (3) zero-initialized pose-conditioned FiLM with exact Epoch-0 identity Jacobian; and (4) \textbf{{Pose-Conditioned Component-Specific Spatial Attention}} ($A_1\dots A_5$) and visibility prediction ($\hat{{\mathbf{{v}}}}$) supervised solely during training by counterfactual part masks extracted from the $2^5=32$ state hypercube. Evaluated on a leak-free 3-way split (\textbf{{Protocol T0}}: $N_{{\text{{train}}}}=576$ raw / $2,304$ augmented, $N_{{\text{{val}}}}=96$, $N_{{\text{{test}}}}=96$) with validation-frozen thresholds $\tau^*$, the best single-seed variant, \textbf{{PA-SCAN + Part Attention (E6)}}, reaches \textbf{{98.12\%}} mean accuracy, \textbf{{0.9811}} macro F1, \textbf{{90.62\%}} exact 5-component match, \textbf{{0.9418}} worst-elevation F1, and the lowest calibration error (\textbf{{0.0190}} ECE, \textbf{{0.0172}} Brier score), matching a from-scratch ResNet-18 ($11.18\text{{M}}$, $97.50\%$) within the statistical resolution of the test set ($96$ images, $480$ decisions; 95\% Wilson interval of about $\pm 1.5$ points) while using $32\%$ fewer parameters. Across three random seeds ($\text{{ddof}}=1$), \textbf{{PA-SCAN v2 Full (E9)}} attains $97.50 \pm 0.36\%$ accuracy, on par with ResNet-18 ($97.57 \pm 0.12\%$) and with a $3.0\times$ smaller cross-seed standard deviation than PA-SCAN v1 ($\pm 1.07\%$), and lifts self-occluded F1 over v1 by $+3.29$ points ($0.8722 \to 0.9051$). Its mask-supervised component attention concentrates \textbf{{85.61\%}} spatial energy-in-mask ($3.81\times$ Stage-5 Grad-CAM) with a \textbf{{799.6$\times$}} causal foreground-to-background deletion ratio while running at \textbf{{166.3--231.9 FPS}} ($48.46\text{{ MB}}$ peak VRAM) on an NVIDIA RTX 3050 Laptop GPU. We also transparently report that every from-scratch model, including ours, falls to near-chance accuracy ($52$--$58\%$) on globally held-out azimuths (\textbf{{T1}}), held-out top-down elevation (\textbf{{T2}}), and uncompensated 6-pixel input shifts, and that cross-vehicle generalization (\textbf{{T3}}) is untested on our single-mesh data.
\end{{abstract}}

\noindent\textbf{{Keywords:}} Vehicle component state recognition; Component-specific spatial attention; Pose-conditioned FiLM; Visibility-aware learning; Counterfactual mask supervision; Multi-label classification; Quantitative explainability.

\section{{Introduction}}
\label{{sec:intro}}
Intelligent Transportation Systems (ITS), Mobility Digital Twins \cite{{wang2022mobility}}, automated automotive quality inspection, and vulnerable-road-user active safety systems require accurate, low-latency recognition of articulated exterior vehicle states. Determining whether each of the four passenger doors (\texttt{{front\_left\_door}} / \texttt{{FL}}, \texttt{{front\_right\_door}} / \texttt{{FR}}, \texttt{{rear\_left\_door}} / \texttt{{RL}}, \texttt{{rear\_right\_door}} / \texttt{{RR}}) and the engine \texttt{{hood}} is open or closed enables real-time synchronization between physical vehicles and virtual 3D replicas as well as Door Opening Warning (DOW) safety telemetry.

Simultaneous 5-component binary state recognition across $360^\circ$ orbital camera azimuths ($\theta \in \{{0^\circ, 45^\circ, \dots, 315^\circ\}}$) and three camera elevations ($\phi \in \{{\texttt{{mid}}, \texttt{{high}}, \texttt{{top}}\}}$) presents four coupled geometric, statistical, and methodological challenges:
\begin{{enumerate}}
    \item \textbf{{Combinatorial State Hypercube ($2^5 = 32$):}} Five independent binary closures form $32$ structural configurations. Multi-label models must infer every bit independently without memorizing spurious inter-door co-occurrence shortcuts.
    \item \textbf{{Spatial Collapse under Global Pooling:}} Standard CNNs apply $1\times 1$ Global Average Pooling (GAP) \cite{{he2016resnet,liu2018coordconv}}, whose shift invariance removes explicit 2D layout from the pooled descriptor; shallow GAP networks consequently struggle to distinguish front vs.\ rear and left vs.\ right doors across $SO(2)$ viewpoints, whereas deeper residual networks recover part of this layout through zero padding and channel coding (Section~\ref{{sec:results}}).
    \item \textbf{{Ill-Posed Micro-Scale Self-Occlusion:}} Counterfactual pixel-difference auditing reveals that far-side doors (\texttt{{FR}}, \texttt{{RR}}) alter only $0.91\%$--$1.15\%$ of ROI pixels on average across elevations, making binary classification ill-conditioned without explicit visibility modeling and part-localized spatial attention.
    \item \textbf{{Evaluation Rigor and Calibration:}} Tuning per-label decision thresholds on the same validation set used to report final accuracy introduces selection bias, and within-grid angle interpolation must be strictly separated from global held-out viewpoint extrapolation and OOD stress tests.
\end{{enumerate}}

To address these challenges without large Vision-Language Models or heavy pre-trained backbones, we introduce \textbf{{Multi-Scale PA-SCAN v2}}, combining deterministic geometric preprocessing (verified $100\%$-retention ROI, 5-channel CoordConv, \texttt{{float32}} $L_\infty$ counterfactual masking) with a compact, well-conditioned multi-task CNN ($7.57\text{{M}}$--$7.64\text{{M}}$ parameters, $0.875\text{{ GMACs}}$) verified through multi-protocol testing, calibration analysis, selective risk curves, and causal deletion faithfulness.

\section{{Related Work}}
\label{{sec:related}}
\subsection{{Fine-Grained Vehicle Parsing, Articulated Parts, and Synthetic 3D Data}}
Fine-grained vehicle attribute and part recognition has been studied across real-world benchmarks such as CompCars \cite{{yang2015compcars}} and multi-view keypoint frameworks such as CarFusion \cite{{reddy2018carfusion}}. More recently, synthetic 3D rendering pipelines have enabled controlled multi-view part supervision: Kim et al.\ \cite{{kim2022synthetic}} introduced the Simulated Articulated VEhicles Dataset (SAVED) for articulated vehicle recognition, Miao et al.\ \cite{{miao2021parsing}} developed arbitrary-view 2D/3D vehicle parsing for cooperative vehicle-infrastructure systems (CVIS), and Liu et al.\ \cite{{liu2022partseg}} studied unsupervised domain adaptation for vehicle part segmentation from synthetic 3D models (UDA-Part). In parallel, multi-view neural reconstruction methods such as PARIS \cite{{liu2023paris}} jointly recover part geometry and articulation motion from paired static states, and Mobility Digital Twin architectures \cite{{wang2022mobility}} connect physical vehicles to cloud-edge virtual replicas. Because synthetic 3D vehicle data alone is established \cite{{kim2022synthetic,liu2022partseg}}, our contribution focuses specifically on \emph{{real-time single-frame articulated state recognition}} via pose-conditioned component-specific spatial attention, training-only counterfactual part-mask and visibility supervision, and a leak-free multi-protocol evaluation suite.

\subsection{{Spatial Encoding, Attention, Calibration, and Attribution Faithfulness}}
Modern lightweight vision baselines include ResNet \cite{{he2016resnet}} and MobileNetV3 \cite{{howard2019mobilenetv3}}. CoordConv \cite{{liu2018coordconv}} mitigates translational blindness by concatenating Cartesian coordinate channels, while SENet \cite{{hu2018se}}, CBAM \cite{{woo2018cbam}}, and FiLM \cite{{perez2018film}} introduce channel, spatial, and conditional affine modulation. For reliable deployment, Guo et al.\ \cite{{guo2017calibration}} formalized Expected Calibration Error (ECE) for neural confidence assessment, and Geifman and El-Yaniv \cite{{geifman2017selective}} formalized selective classification risk-coverage trade-offs. Finally, Adebayo et al.\ \cite{{adebayo2018sanity}} showed that visually plausible Grad-CAM heatmaps \cite{{selvaraju2017gradcam}} cannot be trusted without quantitative localization and perturbation faithfulness tests. PA-SCAN v2 synthesizes these principles into a unified from-scratch network audited via energy-in-mask and causal deletion faithfulness.

\section{{Mathematical Formulation and PA-SCAN v2 Architecture}}
\label{{sec:method}}

\begin{{figure}}[t]
\centering
{TIKZ_P1_ARCH}
\caption{{Architecture of Multi-Scale PA-SCAN v2 integrating verified $100\%$-retention \texttt{{full\_vehicle}} ROI + 5-channel CoordConv, a 5-stage strided residual backbone ($0.867$--$0.875\text{{ GMACs}}$), unit-centered residual CBAM, zero-initialized pose-conditioned FiLM, component-specific spatial attention ($A_1\dots A_5$), visibility prediction ($\hat{{\mathbf{{v}}}}$), and five disentangled classifier heads. Counterfactual masks $\mathbf{{M}}_k$ and visibility ratios $v_k$ (dashed crimson) supervise training exclusively with zero inference overhead.}}
\label{{fig:arch}}
\end{{figure}}

\subsection{{Problem Geometry and Failure of Global Average Pooling}}
Let a 3D vehicle with binary closure state $\mathbf{{y}} = (y_1, \dots, y_5) \in \{{0,1\}}^5$ be projected onto a 2D image plane $I \in \mathbb{{R}}^{{H_0 \times W_0 \times 3}}$ under a pinhole camera model with intrinsic matrix $\mathbf{{K}}$ and orbital extrinsic pose $(\mathbf{{R}}(\theta, \phi), \mathbf{{t}})$ parameterized by azimuth $\theta \in SO(2)$ and elevation $\phi \in \Phi$:
\begin{{equation}}
\tilde{{\mathbf{{u}}}} = \pi\!\big(\mathbf{{K}}\,[\mathbf{{R}}(\theta, \phi) \mid \mathbf{{t}}]\,\mathbf{{X}}_{{3\text{{D}}}}(\mathbf{{y}})\big), \qquad \pi([x,y,z]^\top) = [x/z,\, y/z]^\top.
\label{{eq:pinhole}}
\end{{equation}}
For any convolutional feature map $\mathbf{{F}} \in \mathbb{{R}}^{{C \times H \times W}}$ and 2D spatial shift operator $\mathcal{{T}}_{{\Delta u, \Delta v}}$ (with circular boundary), standard Global Average Pooling satisfies:
\begin{{equation}}
\mathrm{{GAP}}(\mathcal{{T}}_{{\Delta u, \Delta v}}\mathbf{{F}})_c = \frac{{1}}{{HW}}\sum_{{h=1}}^{{H}}\sum_{{w=1}}^{{W}} F_{{c, h-\Delta v, w-\Delta u}} = \mathrm{{GAP}}(\mathbf{{F}})_c,
\label{{eq:gap_collapse}}
\end{{equation}}
so the pooled descriptor carries no explicit image-coordinate information (the identity is exact for circular shifts and holds for zero-padded shifts only while the feature support stays inside the frame). Empirically, a shallow plain CNN with GAP reaches only $6.25\%$ exact 5-component match ($65.21\%$ mean accuracy) on our multi-view benchmark. This is a capacity-dependent effect rather than an impossibility result: deeper GAP-terminated networks (Residual CNN + GAP: $95.00\%$; ResNet-18: $97.50\%$; Table~\ref{{tab:main_results}}) recover most of the layout because zero padding and wide receptive fields let individual channels encode absolute position.

\subsection{{Classical ROI Cropping Audit and 5-Channel CoordConv}}
To eliminate train/serve preprocessing skew, deterministic ROI cropping is decoupled from learned layers. For a normalized crop box $\Omega_{{\text{{ROI}}}} = [x_1, y_1, x_2, y_2] \subset [0,1]^2$ applied to raw frame $\Omega_0$ ($1264 \times 625$), spatial pixel density gain $G_{{\text{{ROI}}}}$ and foreground pixel retention $R_{{\text{{fg}}}}$ are:
\begin{{equation}}
G_{{\text{{ROI}}}} = \frac{{1}}{{(x_2 - x_1)(y_2 - y_1)}}, \qquad
R_{{\text{{fg}}}} = \frac{{\sum_{{(u,v) \in \Omega_{{\text{{ROI}}}}}} M_{{\text{{fg}}}}(u,v)}}{{\sum_{{(u,v) \in \Omega_0}} M_{{\text{{fg}}}}(u,v)}}.
\label{{eq:roi_metrics}}
\end{{equation}}
Auditing a tight legacy crop $(0.17, 0.19, 0.83, 0.62)$ across all $768$ canonical renders (Fig.~\ref{{fig:roi_visual}}) exposed severe foreground truncation on elevated viewpoints: $R_{{\text{{fg}}}} = 88.96\%$ mean ($68.70\%$ min, $75.0\%$ truncated frames) on \texttt{{high}}, and $75.36\%$ mean ($50.58\%$ min, $100.0\%$ truncated frames) on \texttt{{top}}. Our verified \texttt{{full\_vehicle}} ROI $(0.24, 0.08, 0.76, 0.92)$ guarantees $R_{{\text{{fg}}}} = 100.00\%$ across all $768$ renders ($0\%$ truncation) with $G_{{\text{{ROI}}}} = 2.29\times$. Normalized Cartesian coordinate grids are concatenated with the resized RGB crop ($H=W=224$):
\begin{{equation}}
\mathbf{{X}}_0 = \mathrm{{Concat}}(I_{{\text{{ROI}}}}, X, Y) \in \mathbb{{R}}^{{5 \times 224 \times 224}}, \qquad X_{{h,w}} = -1 + \frac{{2w}}{{W-1}}, \qquad Y_{{h,w}} = -1 + \frac{{2h}}{{H-1}}.
\label{{eq:coordconv}}
\end{{equation}}

\begin{{figure}}[t]
\centering
\includegraphics[width=0.98\textwidth]{{figures/fig2_dataset_roi_visual.png}}
\caption{{Visual ROI audit on real 3D vehicle renders (all five components OPEN) across \texttt{{mid}}, \texttt{{high}}, and \texttt{{top}} elevations. The red legacy crop $(0.17, 0.19, 0.83, 0.62)$ truncates lower doors and rear body on elevated views, whereas the green verified \texttt{{full\_vehicle}} ROI $(0.24, 0.08, 0.76, 0.92)$ retains $100.0\%$ of foreground pixels across all $768$ renders.}}
\label{{fig:roi_visual}}
\end{{figure}}

\subsection{{Strided Residual Backbone and Complexity Analysis}}
Each backbone stage $l \in \{{1,\dots,5\}}$ applies a strided residual block ($s=2$) with widths $C_l \in \{{32, 64, 128, 256, 512\}}$ ($224 \to 112 \to 56 \to 28 \to 14 \to 7$):
\begin{{equation}}
\mathbf{{F}}_l = \mathrm{{GELU}}\!\Big(\mathrm{{BN}}\big(W_{{l,2}} * \mathrm{{Drop}}(\mathrm{{GELU}}(\mathrm{{BN}}(W_{{l,1}}^{{(s=2)}} * \mathbf{{F}}_{{l-1}})))\big) + \mathrm{{BN}}(W_{{l,\text{{proj}}}}^{{(s=2)}} * \mathbf{{F}}_{{l-1}})\Big).
\label{{eq:resblock}}
\end{{equation}}
Performing spatial downsampling directly inside $W_{{l,1}}^{{(s=2)}}$ reduces per-stage multiply-accumulate operations (MACs) by nearly $4\times$ relative to stride-1 convolution followed by $2\times 2$ MaxPool:
\begin{{equation}}
\mathrm{{MACs}}_l^{{\text{{strided}}}} = \frac{{H_{{l-1}} W_{{l-1}}}}{{4}}\Big(k^2 C_{{l-1}} C_l + k^2 C_l^2 + C_{{l-1}} C_l\Big) \approx \frac{{1}}{{4}}\,\mathrm{{MACs}}_l^{{\text{{pool}}}},
\label{{eq:macs}}
\end{{equation}}
yielding a total complexity of $\mathbf{{0.867\text{{ GMACs}}}}$ for PA-SCAN v1 and $\mathbf{{0.875\text{{ GMACs}}}}$ for full PA-SCAN v2 ($+0.9\%$ compute overhead).

\subsection{{Well-Conditioned Unit-Centered Residual CBAM and Multi-Scale Fusion}}
In standard CBAM \cite{{woo2018cbam}}, multiplying sequential Sigmoid channel and spatial gates at zero initialization ($\sigma(0)=0.5$) attenuates Stage-5 signal variance by a factor of $16$:
\begin{{equation}}
\mathbb{{E}}[\tilde{{\mathbf{{F}}}}_5^{{\text{{std}}}}] = (0.5 \cdot 0.5)\,\mathbb{{E}}[\mathbf{{F}}_5] = 0.25\,\mathbb{{E}}[\mathbf{{F}}_5], \qquad
\mathrm{{Var}}(\tilde{{\mathbf{{F}}}}_5^{{\text{{std}}}}) = \frac{{1}}{{16}}\,\mathrm{{Var}}(\mathbf{{F}}_5).
\label{{eq:cbam_attenuation}}
\end{{equation}}
When fused with unattenuated Stage-4 activations $\mathbf{{F}}_4$, this variance mismatch destabilizes early optimization. Our zero-initialized \textbf{{Unit-Centered Residual CBAM}} centers both gates identically at $0.5 + \sigma(0) = 1.0$:
\begin{{align}}
\mathbf{{w}}_{{\text{{SE}}}} &= 0.5 + \sigma\big(W_2\,\mathrm{{ReLU}}(W_1\,\mathrm{{GAP}}(\mathbf{{F}}_5))\big) \in [0.5, 1.5]^{{512}}, \label{{eq:se}}\\
\tilde{{\mathbf{{F}}}}_5 &= (\mathbf{{F}}_5 \odot \mathbf{{w}}_{{\text{{SE}}}}) \odot \Big(0.5 + \sigma\big(\mathrm{{Conv}}_{{3\times 3}}([\mathrm{{Mean}}_c \,\|\, \mathrm{{Max}}_c])\big)\Big). \label{{eq:spatial}}
\end{{align}}
Stage-4 ($\mathbf{{F}}_4 \in \mathbb{{R}}^{{256\times 14\times 14}}$) and bilinearly upsampled $\tilde{{\mathbf{{F}}}}_5$ are projected via $1\times 1$ convolution into $\mathbf{{F}}_{{\text{{ms}}}} \in \mathbb{{R}}^{{64\times 14\times 14}}$ and summarized by a $6\times 6$ hybrid peak-average grid:
\begin{{equation}}
\mathbf{{s}} = \mathrm{{Flatten}}\!\Big(0.5\,\mathrm{{AvgPool}}_{{6\times 6}}(\mathbf{{F}}_{{\text{{ms}}}}) + 0.5\,\mathrm{{MaxPool}}_{{6\times 6}}(\mathbf{{F}}_{{\text{{ms}}}})\Big) \in \mathbb{{R}}^{{2304}}.
\label{{eq:grid}}
\end{{equation}}

\subsection{{Zero-Initialized Pose-Conditioned FiLM and Component-Specific Spatial Attention}}
From $\mathbf{{g}} = \mathrm{{GAP}}(\tilde{{\mathbf{{F}}}}_5) \in \mathbb{{R}}^{{512}}$, auxiliary pose heads predict 8 azimuth bins $\mathbf{{z}}_{{\text{{az}}}}$ and 3 elevation bins $\mathbf{{z}}_{{\text{{el}}}}$. Detached pose probabilities $\mathbf{{p}}_{{\text{{pose}}}} = [\mathrm{{Softmax}}(\mathrm{{sg}}(\mathbf{{z}}_{{\text{{az}}}})) \,\|\, \mathrm{{Softmax}}(\mathrm{{sg}}(\mathbf{{z}}_{{\text{{el}}}}))]$ condition a zero-initialized FiLM generator producing $(\boldsymbol{{\gamma}}, \boldsymbol{{\beta}}) \in \mathbb{{R}}^{{2304 \times 2}}$:
\begin{{equation}}
\tilde{{\mathbf{{s}}}} = \big(\mathbf{{1}} + \tanh(\boldsymbol{{\gamma}})\big) \odot \mathbf{{s}} + \boldsymbol{{\beta}}, \qquad
\left.\frac{{\partial \tilde{{\mathbf{{s}}}}}}{{\partial \mathbf{{s}}}}\right|_{{t=0}} = \mathrm{{diag}}\big(\mathbf{{1}} + \tanh(\mathbf{{0}})\big) = \mathbf{{I}},
\label{{eq:film}}
\end{{equation}}
guaranteeing well-posed identity Jacobian initialization at Epoch 0 while preventing classification gradients from corrupting pose estimation. Concurrently, our \textbf{{Component-Specific Spatial Attention}} module predicts $K=5$ viewpoint-steered spatial attention maps $A_k \in [0,1]^{{14\times 14}}$ from $[\mathbf{{F}}_{{\text{{ms}}}}, X_{{14}}, Y_{{14}}]$ modulated by $\mathbf{{p}}_{{\text{{pose}}}}$, pooling dedicated localized part descriptors $\mathbf{{f}}_k \in \mathbb{{R}}^{{64}}$:
\begin{{equation}}
\mathbf{{f}}_k = 0.5\,\frac{{\sum_{{h,w}} A_k(h,w)\,\mathbf{{F}}_{{\text{{ms}}}}(h,w)}}{{\sum_{{h,w}} A_k(h,w) + \epsilon}} + 0.5\,\mathrm{{MaxPool}}\!\big(\mathbf{{F}}_{{\text{{ms}}}} \odot (0.5 + A_k)\big).
\label{{eq:partattn}}
\end{{equation}}
Five disentangled LayerNorm MLP heads map $[\tilde{{\mathbf{{s}}}} \,\|\, \mathbf{{f}}_k] \in \mathbb{{R}}^{{2368}}$ to component logits $\ell_1, \dots, \ell_5$, while an auxiliary visibility head maps $[\mathbf{{g}} \,\|\, \mathbf{{p}}_{{\text{{pose}}}}]$ to predicted relative visibilities $\hat{{\mathbf{{v}}}} \in [0,1]^5$.

\subsection{{Counterfactual Part-Mask Extraction, Zero-MI Split, and Multi-Task Loss}}
Because our synthetic dataset covers the complete $2^5=32$ binary state hypercube at every viewpoint $(\theta, \phi)$, pairing training renders differing strictly in component $k$ (evaluated in \texttt{{float32}} to prevent \texttt{{uint8}} wraparound overflow) yields exact visible part-difference maps and normalized visibility ratios (Fig.~\ref{{fig:counterfactual}}):
\begin{{align}}
\Delta_k(\theta,\phi) &= \frac{{1}}{{16}}\sum_{{y_{{-k}} \in \{{0,1\}}^4}} \big\| I_{{\text{{ROI}}}}(y_k{{=}}1, y_{{-k}}, \theta, \phi) - I_{{\text{{ROI}}}}(y_k{{=}}0, y_{{-k}}, \theta, \phi) \big\|_\infty, \label{{eq:counterfactual}}\\
M_k(\theta,\phi) &= \mathrm{{Pool}}_{{14\times 14}}\!\big(\mathbb{{I}}[\Delta_k \ge 18]\big), \qquad
v_k(\theta,\phi) = \frac{{\mathrm{{Area}}(M_k(\theta,\phi))}}{{\max_{{\theta',\phi'}}\mathrm{{Area}}(M_k(\theta',\phi'))}} \in [0,1]. \label{{eq:vis_ratio}}
\end{{align}}

\begin{{figure}}[t]
\centering
\includegraphics[width=0.98\textwidth]{{figures/fig3_counterfactual_visibility.png}}
\caption{{(a) Counterfactual pixel-difference pipeline at (\texttt{{high}}, $45^\circ$) isolating articulated door/hood pixels in \texttt{{float32}} $L_\infty$ norm and producing five color-coded target masks $M_k$. (b) Physical relative visibility matrix $v_k(\theta,\phi) \in [0,1]$ across $5$ components $\times$ $24$ camera viewpoints, explaining why far-side doors (\texttt{{FR}}, \texttt{{RR}}) fall into $v_k < 0.15$.}}
\label{{fig:counterfactual}}
\end{{figure}}

Pairing complementary states $(y_k=0, y_k=1)$ at identical training/validation/test viewpoints enforces zero mutual information between camera azimuth and target bit:
\begin{{equation}}
I(Y_k; \Theta) = \sum_{{y \in \{{0,1\}}}} \sum_{{\theta \in \Theta}} P(y, \theta)\,\log\frac{{P(y,\theta)}}{{P(y)P(\theta)}} = 0.
\label{{eq:mi_zero}}
\end{{equation}}
With positive class weighting $w_{{\text{{pos}},k}} = N_{{\text{{neg}},k}}/N_{{\text{{pos}},k}}$ and binary label smoothing $y_k^{{\text{{smooth}}}} = (1-\epsilon)y_k + 0.5\epsilon$ ($\epsilon=0.03$) \cite{{muller2019labelsmoothing}}, PA-SCAN v2 minimizes:
\begin{{align}}
\mathcal{{L}}_{{\text{{BCE}}}}^{{\text{{smooth}}}} &= -\frac{{1}}{{K}}\sum_{{k=1}}^{{K}}\Big[w_{{\text{{pos}},k}}\,y_k^{{\text{{smooth}}}}\log\sigma(\ell_k) + (1 - y_k^{{\text{{smooth}}}})\log\big(1-\sigma(\ell_k)\big)\Big], \label{{eq:bce}}\\
\mathcal{{L}}_{{\text{{total}}}} &= \mathcal{{L}}_{{\text{{BCE}}}}^{{\text{{smooth}}}} + \lambda_{{\text{{pose}}}}\mathcal{{L}}_{{\text{{pose}}}} + \lambda_{{\text{{vis}}}}\|\hat{{\mathbf{{v}}}}-\mathbf{{v}}\|_2^2 + \lambda_{{\text{{mask}}}}\|A - M\|_2^2, \label{{eq:loss_total}}
\end{{align}}
with $\lambda_{{\text{{pose}}}}=0.35$, $\lambda_{{\text{{vis}}}}=0.20$, $\lambda_{{\text{{mask}}}}=0.25$, and analytic logit gradient (for $w_{{\text{{pos}},k}}=1$):
\begin{{equation}}
\frac{{\partial \mathcal{{L}}_{{\text{{BCE}}}}^{{\text{{smooth}}}}}}{{\partial \ell_k}} = \frac{{1}}{{K}}\big(\sigma(\ell_k) - y_k^{{\text{{smooth}}}}\big),
\label{{eq:bce_grad}}
\end{{equation}}
optimized via AdamW ($\text{{wd}}=5\times 10^{{-4}}$) and OneCycleLR cosine annealing for 28 epochs. Neither counterfactual masks nor camera pose metadata are required at inference time.

\subsection{{Unified Decision Policy, Calibration, Statistics, and Causal Faithfulness}}
Across evaluation and deployment, we apply a single threshold decision policy $\hat{{y}}_k = \mathbb{{I}}[p_k \ge \tau_k^*]$ where $p_k = \sigma(\ell_k) = P(\text{{OPEN}})$, tuning $\tau_k^*$ exclusively on the validation split (tie-broken toward $0.50$) and separating open probability from predicted-class confidence $c_k$:
\begin{{equation}}
\tau_k^* = \arg\max_{{\tau \in [0.20, 0.80]}} F_1^{{\text{{val}}}}(\tau), \qquad
c_k = \hat{{y}}_k\,p_k + (1 - \hat{{y}}_k)(1 - p_k) \in \big[\min(\tau_k^*, 1-\tau_k^*),\, 1\big].
\label{{eq:decision_policy}}
\end{{equation}}
The range of $c_k$ reduces to $[0.5, 1]$ only when $\tau_k^* = 0.5$ (which holds for all five seed-42 thresholds of PA-SCAN v2); ECE is always computed at the fixed $0.5$ cut. Probability calibration (10-bin ECE and Brier Score) \cite{{guo2017calibration}}, unbiased multi-seed sample standard deviation ($n=3$, $\text{{ddof}}=1$), symmetric Grad-CAM localization ($E_{{\text{{mask}}}}$), and causal deletion ratio ($\rho_{{\text{{causal}}}}$) \cite{{selvaraju2017gradcam,adebayo2018sanity}} are computed as:
\begin{{equation}}
\mathrm{{ECE}} = \sum_{{b=1}}^{{10}} \frac{{|I_b|}}{{N}}\big|\mathrm{{acc}}(I_b) - \mathrm{{conf}}(I_b)\big|, \qquad
E_{{\text{{mask}}}} = \frac{{\sum_{{h,w}} H_k M_k^{{\text{{dil}}}}}}{{\sum_{{h,w}} H_k + \epsilon}}, \qquad
\rho_{{\text{{causal}}}} = \frac{{\mathbb{{E}}[\Delta P_{{\text{{fg}}}}]}}{{\mathbb{{E}}[\Delta P_{{\text{{bg}}}}]}}.
\label{{eq:gradcam_faith}}
\end{{equation}}

\section{{Experimental Protocol and Results}}
\label{{sec:results}}
\subsection{{Dataset Audit and Leak-Free Multi-Protocol Splits}}
Canonical dataset auditing verified all $32 \times 3 \times 8 = 768$ raw renders ($256$ \texttt{{mid}}, $256$ \texttt{{high}}, $256$ \texttt{{top}}; $0$ missing slots; $0$ duplicate SHA-256 hashes; exact $50/50$ balance per label) plus $5,376$ offline augmented derivatives ($6,144$ total images), with zero silent label mutation in loaders. All protocols enforce strict \texttt{{source\_id}} disjointness ($\text{{train}}\cap\text{{val}}=\text{{train}}\cap\text{{test}}=\text{{val}}\cap\text{{test}}=\emptyset$):
\begin{{itemize}}
    \item \textbf{{T0 (Within-Grid 3-Way):}} $576$ raw train renders ($2,304$ with $3\times$ offline training-only aug), $96$ raw validation renders (model selection \& threshold tuning), and $96$ independent raw test renders ($32$ per elevation; $12$ per azimuth).
    \item \textbf{{T1 (Global Held-Out Azimuth):}} Azimuths $90^\circ$ and $270^\circ$ ($N_{{\text{{test}}}}=192$) completely excluded from train and validation.
    \item \textbf{{T2 (Leave-Top-Elevation-Out):}} The entire \texttt{{top}} elevation ($N_{{\text{{test}}}}=256$) excluded from train and validation.
    \item \textbf{{T6 (OOD Visual Corruptions \& Spatial Shift):}} Gaussian noise ($\sigma \in \{{0.05, 0.10\}}$ added in normalized-tensor units, i.e.\ $\sigma_{{\text{{pix}}}} \approx 0.011$--$0.023$ on the $[0,1]$ pixel scale), affine intensity shifts ($0.75\times, 1.25\times$), $3\times 3$ box blur, and an uncompensated $6$-pixel circular translation of the $224\times 224$ input on the T0 independent test set.
\end{{itemize}}

\begin{{figure}}[t]
\centering
\includegraphics[width=0.98\textwidth]{{figures/fig2_roi_and_ablation.png}}
\caption{{(a) Quantitative foreground pixel retention audit across $768$ raw renders and resulting T0 Independent Test Exact Match gain ($+5.21$ points) of \texttt{{full\_vehicle}} ROI under online-only augmentation. (b) T0 Independent Test Macro-F1 and Exact Match across from-scratch baselines and PA-SCAN v2 ablations.}}
\label{{fig:roi_ablation}}
\end{{figure}}

\begin{{table}}[t]
\centering
\caption{{PA-SCAN v2 ablation matrix, from-scratch baselines, and multi-protocol evaluation on Independent Test splits (ROI = \texttt{{full\_vehicle}}, validation-frozen thresholds $\tau^*$). E-rows use 28 epochs with $3\times$ offline training augmentation (single-seed values are seed 42); the three $\text{{aug}}=0$ baseline rows use 35 epochs without offline augmentation and are therefore not augmentation-matched to the E-rows. T1/T2 columns report macro F1 at near-chance accuracy ($52.1$--$55.4\%$ on T1, $53.0$--$58.0\%$ on T2), where a constant all-OPEN predictor scores $0.667$ F1. Multi-seed entries report mean $\pm$ unbiased sample std ($\text{{ddof}}=1$) over seeds $\{{42, 123, 999\}}$. Calibration reports exact 10-bin macro ECE (and Brier score in parentheses for peak E6).}}
\label{{tab:main_results}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lcccccccc}}
\toprule
\textbf{{Model Variant (All From Scratch)}} & \textbf{{Params}} & \textbf{{T0 Test Acc ($\tau^*$)}} & \textbf{{T0 Exact Match}} & \textbf{{T0 Macro F1}} & \textbf{{T0 Worst-Elev F1}} & \textbf{{T1 Unseen-Az F1}} & \textbf{{T2 Unseen-Top F1}} & \textbf{{Test ECE $\downarrow$}} \\
\midrule
Plain CNN + GAP ($\text{{aug}}=0$) & 1.82\,M & 65.21\% & 6.25\% & 0.7354 & 0.7203 & --- & --- & 0.1349 \\
MobileNetV3-Small ($\text{{aug}}=0$) \cite{{howard2019mobilenetv3}} & 1.52\,M & 87.71\% & 44.79\% & 0.9063 & 0.8598 & --- & --- & 0.0275 \\
Residual CNN + GAP ($\text{{aug}}=0$) & 5.14\,M & 95.00\% & 79.17\% & 0.9503 & 0.8522 & --- & --- & 0.0438 \\
\midrule
E0: PA-SCAN v1 (8-Azimuth FiLM) & 7.50\,M & 96.25\% (97.43$\pm$1.07\%) & 85.42\% (88.89$\pm$3.18\%) & 0.9627 (0.9743$\pm$0.0105) & 0.9078 & 0.4573 & 0.4938 & 0.0293 \\
E5: PA-SCAN + Joint Az/Elev Pose & 7.53\,M & 95.83\% & 81.25\% & 0.9582 & 0.8903 & --- & --- & 0.0309 \\
\textbf{{E6: PA-SCAN + PartAttn + Mask}} & \textbf{{7.57\,M}} & \textbf{{98.12\%}} & \textbf{{90.62\%}} & \textbf{{0.9811}} & \textbf{{0.9418}} & --- & --- & \textbf{{0.0190}} (0.0172 Brier) \\
E7: PA-SCAN + Visibility Head & 7.53\,M & 97.50\% & 88.54\% & 0.9751 & 0.9311 & --- & --- & 0.0238 \\
\textbf{{E9: PA-SCAN v2 Full}} & \textbf{{7.64\,M}} & 97.29\% (\textbf{{97.50$\pm$0.36\%}}) & 88.54\% (88.54$\pm$1.04\%) & 0.9732 (\textbf{{0.9752$\pm$0.0034}}) & 0.9211 (\textbf{{0.9296}}) & 0.4682 & 0.5068 & 0.0267 \\
E10: ResNet-18 Baseline \cite{{he2016resnet}} & 11.18\,M & 97.50\% (97.57$\pm$0.12\%) & 89.58\% (89.93$\pm$0.60\%) & 0.9748 (0.9755$\pm$0.0012) & 0.9233 (0.9253) & 0.4982 & 0.3281 & 0.0209 \\
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

\subsection{{ROI Audit, Ablation Matrix, Azimuth Polar Breakdown, and Pareto Frontier}}
Replacing the legacy crop with \texttt{{full\_vehicle}} recovers $24.64\%$ top-down foreground pixels (Fig.~\ref{{fig:roi_ablation}}(a)) and raises T0 Exact Match from $70.83\%$ to $76.04\%$ ($+5.21$ points, i.e.\ $5$ of $96$ test images in a single-seed run) under online-only augmentation, while $3\times$ offline training augmentation elevates PA-SCAN v1 to $89.58\%$ Exact Match (Fig.~\ref{{fig:ood_aug}}(b)). In Table~\ref{{tab:main_results}} and Fig.~\ref{{fig:roi_ablation}}(b), \textbf{{E6 (PA-SCAN + Component Attention + Mask Supervision)}} attains the highest independent test accuracy (\textbf{{98.12\%}}), exact match (\textbf{{90.62\%}}, $+5.21$ points over E0), worst-elevation macro F1 (\textbf{{0.9418}}), and lowest calibration error (\textbf{{0.0190}} ECE, \textbf{{0.0172}} Brier). E6 was run with a single seed and its margin over ResNet-18 ($97.50\%$) is $3$ of $480$ decisions (two-proportion $z=0.66$, $p=0.51$), so we treat E6, E7, E9, and ResNet-18 as statistically tied on T0. Under the matched no-offline-augmentation setting of the baseline rows, PA-SCAN v1 reaches $94.58\%$ ($76.04\%$ exact) and ResNet-18 $96.88\%$ ($85.42\%$ exact); the gains of the E-rows over the $\text{{aug}}=0$ baselines therefore combine architectural and augmentation effects. Across three seeds ($\text{{ddof}}=1$), \textbf{{PA-SCAN v2 Full (E9)}} reaches $97.50 \pm 0.36\%$, indistinguishable from ResNet-18 ($97.57 \pm 0.12\%$; Welch $p=0.78$), with a $3.0\times$ smaller cross-seed standard deviation than PA-SCAN v1 ($\pm 1.07\%$; with only $n=3$ seeds this ratio is indicative, $F_{{2,2}}=8.8$, $p=0.10$). On the unseen-viewpoint protocols every from-scratch model is close to chance: accuracy is $52.1$--$55.4\%$ on \textbf{{T1}} and $53.0$--$58.0\%$ on \textbf{{T2}} (ROC-AUC $0.54$--$0.62$). PA-SCAN v2's higher \textbf{{T2}} macro F1 ($0.5068$ vs.\ $0.3281$ for ResNet-18) corresponds to a $+4.9$-point accuracy edge ($57.97\%$ vs.\ $53.05\%$) and mainly reflects ResNet-18's low recall, while on \textbf{{T1}} ResNet-18 is ahead ($0.4982$ vs.\ $0.4682$ F1); since a constant all-OPEN predictor scores $0.667$ F1 on these balanced labels, neither result demonstrates viewpoint extrapolation. On the $N=96$ T0 Independent Test set (Fig.~\ref{{fig:polar_pareto}}), PA-SCAN v2 reaches \textbf{{100.0\%}} mean accuracy and exact match on both \texttt{{high}} ($n=32$) and \texttt{{top}} ($n=32$) elevations as well as across five of eight orbital azimuths ($45^\circ, 90^\circ, 135^\circ, 225^\circ, 270^\circ$), with all residual errors concentrated in eye-level \texttt{{mid}} self-occluded views ($0^\circ, 180^\circ, 315^\circ$). Fig.~\ref{{fig:polar_pareto}}(b) places \textbf{{E6 on the parameter--accuracy Pareto frontier}}, with $32\%$ fewer parameters than ResNet-18 at statistically equivalent accuracy.

\begin{{figure}}[t]
\centering
\includegraphics[width=0.98\textwidth]{{figures/fig5_polar_and_pareto.png}}
\caption{{(a) $360^\circ$ orbital azimuth breakdown of PA-SCAN v2 directly on the T0 Independent Test split ($N=96$, $12$ samples/angle), showing $100\%$ exact match at $45^\circ, 90^\circ, 135^\circ, 225^\circ, 270^\circ$ and self-occlusion errors concentrated at $0^\circ, 180^\circ, 315^\circ$. (b) Pareto efficiency frontier plotting trainable parameters (M) against T0 Independent Test Exact Match (\%).}}
\label{{fig:polar_pareto}}
\end{{figure}}

\subsection{{Visibility-Bin Diagnostics, Selective Prediction, and Protocol T6 Stress Tests}}
Fig.~\ref{{fig:vis_sel}} disaggregates all $480$ independent test component decisions by physical visibility bin. PA-SCAN v2 achieves \textbf{{1.0000 F1}} on both \texttt{{visible}} ($n=224$) and \texttt{{partially\_visible}} ($n=128$) slices while raising \texttt{{low\_visible\_occluded}} ($n=128$) F1 from $0.8722$ (PA-SCAN v1) to \textbf{{0.9051}} ($+3.29$ points; ResNet-18 reaches $0.9091$ on the same slice). Following selective classification \cite{{geifman2017selective}}, abstaining on the $25\%$ lowest-confidence occluded predictions lowers error risk from $2.71\%$ to \textbf{{0.83\%}} (\textbf{{99.17\%}} accuracy at $75\%$ coverage). Under Protocol \textbf{{T6}} photometric corruptions (Fig.~\ref{{fig:ood_aug}}(a)), PA-SCAN v2 degrades by $\le 0.0019$ macro F1 across mild Gaussian noise ($\sigma=0.10$ in normalized-tensor units, $\sigma_{{\text{{pix}}}} \approx 0.023$), affine intensity shifts ($0.75\times/1.25\times$), and $3\times 3$ box blur. These perturbations are weak: under stronger raw-pixel noise ($\sigma_{{\text{{pix}}}}=0.10$) the same checkpoint drops to $92.50\%$ accuracy ($0.9273$ macro F1). Conversely, under an uncompensated $6$-pixel spatial translation (\texttt{{crop\_translation\_shift\_6px}}), all fixed-ROI models collapse to near-chance accuracy due to spatial anchoring: PA-SCAN v2 falls to $57.29\%$ accuracy ($0.4815$ macro F1) and ResNet-18 to $55.21\%$ ($0.3352$ macro F1); the F1 gap reflects different OPEN/CLOSED biases rather than a meaningful robustness advantage.

\begin{{figure}}[t]
\centering
\includegraphics[width=0.98\textwidth]{{figures/fig3_visibility_selective.png}}
\caption{{(a) Sliced F1 across physical visibility bins and Protocol T2 unseen top-down extrapolation. (b) Selective prediction coverage vs.\ error risk curve (risk reduced to $0.83\%$ at $75\%$ coverage).}}
\label{{fig:vis_sel}}
\end{{figure}}

\begin{{figure}}[t]
\centering
\includegraphics[width=0.98\textwidth]{{figures/fig6_robustness_ood_aug.png}}
\caption{{(a) Protocol T6 photometric OOD corruption stress test comparing PA-SCAN v2 vs.\ ResNet-18 ($\le 0.0019$ macro F1 drop under these mild perturbations). (b) Offline training augmentation volume study ($\text{{aug}}\in\{{0, 3, 7\}}$) on T0 Independent Test.}}
\label{{fig:ood_aug}}
\end{{figure}}

\subsection{{Quantitative Explainability, Causal Faithfulness, and 4-Angle Attribution Gallery}}
Across $160$ stratified independent-test component evaluations (Fig.~\ref{{fig:explain}}), standard Grad-CAM attains $22.12\%$ energy-in-mask at Stage-4 ($14\times 14$), $22.49\%$ at Stage-5 ($7\times 7$), and $29.87\%$ at Fusion ($14\times 14$), whereas PA-SCAN v2's learned \texttt{{part\_attn\_14x14}} reaches \textbf{{85.61\%}} ($3.81\times$ Stage-5 Grad-CAM). Because $A_k$ is directly supervised toward $M_k$ during training (Eq.~\ref{{eq:loss_total}}), this figure measures how well the mask supervision transfers to held-out test renders rather than emergent localization, and is not a like-for-like comparison with post-hoc Grad-CAM. In causal deletion faithfulness testing, masking ground-truth component pixels lowers predicted \texttt{{OPEN}} probability by $\Delta P_{{\text{{fg}}}}=25.39\%$, versus only $\Delta P_{{\text{{bg}}}}=0.03\%$ for equal-area background patches ($\rho_{{\text{{causal}}}}=\mathbf{{799.6\times}}$, computed from unrounded means; because its denominator is close to zero this ratio is numerically sensitive, and the absolute gap of $25.4$ points is the more robust statistic). Fig.~\ref{{fig:gradcam_4}} presents all four cardinal independent-test attribution panels ($0^\circ, 90^\circ, 180^\circ, 270^\circ$) with explicit target score signs ($+\text{{logit}}$ for OPEN, $-\text{{logit}}$ for CLOSED).

\begin{{figure}}[t]
\centering
\includegraphics[width=0.98\textwidth]{{figures/fig4_explainability_faithfulness.png}}
\caption{{(a) Quantitative spatial localization (Energy-in-Mask \%) across backbone layers vs.\ PA-SCAN v2 component attention. (b) Causal deletion faithfulness comparing foreground mask deletion against equal-area background patch deletion.}}
\label{{fig:explain}}
\end{{figure}}

\begin{{figure}}[t]
\centering
\includegraphics[width=0.98\textwidth]{{figures/fig8_gradcam_4angles.png}}
\caption{{Complete 4-cardinal-angle Independent-Test spatial attribution gallery ($0^\circ, 90^\circ, 180^\circ, 270^\circ$) reporting GT, predicted state, $P(\text{{Open}})$, predicted-class confidence, frozen threshold $\tau^*$, and explicit target score sign ($+\text{{logit}}$ / $-\text{{logit}}$).}}
\label{{fig:gradcam_4}}
\end{{figure}}

\subsection{{Measured Hardware Efficiency}}
Table~\ref{{tab:efficiency}} summarizes directly measured inference latency, throughput, compute complexity, and peak GPU VRAM on an NVIDIA GeForce RTX 3050 Laptop GPU ($4\text{{ GB}}$) and host CPU. PA-SCAN v1 achieves $4.31\text{{ ms}}$ ($231.9\text{{ FPS}}$, $47.91\text{{ MB}}$ VRAM) and $10.81\text{{ ms}}$ ($92.5\text{{ FPS}}$) across the full end-to-end pipeline, while full PA-SCAN v2 executes in $6.01\text{{ ms}}$ ($166.3\text{{ FPS}}$, $48.46\text{{ MB}}$ VRAM) on GPU and $21.21\text{{ ms}}$ ($47.2\text{{ FPS}}$) on CPU.

\begin{{table}}[htbp]
\centering
\caption{{Directly measured hardware efficiency and throughput of Multi-Scale PA-SCAN v1 and v2 on an NVIDIA GeForce RTX 3050 Laptop GPU and Host CPU.}}
\label{{tab:efficiency}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lcccccc}}
\toprule
\textbf{{Model \& Execution Mode}} & \textbf{{Precision}} & \textbf{{Params}} & \textbf{{GMACs}} & \textbf{{Peak VRAM}} & \textbf{{Latency (ms)}} & \textbf{{FPS}} \\
\midrule
PA-SCAN v1 (Host CPU) & FP32 & 7.50\,M & 0.867 & --- & $23.38 \pm 3.21$ & 42.8 \\
PA-SCAN v2 (Host CPU) & FP32 & 7.64\,M & 0.875 & --- & $21.21 \pm 0.63$ & 47.2 \\
PA-SCAN v1 (RTX 3050 GPU) & FP32 & 7.50\,M & 0.867 & 47.91\,MB & $\mathbf{{4.31 \pm 1.12}}$ & \textbf{{231.9}} \\
PA-SCAN v2 (RTX 3050 GPU) & FP32 & 7.64\,M & 0.875 & 48.46\,MB & $6.01 \pm 1.39$ & 166.3 \\
PA-SCAN v1 (Full E2E Pipeline) & FP16 AMP & 7.50\,M & 0.867 & 47.91\,MB & \textbf{{10.81}} & \textbf{{92.5}} \\
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

\section{{Discussion and Limitations}}
\label{{sec:limitations}}
While PA-SCAN v2 achieves strong within-grid accuracy, calibration, and causal faithfulness, four honest limitations bound the current scope:
\begin{{enumerate}}
    \item \textbf{{Single 3D Vehicle Mesh (Protocol T3 Future Work):}} All $768$ canonical renders derive from one synthetic 3D SUV mesh; therefore, cross-vehicle generalization across unseen body styles (sedans, hatchbacks, MPVs) and real-world photographs (\textbf{{Protocol T3}}) is not claimed here and requires multi-mesh domain randomization plus real-world validation.
    \item \textbf{{Zero-Shot Viewpoint Extrapolation (T1/T2):}} On globally held-out azimuths (\textbf{{T1}}: $52.71\%$ accuracy, $0.4682$ macro F1) and elevations (\textbf{{T2}}: $57.97\%$ accuracy, $0.5068$ macro F1), PA-SCAN v2---like ResNet-18 ($55.42\%$ and $53.05\%$ accuracy)---operates near the $50\%$ chance level, showing that single-mesh from-scratch CNNs do not extrapolate to unseen viewpoints and rely on viewpoint coverage during training.
    \item \textbf{{Crop-Centering Sensitivity:}} Protocol T6 revealed that uncompensated $6$-pixel crop shifts reduce all fixed-ROI models to near-chance accuracy (PA-SCAN v2: $57.29\%$; ResNet-18: $55.21\%$), motivating lightweight vehicle bounding-box centering and translation jitter augmentation for unconstrained camera deployments.
    \item \textbf{{Small Test Set and Nominal Azimuths:}} The T0 test split contains $96$ images ($480$ component decisions), giving 95\% Wilson intervals of roughly $\pm 1.5$ points on accuracy and $\pm 6$ points on exact match; the differences among E6, E7, E9, and ResNet-18 fall inside these intervals, and E5--E7 were run with a single seed. In addition, the eight azimuth labels denote successive fixed-length orbit drags in the 3D viewer and were not metrically calibrated, so they should be read as nominal viewpoint indices rather than exact $45^\circ$ increments.
\end{{enumerate}}

\section{{Conclusion}}
\label{{sec:conclusion}}
We presented \textbf{{PA-SCAN v2}}, a visibility-aware and component-specific pose-conditioned CNN trained from scratch for real-time 3D vehicle component state recognition. Combining verified $100\%$-retention ROI geometry, well-conditioned unit-centered residual CBAM, zero-initialized FiLM, leak-free 3-way evaluation, and training-only counterfactual part-mask and visibility supervision, PA-SCAN reaches up to $98.12\%$ independent test accuracy (E6, single seed; $90.62\%$ exact match, $0.0190$ ECE) and $97.50 \pm 0.36\%$ for the full v2 model across three seeds---on par with a ResNet-18 that has $46\%$ more parameters---together with $85.61\%$ mask-supervised spatial energy-in-mask localization, and $799.6\times$ causal deletion faithfulness at $166$--$232\text{{ FPS}}$ within $48.5\text{{ MB}}$ VRAM.

\section*{{Data, Code Availability, and Ethics Statement}}
Source code, training and evaluation scripts, verified split manifests (\texttt{{T0}}, \texttt{{T1}}, \texttt{{T2}}), and experimental logs are available from the corresponding author upon reasonable request via email (\texttt{{{AUTHOR_EMAIL}}}). Rendered synthetic images are derived from a third-party interactive 3D web showcase solely for non-commercial academic experimentation and are not publicly redistributed. No external funding or competing financial interests apply.

\bibliographystyle{{plainnat}}
\bibliography{{references}}

\end{{document}}
"""


def rasterize_fig5():
    tmp_dir = Path(tempfile.mkdtemp(prefix="arxiv_fig5_"))
    try:
        svg_path = FIG_DIR / "fig5_polar_and_pareto.svg"
        png_path = FIG_DIR / "fig5_polar_and_pareto.png"
        cmd = [
            str(CHROME),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--force-device-scale-factor=2",
            "--window-size=980,296",
            f"--user-data-dir={tmp_dir / 'fig5'}",
            f"--screenshot={png_path}",
            svg_path.as_uri(),
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=30)
        print(f"Rasterized updated T0 Fig 5: {png_path} ({png_path.stat().st_size:,} bytes)", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_step(cmd: list[str], cwd: Path, label: str, allow_fail: bool = False):
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=180)
    if res.returncode != 0 and not allow_fail:
        tail = "\n".join((res.stdout + "\n" + res.stderr).splitlines()[-40:])
        print(f"[ERROR] {label}:\n{tail}", flush=True)
        raise RuntimeError(f"{label} failed")
    return res


def main():
    # 1. Regenerate Fig 5 SVG from real T0 Independent Test N=96 and rasterize to PNG
    subprocess.run([str(ROOT_DIR / ".venv" / "Scripts" / "python.exe"), str(PAPERS_DIR / "build_rich_figures.py")], check=True)
    rasterize_fig5()

    # 2. Assemble clean arXiv folder
    if ARXIV_DIR.exists():
        shutil.rmtree(ARXIV_DIR)
    (ARXIV_DIR / "figures").mkdir(parents=True)

    fig_names = [
        "thumb_input_crop.png",
        "fig2_dataset_roi_visual.png",
        "fig3_counterfactual_visibility.png",
        "fig2_roi_and_ablation.png",
        "fig5_polar_and_pareto.png",
        "fig3_visibility_selective.png",
        "fig6_robustness_ood_aug.png",
        "fig4_explainability_faithfulness.png",
        "fig8_gradcam_4angles.png",
    ]
    for name in fig_names:
        shutil.copy2(FIG_DIR / name, ARXIV_DIR / "figures" / name)

    (ARXIV_DIR / "references.bib").write_text(VERIFIED_BIB, encoding="utf-8")
    (ARXIV_DIR / "main.tex").write_text(build_arxiv_tex(), encoding="utf-8")

    # 3. Compile natively with MiKTeX pdflatex + bibtex
    flags = ["pdflatex", "--enable-installer", "-interaction=nonstopmode"]
    run_step(flags + ["main.tex"], ARXIV_DIR, "arxiv pass 1", allow_fail=True)
    run_step(["bibtex", "main"], ARXIV_DIR, "arxiv bibtex")
    run_step(flags + ["main.tex"], ARXIV_DIR, "arxiv pass 2", allow_fail=True)
    res = run_step(flags + ["main.tex"], ARXIV_DIR, "arxiv pass 3", allow_fail=True)

    pdf_path = ARXIV_DIR / "main.pdf"
    log_txt = (ARXIV_DIR / "main.log").read_text(encoding="utf-8", errors="ignore")
    undef = [ln for ln in log_txt.splitlines() if "Warning: Reference" in ln or "Warning: Citation" in ln]
    print(f"ARXIV PDF: {pdf_path} ({pdf_path.stat().st_size:,} bytes) | LaTeX exit={res.returncode} | undef_warnings={len(undef)}", flush=True)
    for w in undef:
        print("  WARN:", w, flush=True)

    # 4. Build CLEAN arXiv upload tarball (NO PDF, NO aux/log/blg — ONLY TeX + bbl + bib + figures!)
    tar_path = PAPERS_DIR / "submissions" / "paper1_arxiv_cscv_upload.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(ARXIV_DIR / "main.tex", arcname="main.tex")
        tf.add(ARXIV_DIR / "main.bbl", arcname="main.bbl")
        tf.add(ARXIV_DIR / "references.bib", arcname="references.bib")
        for name in fig_names:
            tf.add(ARXIV_DIR / "figures" / name, arcname=f"figures/{name}")
    print(f"ARXIV UPLOAD TARBALL: {tar_path} ({tar_path.stat().st_size:,} bytes)", flush=True)

    # 5. Remove temporary aux/log/out/blg from ARXIV_DIR (keep main.tex, main.bbl, references.bib, main.pdf, figures/)
    for ext in ("*.aux", "*.blg", "*.log", "*.out"):
        for f in ARXIV_DIR.glob(ext):
            f.unlink()


if __name__ == "__main__":
    main()
