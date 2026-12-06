"""
Builds a comprehensive, publication-grade LaTeX technical monograph (book)
explaining the complete research program (Paper 1, Paper 2, Paper 3) from A to Z:

  Output Directory: docs/papers/book/
  LaTeX Source:     docs/papers/book/monograf_riset_car_detection.tex
  Compiled PDF:     docs/papers/book/monograf_riset_car_detection.pdf

Strict Integrity Guarantees:
  1. Author: Afidz Ulinnuha (Independent Researcher, Indonesia)
     Email:  afidz.ulinnuha@omniateknologi.com
  2. ZERO GitHub URLs and ZERO internal source-code file paths; source code is
     explicitly marked available from the corresponding author via email upon
     reasonable request.
  3. 100% empirically verified numbers across Paper 1 (PA-SCAN v2), Paper 2
     (Specialist vs. Open-Weight VLMs), and Paper 3 (SyncTwin-Vision).
  4. Native LaTeX TikZ vector schematics (zero pastel AI-slop cards) + real
     300-DPI empirical plots and vehicle renders.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from build_arxiv_submission import TIKZ_P1_ARCH
from build_paper2_arxiv import TIKZ_P2_CASCADE
from build_paper3_arxiv import TIKZ_P3_SYSTEM

ROOT_DIR = Path(__file__).resolve().parents[2]
FIG_SRC = ROOT_DIR / "docs" / "figures" / "paper"
BOOK_DIR = ROOT_DIR / "docs" / "papers" / "book"
BOOK_FIG_DIR = BOOK_DIR / "figures"

BOOK_FIGURES = [
    "thumb_input_crop.png",
    "fig2_dataset_roi_visual.png",
    "fig3_counterfactual_visibility.png",
    "fig2_roi_and_ablation.png",
    "fig5_polar_and_pareto.png",
    "fig3_visibility_selective.png",
    "fig6_robustness_ood_aug.png",
    "fig4_explainability_faithfulness.png",
    "fig8_gradcam_4angles.png",
    "fig_p2_cross_paradigm_crossover.png",
    "fig_p2_hallucination_grounding.png",
    "fig_p2_cascade_frontier.png",
    "fig_p3_concurrency_scaling.png",
    "fig_p3_hysteresis_tradeoff.png",
    "fig_p3_adaptive_roi_recovery.png",
]

UNIFIED_BIB = r"""@inproceedings{adebayo2018sanity,
  author    = {Adebayo, Julius and Gilmer, Justin and Muelly, Michael and Goodfellow, Ian and Hardt, Moritz and Kim, Been},
  title     = {Sanity Checks for Saliency Maps},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {31},
  year      = {2018}
}

@article{beyer2024paligemma,
  author  = {Beyer, Lucas and Steiner, Andreas and Susano Pinto, Andr{\'e} and Kolesnikov, Alexander and Wang, Xiao and Salz, Daniel and Neumann, Maxim and Alabdulmohsin, Ibrahim and Tschannen, Michael and Bugliarello, Emanuele and others},
  title   = {{PaliGemma}: A Versatile {3B VLM} for Transfer},
  journal = {arXiv preprint arXiv:2407.07726},
  year    = {2024}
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

@article{chen2024frugalgpt,
  author  = {Chen, Lingjiao and Zaharia, Matei and Zou, James},
  title   = {{FrugalGPT}: How to Use Large Language Models While Reducing Cost and Improving Performance},
  journal = {Transactions on Machine Learning Research (TMLR)},
  year    = {2024}
}

@inproceedings{dettmers2023qlora,
  author    = {Dettmers, Tim and Pagnoni, Artidoro and Holtzman, Ari and Zettlemoyer, Luke},
  title     = {{QLoRA}: Efficient Finetuning of Quantized {LLMs}},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {36},
  pages     = {10088--10115},
  year      = {2023}
}

@inproceedings{geifman2017selective,
  author    = {Geifman, Yonatan and El-Yaniv, Ran},
  title     = {Selective Classification for Deep Neural Networks},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {30},
  year      = {2017}
}

@inproceedings{guo2017calibration,
  author    = {Guo, Chuan and Pleiss, Geoff and Sun, Yu and Weinberger, Kilian Q.},
  title     = {On Calibration of Modern Neural Networks},
  booktitle = {Proceedings of the International Conference on Machine Learning (ICML)},
  pages     = {1321--1330},
  year      = {2017}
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

@inproceedings{hu2018se,
  author    = {Hu, Jie and Shen, Li and Sun, Gang},
  title     = {Squeeze-and-Excitation Networks},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {7132--7141},
  year      = {2018}
}

@inproceedings{hu2022lora,
  author    = {Hu, Edward J. and Shen, Yelong and Wallis, Phillip and Allen-Zhu, Zeyuan and Li, Yuanzhi and Wang, Shean and Wang, Lu and Chen, Weizhu},
  title     = {{LoRA}: Low-Rank Adaptation of Large Language Models},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2022}
}

@inproceedings{kim2022synthetic,
  author    = {Kim, Tae Soo and Shim, Bohoon and Peven, Michael and Qiu, Weichao and Yuille, Alan L. and Hager, Gregory D.},
  title     = {Learning from Synthetic Vehicles},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV) Workshops},
  year      = {2022}
}

@inproceedings{liu2018coordconv,
  author    = {Liu, Rosanne and Lehman, Joel and Molino, Piero and Petroski Such, Felipe and Frank, Eric and Sergeev, Alex and Yosinski, Jason},
  title     = {An Intriguing Failing of Convolutional Neural Networks and the {CoordConv} Solution},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  volume    = {31},
  pages     = {9605--9616},
  year      = {2018}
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

@inproceedings{liu2024groundingdino,
  author    = {Liu, Shilong and Zeng, Zhaoyang and Ren, Tianhe and Li, Feng and Zhang, Hao and Yang, Jie and Jiang, Qing and Li, Chunyuan and Yang, Jianwei and Su, Hang and Zhu, Jun and Zhang, Lei},
  title     = {{Grounding DINO}: Marrying {DINO} with Grounded Pre-Training for Open-Set Object Detection},
  booktitle = {Proceedings of the European Conference on Computer Vision (ECCV)},
  pages     = {38--55},
  year      = {2024}
}

@article{marafioti2025smolvlm,
  author  = {Marafioti, Andr{\'e}s and Zohar, Orr and Farr{\'e}, Miquel and Noyan, Merve and Bakouch, Elie and Cuenca, Pedro and Zakka, Cyril and Ben Allal, Loubna and Lozhkov, Anton and Tazi, Nouamane and Srivastav, Vaibhav and Lochner, Joshua and Larcher, Hugo and Morlon, Mathieu and Tunstall, Lewis and von Werra, Leandro and Wolf, Thomas},
  title   = {{SmolVLM}: Redefining Small and Efficient Multimodal Models},
  journal = {arXiv preprint arXiv:2504.05299},
  year    = {2025}
}

@inproceedings{miao2021parsing,
  author    = {Miao, Hui and Lu, Feixiang and Liu, Zongdai and Zhang, Liangjun and Manocha, Dinesh and Zhou, Bin},
  title     = {Robust {2D/3D} Vehicle Parsing in Arbitrary Camera Views for {CVIS}},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year      = {2021}
}

@inproceedings{micikevicius2018mixed,
  author    = {Micikevicius, Paulius and Narang, Sharan and Alben, Jonah and Diamos, Gregory F. and Elsen, Erich and Garc{\'i}a, David and Ginsburg, Boris and Houston, Michael and Kuchaiev, Oleksii and Venkatesh, Ganesh and Wu, Hao},
  title     = {Mixed Precision Training},
  booktitle = {International Conference on Learning Representations (ICLR)},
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

@inproceedings{perez2018film,
  author    = {Perez, Ethan and Strub, Florian and de Vries, Harm and Dumoulin, Vincent and Courville, Aaron},
  title     = {{FiLM}: Visual Reasoning with a General Conditioning Layer},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {32},
  pages     = {3942--3951},
  year      = {2018}
}

@inproceedings{radford2021clip,
  author    = {Radford, Alec and Kim, Jong Wook and Hallacy, Chris and Ramesh, Aditya and Goh, Gabriel and Agarwal, Sandhini and Sastry, Girish and Askell, Amanda and Mishkin, Pamela and Clark, Jack and Krueger, Gretchen and Sutskever, Ilya},
  title     = {Learning Transferable Visual Models From Natural Language Supervision},
  booktitle = {Proceedings of the International Conference on Machine Learning (ICML)},
  volume    = {139},
  pages     = {8748--8763},
  year      = {2021}
}

@inproceedings{reddy2018carfusion,
  author    = {Reddy, N. Dinesh and Vo, Minh and Narasimhan, Srinivasa G.},
  title     = {{CarFusion}: Combining Point Tracking and Part Detection for Dynamic {3D} Reconstruction of Vehicles},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {1906--1915},
  year      = {2018}
}

@inproceedings{selvaraju2017gradcam,
  author    = {Selvaraju, Ramprasaath R. and Cogswell, Michael and Das, Abhishek and Vedantam, Ramakrishna and Parikh, Devi and Batra, Dhruv},
  title     = {{Grad-CAM}: Visual Explanations from Deep Networks via Gradient-Based Localization},
  booktitle = {Proceedings of the IEEE International Conference on Computer Vision (ICCV)},
  pages     = {618--626},
  year      = {2017}
}

@inproceedings{tobin2017domain,
  author    = {Tobin, Josh and Fong, Rachel and Ray, Alex and Schneider, Jonas and Zaremba, Wojciech and Abbeel, Pieter},
  title     = {Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World},
  booktitle = {Proceedings of the IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  pages     = {23--30},
  year      = {2017}
}

@article{wang2022mobility,
  author  = {Wang, Ziran and Gupta, Rohit and Han, Kyungtae and Wang, Haoxin and Ganlath, Akila and Ammar, Nejib and Tiwari, Prashant},
  title   = {Mobility Digital Twin: Concept, Architecture, Case Study, and Future Challenges},
  journal = {IEEE Internet of Things Journal},
  volume  = {9},
  number  = {18},
  pages   = {17452--17467},
  year    = {2022}
}

@inproceedings{woo2018cbam,
  author    = {Woo, Sanghyun and Park, Jongchan and Lee, Joon-Young and Kweon, In So},
  title     = {{CBAM}: Convolutional Block Attention Module},
  booktitle = {Proceedings of the European Conference on Computer Vision (ECCV)},
  pages     = {3--19},
  year      = {2018}
}

@inproceedings{yang2015compcars,
  author    = {Yang, Linjie and Luo, Ping and Loy, Chen Change and Tang, Xiaoou},
  title     = {A Large-Scale Car Dataset for Fine-Grained Categorization and Verification},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {3973--3981},
  year      = {2015}
}
"""

TIKZ_PROGRAM_ROADMAP = r"""
\resizebox{\textwidth}{!}{%
\begin{tikzpicture}[
  font=\footnotesize,
  >=Latex,
  line cap=round,
  line join=round,
  arrow/.style={->, draw=ink, line width=0.85pt},
  darrow/.style={->, draw=navy, line width=0.75pt, densely dashed},
  base/.style={draw=ink, line width=0.85pt, fill=slatebg, align=center, inner sep=6pt, execute at begin node={\hyphenpenalty=10000\exhyphenpenalty=10000}},
  pbox/.style={draw=navy, line width=0.85pt, fill=navybg, align=center, inner sep=6pt, execute at begin node={\hyphenpenalty=10000\exhyphenpenalty=10000}},
  fbox/.style={draw=crim, line width=0.8pt, densely dashed, fill=crimbg, align=center, inner sep=6pt, execute at begin node={\hyphenpenalty=10000\exhyphenpenalty=10000}},
  lbl/.style={font=\scriptsize, text=ink!80, align=center}
]
% --- Foundation Layer (Bottom) ---
\node[base, text width=18.2cm, minimum height=1.25cm] (data) at (9.3, 0.0)
  {\textbf{Fondasi Data \& Integritas Ilmiah Bersama (Zero-Leakage Protocol)}\\[3pt]
   {\scriptsize Hiperkubus 3D $2^5{=}32$ Status $\times$ $3$ Elevasi $\times$ $8$ Azimut ($768$ raw / $6.144$ total) $\;\cdot\;$ ROI \texttt{full\_vehicle} ($100\%$ Retensi) $\;\cdot\;$ Split Disjoint \textbf{T0/T1/T2/T6} $\;\cdot\;$ Ambang Beku Validasi $\tau^*$}};

% --- Three ArXiv Papers (Middle Tier — generous vertical & horizontal spacing) ---
\node[pbox, text width=5.40cm, minimum height=3.65cm] (p1) at (2.8, 4.15)
  {\textbf{Paper 1 (\texttt{cs.CV})}\\\textbf{Multi-Scale PA-SCAN v2}\\[4pt]
   {\scriptsize \emph{Arsitektur \& Optimasi Algoritma}}\\[4pt]
   {\scriptsize $\bullet$ Unit-Centered CBAM ($16\times$ var fix)}\\
   {\scriptsize $\bullet$ Zero-Init Pose FiLM ($\mathbf{J}_{0}=\mathbf{I}$)}\\
   {\scriptsize $\bullet$ Part Attention + Mask Counterfactual}\\
   {\scriptsize $\bullet$ \textbf{98.12\% Acc} $\;\cdot\;$ \textbf{85.61\%} Mask Energy}\\
   {\scriptsize $\bullet$ \textbf{799.6$\times$} Causal Ratio $\;\cdot\;$ 6.01\,ms}};

\node[pbox, text width=5.40cm, minimum height=3.65cm] (p2) at (9.3, 4.15)
  {\textbf{Paper 2 (\texttt{cs.CV / cs.AI})}\\\textbf{Specialist vs.\ Open-Weight VLM}\\[4pt]
   {\scriptsize \emph{Studi Empiris Lintas-Paradigma}}\\[4pt]
   {\scriptsize $\bullet$ PA-SCAN v2 vs.\ CLIP vs.\ SmolVLM}\\
   {\scriptsize $\bullet$ Audit Grounding DINO (4.41\% mIoU)}\\
   {\scriptsize $\bullet$ Diagnostik FVR, CFR ($SO(2)$), FOHR}\\
   {\scriptsize $\bullet$ \textbf{Crossover}: CLIP $+19.7\%$ T1, $+16.1\%$ T2}\\
   {\scriptsize $\bullet$ Cascade $\alpha{=}0.10 \to$ \textbf{97.50\%} T0 Acc}};

\node[pbox, text width=5.40cm, minimum height=3.65cm] (p3) at (15.8, 4.15)
  {\textbf{Paper 3 (\texttt{cs.CV / cs.DC})}\\\textbf{SyncTwin-Vision}\\[4pt]
   {\scriptsize \emph{Rekayasa Sistem Real-Time}}\\[4pt]
   {\scriptsize $\bullet$ Chrome MV3 + \texttt{SessionStateStore}}\\
   {\scriptsize $\bullet$ Histeresis ($\Delta{=}0.16$): \textbf{3.85--4.28$\times$} cut}\\
   {\scriptsize $\bullet$ Stream-Calibrated Adaptive ROI}\\
   {\scriptsize $\bullet$ Pemulihan Drift: \textbf{0.959--0.973 F1}}\\
   {\scriptsize $\bullet$ \textbf{71.4 FPS} (1-str) / \textbf{93.1 FPS} (4-str)}};

% --- Future Horizon (Top) ---
\node[fbox, text width=18.2cm, minimum height=1.15cm] (t3) at (9.3, 8.15)
  {\textbf{Horizon Riset Lanjutan --- Protokol T3 (Belum Diklaim pada Ketiga Paper Ini)}\\[3pt]
   {\scriptsize Generalisasi Multi-Mesh Kendaraan (Sedan, Hatchback, MPV) $\;\cdot\;$ Validasi Video Dunia Nyata (Sim-to-Real) $\;\cdot\;$ VLM 3B--7B QLoRA Multi-GPU}};

% --- Clean Anchor-Based Orthogonal Arrows (ZERO box crossings!) ---
\draw[arrow] (p1.south |- data.north) -- (p1.south);
\draw[arrow] (p2.south |- data.north) -- (p2.south);
\draw[arrow] (p3.south |- data.north) -- (p3.south);

\draw[darrow] (p1.east) -- (p2.west) node[midway, above, font=\tiny, text=navy] {Tier 1};
\draw[darrow] (p2.east) -- (p3.west) node[midway, above, font=\tiny, text=navy] {Deploy};

\draw[darrow] (p1.north) -- (p1.north |- t3.south);
\draw[darrow] (p2.north) -- (p2.north |- t3.south);
\draw[darrow] (p3.north) -- (p3.north |- t3.south);
\end{tikzpicture}%
}
"""


def build_book_tex() -> str:
    tex = r"""\documentclass[11pt,a4paper,oneside]{book}

% --- Encoding, Fonts & Clean Academic Layout ---
\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage[top=2.4cm,bottom=2.5cm,left=2.6cm,right=2.4cm]{geometry}
\linespread{1.15}

% --- Math, Tables, Lists, Graphics ---
\usepackage{amsmath,amssymb,amsthm}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{tabularx}
\usepackage{longtable}
\usepackage{array}
\usepackage{enumitem}
\usepackage{xcolor}
\usepackage{tcolorbox}
\usepackage{titlesec}
\usepackage{fancyhdr}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,positioning,shapes.geometric,calc,fit}
\usepackage[numbers,sort&compress]{natbib}
\usepackage[colorlinks=true,linkcolor=navy,citecolor=navy,urlcolor=navy,bookmarks=true,bookmarksopen=true]{hyperref}

% --- Refined Academic Color Palette (Zero Pastel Slop) ---
\definecolor{ink}{HTML}{1B2430}
\definecolor{navy}{HTML}{1D4E89}
\definecolor{navybg}{HTML}{F2F6FA}
\definecolor{slatebg}{HTML}{F7F8FA}
\definecolor{crim}{HTML}{9B2226}
\definecolor{crimbg}{HTML}{FCF2F2}
\definecolor{rulegray}{HTML}{CBD5E1}

% --- Bahasa Indonesia Structural Labels ---
\renewcommand{\contentsname}{Daftar Isi}
\renewcommand{\listfigurename}{Daftar Gambar}
\renewcommand{\listtablename}{Daftar Tabel}
\renewcommand{\chaptername}{Bab}
\renewcommand{\figurename}{Gambar}
\renewcommand{\tablename}{Tabel}
\renewcommand{\bibname}{Daftar Pustaka}
\renewcommand{\appendixname}{Lampiran}

% --- Clean Chapter & Section Typography (Springer/MIT Press Inspired) ---
\makeatletter
\titleformat{\chapter}[display]
  {\normalfont\color{ink}}
  {\filright\large\bfseries\color{navy}\MakeUppercase{\@chapapp}\ \thechapter}
  {4pt}
  {\Huge\bfseries\color{ink}\filright}
  [\vspace{6pt}{\color{navy}\titlerule[1.2pt]}]
\makeatother
\titlespacing*{\chapter}{0pt}{-12pt}{22pt}

\titleformat{\section}
  {\normalfont\Large\bfseries\color{ink}}
  {\color{navy}\thesection}{0.75em}{}
\titleformat{\subsection}
  {\normalfont\large\bfseries\color{ink!90}}
  {\color{navy!85}\thesubsection}{0.65em}{}

% --- Running Headers & Footers (Clean, Zero Overlap) ---
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\footnotesize\color{ink!75}\nouppercase{\leftmark}}
\fancyhead[R]{\footnotesize\color{navy}\bfseries PA-SCAN \& SyncTwin-Vision}
\fancyfoot[C]{\small\color{ink!75}\thepage}
\renewcommand{\headrulewidth}{0.4pt}
\renewcommand{\footrulewidth}{0pt}
\fancypagestyle{plain}{%
  \fancyhf{}
  \fancyfoot[C]{\small\color{ink!75}\thepage}
  \renewcommand{\headrulewidth}{0pt}
}

% --- Clean Academic Callout Boxes ---
\newtcolorbox{intisari}[1][Intisari Bab]{
  colback=navybg,
  colframe=navy,
  boxrule=0.7pt,
  arc=1.5pt,
  left=8pt,right=8pt,top=6pt,bottom=6pt,
  fonttitle=\bfseries\small\color{white},
  title={#1}
}

\newtcolorbox{integritas}[1][Catatan Integritas \& Batasan Jujur]{
  colback=crimbg,
  colframe=crim,
  boxrule=0.7pt,
  arc=1.5pt,
  left=8pt,right=8pt,top=6pt,bottom=6pt,
  fonttitle=\bfseries\small\color{white},
  title={#1}
}

\newtcolorbox{catatan}[1][Poin Kunci Teknis]{
  colback=slatebg,
  colframe=ink!65,
  boxrule=0.6pt,
  arc=1.5pt,
  left=8pt,right=8pt,top=6pt,bottom=6pt,
  fonttitle=\bfseries\small\color{white},
  title={#1}
}

\newtheorem{proposition}{Proposisi}[chapter]

\begin{document}

% =============================================================================
% HALAMAN JUDUL (TITLE PAGE)
% =============================================================================
\frontmatter
\begin{titlepage}
\thispagestyle{empty}
\noindent{\color{navy}\rule{\textwidth}{2.2pt}}\\[0.45cm]
\noindent{\small\bfseries\color{navy}\MakeUppercase{Monograf Teknis \& Panduan Komprehensif A--Z Program Riset}}\\[0.75cm]

{\raggedright\hyphenpenalty=10000\exhyphenpenalty=10000\Huge\bfseries\color{ink} Pengenalan Status Komponen Kendaraan 3D Berbasis Visi Komputer dan Sinkronisasi Digital Twin\par}
\vspace{0.45cm}
{\raggedright\Large\color{ink!85} Penjelasan Lengkap dari A sampai Z atas Ruang Lingkup, Formulasi Matematis, Arsitektur \textbf{PA-SCAN v2}, Studi Lintas-Paradigma \textbf{VLM}, dan Rekayasa Sistem Real-Time \textbf{SyncTwin-Vision}\par}
\vspace{0.65cm}
\noindent{\color{rulegray}\rule{\textwidth}{0.8pt}}

\vspace{0.85cm}
\begin{center}
\begin{tikzpicture}[scale=1.0]
  \node[inner sep=0pt, draw=ink, line width=1pt] (car) at (0,0)
    {\includegraphics[width=3.5cm,height=3.5cm]{figures/thumb_input_crop.png}};
  \node[right=0.9cm of car, align=left, text width=8.8cm, font=\small, text=ink!90] {
    \textbf{Tiga Naskah Utama arXiv yang Dibedah:}\\[6pt]
    \textbf{Paper 1 (\texttt{cs.CV}):} \emph{PA-SCAN: Visibility-Aware and Component-Specific Pose-Conditioned Learning for Robust Vehicle State Recognition}\\[5pt]
    \textbf{Paper 2 (\texttt{cs.CV / cs.AI}):} \emph{Small Specialists vs.\ Open-Weight Vision-Language Models Under Self-Occlusion and Viewpoint Shift}\\[5pt]
    \textbf{Paper 3 (\texttt{cs.CV / cs.DC}):} \emph{SyncTwin-Vision: Real-Time Visual-to-Digital-Twin Synchronization with Dual-Threshold Temporal Hysteresis and Stream-Calibrated Adaptive ROI Framing}
  };
\end{tikzpicture}
\end{center}

\vfill
\begin{flushleft}
{\large\bfseries\color{ink} Afidz Ulinnuha}\\
{\normalsize Independent Researcher, Indonesia}\\
{\normalsize Korespondensi \& Permintaan Source Code: \texttt{afidz.ulinnuha@omniateknologi.com}}\\[0.4cm]
{\small\color{ink!70} Edisi Lengkap Terverifikasi --- Desember 2026\\
Seluruh angka eksperimen, kurva, persamaan matematis, dan visualisasi dalam buku ini bersumber langsung dari pengujian empiris yang dapat direproduksi tanpa angka rekaan.}
\end{flushleft}
\vspace{0.15cm}
\noindent{\color{navy}\rule{\textwidth}{2.2pt}}
\end{titlepage}

% =============================================================================
% HALAMAN KETERANGAN & KATA PENGANTAR
% =============================================================================
\chapter*{Keterangan Edisi \& Ketersediaan Artefak}
\thispagestyle{plain}
\noindent\textbf{Judul Monograf:} Pengenalan Status Komponen Kendaraan 3D Berbasis Visi Komputer dan Sinkronisasi Digital Twin: Penjelasan Lengkap dari A sampai Z Program Riset PA-SCAN, Studi VLM, dan SyncTwin-Vision.\\[4pt]
\textbf{Penulis:} Afidz Ulinnuha (Independent Researcher, Indonesia).\\[4pt]
\textbf{Email Korespondensi:} \texttt{afidz.ulinnuha@omniateknologi.com}.\\[8pt]
\textbf{Kebijakan Ketersediaan Source Code:} Source code, skrip pelatihan dan evaluasi, manifes pemisahan dataset terverifikasi (\texttt{T0}, \texttt{T1}, \texttt{T2}, \texttt{T6}), serta log eksperimen mentah \textbf{tidak} dipublikasikan secara terbuka dalam dokumen ini; seluruh artefak riset dapat diminta langsung kepada penulis korespondensi melalui email \texttt{afidz.ulinnuha@omniateknologi.com} untuk keperluan peninjauan akademis atau kolaborasi riset non-komersial.\\[8pt]
\textbf{Pernyataan Integritas Ilmiah:} Seluruh metrik akurasi, F1, ECE, Brier Score, latensi GPU/CPU, penggunaan VRAM, laju halusinasi VLM, mIoU \emph{grounding}, laju kedipan temporal (\emph{Spurious State-Flip Rate}), serta pemulihan pergeseran kamera pada buku ini merupakan hasil pengukuran nyata di perangkat keras NVIDIA GeForce RTX 3050 Laptop GPU ($4\text{ GB}$ VRAM) dan CPU host dengan protokol pemisahan data bebas kebocoran (\emph{zero data leakage}).

\chapter*{Kata Pengantar}
\addcontentsline{toc}{chapter}{Kata Pengantar}
Buku monograf teknis ini disusun sebagai panduan rujukan menyeluruh dari \textbf{A sampai Z} untuk menjelaskan secara utuh isi, ruang lingkup ilmiah, dasar matematis, desain eksperimen, hasil empiris, batasan jujur, hingga strategi publikasi dari tiga makalah riset arXiv yang lahir dari satu program penelitian terpadu mengenai \textbf{pengenalan status komponen eksterior kendaraan 3D secara real-time} dan \textbf{sinkronisasi ke Digital Twin 3D}.

Sering kali ketika sebuah program riset berkembang mencakup arsitektur \emph{deep learning}, evaluasi \emph{Vision-Language Model} (VLM), dan rekayasa sistem \emph{real-time streaming}, pembaca maupun penulis sendiri memerlukan sebuah peta lengkap yang menjawab empat pertanyaan inti:
\begin{enumerate}
    \item \textbf{Apa sebenarnya ruang lingkup riset ini?} Bagian mana yang berupa \emph{algorithmic refinement}, bagian mana yang berupa \emph{optimization}, bagian mana yang berupa \emph{controlled empirical study}, dan bagian mana yang berupa \emph{real-time systems engineering}?
    \item \textbf{Bagaimana seluruh rumus matematis bekerja dari awal sampai akhir?} Mengapa arsitektur CNN standar runtuh, bagaimana \emph{Unit-Centered CBAM} dan \emph{Zero-Initialized FiLM} menstabilkan pelatihan, bagaimana \emph{counterfactual part mask} diekstraksi, bagaimana halusinasi kiralitas VLM diukur, dan bagaimana histeresis temporal menekan kedipan status secara eksponensial?
    \item \textbf{Apa arti setiap tabel dan grafik hasil eksperimen?} Mengapa model spesialis $7{,}64\text{M}$ mengalahkan VLM $508\text{M}$ pada sudut terkalibrasi, namun justru kalah dari representasi CLIP pada sudut kamera yang benar-benar belum pernah dilihat?
    \item \textbf{Apa yang boleh dan tidak boleh diklaim di hadapan reviewer?} Di mana batas domain dataset 3D SUV tunggal saat ini, dan apa agenda riset lanjutan pada Protokol \textbf{T3}?
\end{enumerate}

Dengan menggabungkan narasi berbahasa Indonesia yang terstruktur, derivasi matematis lengkap, diagram skematik vektor native \LaTeX{} \texttt{TikZ}, gambar hasil eksperimen nyata, serta glosarium istilah A--Z, buku ini dirancang agar dapat dipakai baik sebagai dokumen pemahaman internal, bahan presentasi seminar/sidang, maupun referensi cepat saat menanggapi komentar \emph{reviewer} publikasi internasional.

\vspace{0.8cm}
\noindent\textit{Indonesia, Desember 2026}\\
\textbf{Afidz Ulinnuha}

\tableofcontents
\listoffigures
\listoftables

% =============================================================================
% DAFTAR NOTASI MATEMATIS
% =============================================================================
\chapter*{Daftar Notasi Matematis Utama}
\addcontentsline{toc}{chapter}{Daftar Notasi Matematis Utama}

\begin{longtable}{>{\bfseries}p{3.2cm} p{11.5cm}}
\toprule
Simbol & Arti dan Makna Matematis \\
\midrule
\endfirsthead
\toprule
Simbol & Arti dan Makna Matematis \\
\midrule
\endhead
\bottomrule
\endfoot
$\mathbf{y} \in \{0,1\}^5$ & Vektor label biner 5 komponen kendaraan: $(y_{\text{FL}}, y_{\text{FR}}, y_{\text{RL}}, y_{\text{RR}}, y_{\text{hood}})$, membentuk hiperkubus $2^5 = 32$ status. \\
$\theta \in SO(2)$ & Sudut azimut kamera orbital $360^\circ$, disampel pada $\{0^\circ, 45^\circ, \dots, 315^\circ\}$. \\
$\phi \in \Phi$ & Elevasi kamera 3 tingkat: $\{\texttt{mid}\,(15^\circ), \texttt{high}\,(45^\circ), \texttt{top}\,(90^\circ)\}$. \\
$\Omega_{\text{ROI}}$ & Kotak potong ternormalisasi $[x_1, y_1, x_2, y_2] \subset [0,1]^2$; untuk \texttt{full\_vehicle}: $(0.24, 0.08, 0.76, 0.92)$. \\
$G_{\text{ROI}}, R_{\text{fg}}$ & Faktor kepadatan piksel ROI ($2.29\times$) dan persentase retensi piksel objek ($100.00\%$). \\
$\mathbf{X}_0 \in \mathbb{R}^{5\times 224\times 224}$ & Tensor masukan 5-kanal CoordConv: penggabungan RGB hasil crop dengan kisi koordinat $(X,Y) \in [-1,1]^2$. \\
$\mathbf{F}_4, \tilde{\mathbf{F}}_5, \mathbf{F}_{\text{ms}}$ & Peta fitur Stage-4 ($256\times 14\times 14$), Stage-5 pasca Unit-Centered CBAM ($512\times 7\times 7$), dan fitur fusi multi-skala ($64\times 14\times 14$). \\
$\mathbf{p}_{\text{pose}} \in \mathbb{R}^{11}$ & Vektor probabilitas pose terlepas gradien ($\mathrm{sg}(\cdot)$): 8 kelas azimut + 3 kelas elevasi. \\
$\boldsymbol{\gamma}, \boldsymbol{\beta}$ & Parameter modulasi afinitas \emph{Zero-Initialized FiLM} sehingga $\partial \tilde{\mathbf{s}} / \partial \mathbf{s}|_{t=0} = \mathbf{I}$. \\
$A_k, M_k \in [0,1]^{14\times 14}$ & Peta atensi spasial terprediksi ($A_k$) dan masker perbedaan \emph{counterfactual} ground-truth ($M_k$) untuk komponen $k$. \\
$v_k, \hat{v}_k \in [0,1]$ & Rasio visibilitas fisik ground-truth ($v_k$) dan visibilitas terprediksi ($\hat{v}_k$) komponen $k$. \\
$p_k, \tau_k^*, c_k$ & Probabilitas terbuka $P(\text{OPEN})$, ambang keputusan terbekukan di validasi ($\tau_k^*$), dan \emph{predicted-class confidence} $c_k \in [0.5, 1.0]$. \\
$E_{\text{mask}}, \rho_{\text{causal}}$ & Persentase energi atensi di dalam masker komponen ($85.61\%$) dan rasio penurunan probabilitas kausal penghapusan foreground/background ($799.6\times$). \\
$\text{FVR}, \text{CFR}, \text{FOHR}$ & \emph{Format Violation Rate}, \emph{$SO(2)$ Chirality Flip Rate}, dan \emph{False-Open Hallucination Rate} pada studi VLM (Paper 2). \\
$\alpha \in [0,1]$ & Fraksi frame yang dieskalasi dari model spesialis ke tier fondasi dalam \emph{Visibility-Gated Hybrid Cascade}. \\
$\Delta, W, \tau_{\text{open}}, \tau_{\text{close}}$ & Lebar pita mati (\emph{deadband}) histeresis ($\Delta = 0.16$), panjang buffer rata-rata berjalan ($W=3$), serta ambang buka/tutup pada SyncTwin-Vision (Paper 3). \\
$\text{SFR}, \text{TEM}$ & \emph{Spurious State-Flip Rate} (kedipan palsu per menit) dan \emph{Temporal Exact Match} pada stream orbital kontinu $360^\circ$. \\
$(\widehat{\Delta x}, \widehat{\Delta y}, \hat{s})$ & Estimasi pergeseran translasi dan skala kamera tanpa label melalui \emph{Stream-Calibrated Adaptive ROI}. \\
\end{longtable}

% =============================================================================
% BAGIAN UTAMA BUKU
% =============================================================================
\mainmatter

% =============================================================================
% BAB 1: PETA BESAR & RUANG LINGKUP RISET
% =============================================================================
\chapter[Peta Besar \& Ruang Lingkup]{Peta Besar dan Ruang Lingkup Program Riset}
\label{ch:scope}

\begin{intisari}[Intisari Bab 1]
Bab ini menjawab pertanyaan paling mendasar tentang identitas ilmiah penelitian Anda: \textbf{apa sebenarnya yang sedang diteliti, jenis kontribusi apa yang dihasilkan, mengapa proyek dipecah menjadi tiga makalah arXiv yang saling melengkapi, serta batasan klaim apa yang dijaga secara ketat agar lolos tinjauan ilmiah internasional.}
\end{intisari}

\section{Latar Belakang Masalah: Mengapa Status Pintu Kendaraan 3D Tidak Sesederhana Klasifikasi Gambar Biasa?}
Dalam ekosistem \emph{Intelligent Transportation Systems} (ITS), \emph{Mobility Digital Twins} \cite{wang2022mobility}, inspeksi kualitas otomotif otomatis, dan sistem peringatan keselamatan \emph{Door Opening Warning} (DOW) untuk mencegah kecelakaan \emph{dooring} terhadap pesepeda, sistem visi komputer dituntut mengetahui secara presisi dan \emph{real-time} status buka/tutup lima komponen artikulasi eksterior kendaraan:
\begin{enumerate}[nosep]
    \item \texttt{front\_left\_door} (\textbf{FL}) --- pintu depan kiri,
    \item \texttt{front\_right\_door} (\textbf{FR}) --- pintu depan kanan,
    \item \texttt{rear\_left\_door} (\textbf{RL}) --- pintu belakang kiri,
    \item \texttt{rear\_right\_door} (\textbf{RR}) --- pintu belakang kanan, dan
    \item \texttt{hood} --- kap mesin depan.
\end{enumerate}

Sekilas tugas ini tampak seperti klasifikasi biner multi-label sederhana. Namun ketika kamera mengorbit $360^\circ$ mengelilingi kendaraan pada berbagai sudut elevasi (\texttt{mid}, \texttt{high}, \texttt{top}), muncul empat kesulitan matematis dan rekayasa yang saling terkait:
\begin{itemize}
    \item \textbf{Hiperkubus Status Kombinatorial ($2^5 = 32$):} Kelima komponen dapat terbuka atau tertutup secara bebas satu sama lain. Model harus memutuskan setiap bit secara independen tanpa menghafal korelasi palsu antar-pintu.
    \item \textbf{Keruntuhan Spasial akibat \emph{Global Average Pooling} (GAP):} CNN klasik merata-ratakan peta fitur menjadi vektor $1\times 1$ \cite{he2016resnet,liu2018coordconv}. Operasi ini menghapus informasi koordinat $(u,v)$, sehingga model tidak dapat membedakan pintu kiri vs.\ kanan maupun depan vs.\ belakang saat kendaraan berputar di ruang $SO(2)$.
    \item \textbf{Oklusi-Diri Skala Mikro (\emph{Micro-Scale Self-Occlusion}):} Saat kamera memandang kendaraan dari sisi kiri, pintu sisi kanan (\texttt{FR}, \texttt{RR}) terhalang oleh bodi mobil sendiri dan rata-rata hanya mengubah \textbf{0,91\%--1,15\%} piksel gambar.
    \item \textbf{Kesenjangan Evaluasi Statis vs.\ Streaming Real-Time:} Model yang mencetak $>97\%$ akurasi pada foto statis sering berkedip liar ($>240$ kedipan/menit) ketika dijalankan pada video berputar $360^\circ$, dan langsung jatuh ke $0{,}26$--$0{,}55$ F1 jika posisi kamera bergeser sedikit saja.
\end{itemize}

\section{Taksonomi Ruang Lingkup Riset: Algoritma Baru, Penyempurnaan, Optimasi, atau Sistem?}
Untuk menjaga kejujuran akademis dan posisi ilmiah yang tepat di hadapan \emph{reviewer}, ruang lingkup program riset ini \textbf{bukan} klaim satu teori matematika murni tunggal yang terpisah dari kenyataan, melainkan gabungan terpadu dari \textbf{empat pilar riset terukur}:

\begin{table}[htbp]
\centering
\caption{Pemetaan jujur ruang lingkup ilmiah program riset berdasarkan jenis kontribusi.}
\label{tab:scope_taxonomy}
\renewcommand{\arraystretch}{1.18}
\begin{tabularx}{\textwidth}{>{\bfseries}p{3.4cm} p{5.4cm} X}
\toprule
Pilar Kontribusi & Apa yang Dilakukan Secara Nyata & Penempatan di Tiga Paper \\
\midrule
1. Penyempurnaan Algoritma \& Arsitektur Kustom &
Merancang arsitektur \textbf{Multi-Scale PA-SCAN v2} dari nol (\emph{from scratch}) dengan \emph{Unit-Centered CBAM} (memperbaiki atenuasi varians $16\times$), \emph{Zero-Init Pose FiLM} (Jacobian identitas Epoch-0), \emph{Component-Specific Spatial Attention}, dan supervisi \emph{counterfactual mask} khusus saat training. &
Inti utama \textbf{Paper 1} (\texttt{cs.CV}). \\
\midrule
2. Optimasi Geometri, Komputasi \& Pelatihan &
Audit ROI klasik (\texttt{full\_vehicle} 100\% retensi, $+5{,}21\%$ Exact Match), reduksi komputasi $3{,}84\times$ via \emph{strided residual downsampling} ($0{,}875$ GMACs), kalibrasi probabilitas (ECE $0{,}0190$), dan penekanan varians multi-seed $3{,}0\times$. &
Inti \textbf{Paper 1} \& fondasi efisiensi di \textbf{Paper 2--3}. \\
\midrule
3. Studi Empiris Terkontrol Lintas-Paradigma &
Membandingkan secara adil dan bebas bocor 4 paradigma visi modern (CNN Spesialis vs.\ CLIP ViT-B/32 vs.\ SmolVLM-500M LoRA vs.\ Grounding DINO), merumuskan diagnostik FVR/CFR/FOHR/mIoU, dan membuktikan \emph{Specialist--Foundation Crossover}. &
Inti utama \textbf{Paper 2} (\texttt{cs.CV / cs.AI}). \\
\midrule
4. Rekayasa Sistem Real-Time \& Kontrol Temporal &
Membangun sistem sinkronisasi \emph{end-to-end} (\textbf{SyncTwin-Vision}): isolasi sesi multi-klien ($0{,}00\%$ kontaminasi), \emph{Dual-Threshold \& Visibility-Aware Hysteresis} ($3{,}85\times$--$4{,}28\times$ reduksi flicker), dan \emph{Stream-Calibrated Adaptive ROI} tanpa label ($+0{,}42$ hingga $+0{,}71$ F1). &
Inti utama \textbf{Paper 3} (\texttt{cs.CV / cs.DC}). \\
\bottomrule
\end{tabularx}
\end{table}

\begin{catatan}[Mengapa Tidak Mengklaim ``Dataset Sintetis Baru''?]
Penggunaan dataset kendaraan 3D sintetis sudah mapan dalam literatur sebelumnya seperti SAVED \cite{kim2022synthetic}, UDA-Part \cite{liu2022partseg}, dan CVIS \cite{miao2021parsing}. Oleh karena itu, ketiga paper Anda \textbf{secara sadar tidak mengklaim} pembuatan gambar 3D sebagai kebaruan utama, melainkan memanfaatkan struktur hiperkubus lengkap $2^5 = 32$ untuk mengekstraksi \emph{counterfactual part masks} eksak, menyusun split bebas kebocoran, dan mengaudit arsitektur serta sistem secara kuantitatif.
\end{catatan}

\section{Arsitektur Program Tiga Paper arXiv}
Daripada menjejalkan seluruh topik ke dalam satu naskah yang terlalu padat dan kehilangan fokus, riset dipartisi secara organik menjadi tiga paper mandiri dengan pertanyaan penelitian, hipotesis, metrik, dan audiens yang berbeda (Gambar~\ref{fig:program_roadmap}):
\begin{itemize}
    \item \textbf{Paper 1 (\texttt{cs.CV}):} Berfokus pada \emph{bagaimana merancang dan melatih CNN kecil dari nol agar paham lokasi komponen, tahan oklusi-diri, terkalibrasi baik, dan dapat dijelaskan secara kausal}.
    \item \textbf{Paper 2 (\texttt{cs.CV / cs.AI}):} Berfokus pada \emph{bagaimana perbandingan empiris jujur antara spesialis kecil (7,64M) melawan model fondasi multimodal/VLM (151M--508M), di mana titik silang keunggulannya, dan bagaimana merancang cascade hibrida}.
    \item \textbf{Paper 3 (\texttt{cs.CV / cs.DC}):} Berfokus pada \emph{bagaimana mengoperasikan model visi secara real-time di pipeline browser-ke-GPU multi-klien tanpa flicker, tanpa kebocoran antar-sesi, dan tahan terhadap pergeseran posisi/zoom kamera}.
\end{itemize}

\begin{figure}[htbp]
\centering
@@TIKZ_PROGRAM_ROADMAP@@
\caption{Peta jalan terpadu program riset yang menghubungkan fondasi data bebas kebocoran, tiga paper arXiv yang saling melengkapi (Paper 1, Paper 2, Paper 3), serta horizon riset lanjutan pada Protokol \textbf{T3}.}
\label{fig:program_roadmap}
\end{figure}

% =============================================================================
% BAB 2: GEOMETRI 3D, DATASET HIPERKUBUS, DAN INTEGRITAS DATA
% =============================================================================
\chapter[Geometri 3D \& Integritas Data]{Geometri 3D, Dataset Hiperkubus, dan Protokol Integritas Data}
\label{ch:data}

\begin{intisari}[Intisari Bab 2]
Seluruh hasil eksperimen di ketiga paper berdiri di atas satu fondasi data yang diaudit ketat. Bab ini menjelaskan geometri proyeksi kamera 3D, pembuktian matematis kegagalan \emph{Global Average Pooling}, audit pemotongan ROI klasik vs.\ \texttt{full\_vehicle}, serta enam aturan kontrol integritas ilmiah agar tidak ada bias maupun kebocoran data.
\end{intisari}

\section{Formulasi Proyeksi Pinhole dan Keruntuhan Global Average Pooling}
Misalkan sebuah kendaraan 3D memiliki vektor status biner $\mathbf{y} = (y_1, \dots, y_5) \in \{0,1\}^5$. Di bawah model kamera \emph{pinhole} dengan matriks intrinsik $\mathbf{K}$ serta pose ekstrinsik orbital $(\mathbf{R}(\theta, \phi), \mathbf{t})$ yang ditentukan oleh azimut $\theta \in SO(2)$ dan elevasi $\phi \in \Phi = \{\texttt{mid}, \texttt{high}, \texttt{top}\}$, titik 3D $\mathbf{X}_{\text{3D}}(\mathbf{y})$ diproyeksikan ke bidang citra 2D $I \in \mathbb{R}^{H_0\times W_0 \times 3}$ sebagai:
\begin{equation}
\tilde{\mathbf{u}} = \pi\!\Big(\mathbf{K}\,[\mathbf{R}(\theta, \phi) \mid \mathbf{t}]\,\mathbf{X}_{\text{3D}}(\mathbf{y})\Big), \qquad
\pi([x,y,z]^\top) = [x/z,\; y/z]^\top.
\label{eq:book_pinhole}
\end{equation}

Untuk sebarang peta fitur konvolusional $\mathbf{F} \in \mathbb{R}^{C \times H \times W}$ dan operator translasi spasial 2D $\mathcal{T}_{\Delta u, \Delta v}$ (dengan batas sirkular atau \emph{zero-padded}), operasi \emph{Global Average Pooling} (GAP) standar memenuhi identitas invariansi berikut:
\begin{equation}
\mathrm{GAP}(\mathcal{T}_{\Delta u, \Delta v}\mathbf{F})_c
= \frac{1}{HW}\sum_{h=1}^{H}\sum_{w=1}^{W} F_{c,\, h-\Delta v,\, w-\Delta u}
= \mathrm{GAP}(\mathbf{F})_c.
\label{eq:book_gap}
\end{equation}
Persamaan~\eqref{eq:book_gap} membuktikan bahwa GAP secara matematis membuang korespondensi antara posisi piksel $(u,v)$ dengan sisi anatomis kendaraan (kiri vs.\ kanan, depan vs.\ belakang). Secara empiris pada benchmark kami, \emph{Plain CNN + GAP} runtuh hingga hanya mencapai \textbf{6,25\% Exact 5-Component Match} (65,21\% akurasi rata-rata) karena model gagal membedakan pintu mana yang terbuka ketika sudut pandang berubah.

\section{Audit Dataset Hiperkubus $2^5 = 32$ dan Audit Retensi ROI}
Dataset kanonis diaudit secara menyeluruh pada seluruh $32 \text{ status} \times 3 \text{ elevasi} \times 8 \text{ azimut} = \mathbf{768}$ render mentah resolusi $1264 \times 625$ (masing-masing 256 citra pada \texttt{mid}, \texttt{high}, dan \texttt{top}) ditambah $5.376$ turunan augmentasi offline sehingga total menjadi \textbf{6.144 citra}. Hasil audit memverifikasi:
\begin{itemize}[nosep]
    \item \textbf{0 slot hilang} dari seluruh 768 kombinasi status--sudut--elevasi,
    \item \textbf{0 duplikat hash SHA-256} antar-render mentah,
    \item \textbf{Keseimbangan label persis 50\% / 50\%} untuk setiap komponen (terbuka vs.\ tertutup), dan
    \item \textbf{Nol mutasi label diam-diam} di dalam \emph{data loader}.
\end{itemize}

Sebelum masuk jaringan saraf, pemotongan \emph{Region of Interest} (ROI) deterministik membuang latar kosong agar resolusi efektif pada kendaraan meningkat. Untuk kotak crop ternormalisasi $\Omega_{\text{ROI}} = [x_1, y_1, x_2, y_2] \subset [0,1]^2$, peningkatan kepadatan piksel $G_{\text{ROI}}$ dan retensi piksel objek $R_{\text{fg}}$ dirumuskan sebagai:
\begin{equation}
G_{\text{ROI}} = \frac{1}{(x_2 - x_1)(y_2 - y_1)}, \qquad
R_{\text{fg}} = \frac{\sum_{(u,v)\in \Omega_{\text{ROI}}} M_{\text{fg}}(u,v)}{\sum_{(u,v)\in \Omega_0} M_{\text{fg}}(u,v)}.
\label{eq:book_roi}
\end{equation}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.98\textwidth]{figures/fig2_dataset_roi_visual.png}
\caption{Audit visual ROI pada render 3D nyata (kelima komponen terbuka) lintas elevasi \texttt{mid}, \texttt{high}, dan \texttt{top}. Kotak merah (\texttt{legacy\_fixed}) memotong bagian pintu dan belakang kendaraan pada sudut tinggi dan tampak atas, sedangkan kotak hijau (\texttt{full\_vehicle}) mempertahankan $100{,}00\%$ piksel objek di seluruh 768 citra.}
\label{fig:book_roi}
\end{figure}

Seperti terlihat pada Gambar~\ref{fig:book_roi}, kotak crop lama \texttt{legacy\_fixed} $(0.17, 0.19, 0.83, 0.62)$ memotong parah bodi kendaraan pada sudut \texttt{high} (retensi rata-rata $88{,}96\%$, minimum $68{,}70\%$, $75\%$ frame terpotong) dan \texttt{top} (retensi rata-rata $75{,}36\%$, minimum $50{,}58\%$, $100\%$ frame terpotong). Penggantian menjadi \textbf{\texttt{full\_vehicle}} $(0.24, 0.08, 0.76, 0.92)$ menjamin \textbf{$R_{\text{fg}} = 100{,}00\%$} pada seluruh 768 citra ($0\%$ pemotongan) dengan penguatan kepadatan piksel \textbf{$G_{\text{ROI}} = 2{,}29\times$}, yang langsung menaikkan Exact Match uji independen dari $70{,}83\%$ menjadi $76{,}04\%$ ($+5{,}21\%$) bahkan sebelum augmentasi offline.

\section{Protokol Evaluasi Anti-Bocor (T0, T1, T2, T6) dan Kontrol Ilmiah}
Seluruh eksperimen pada Paper 1, Paper 2, dan Paper 3 mematuhi pemisahan 3-arah yang saling lepas ketat berdasarkan \texttt{source\_id} ($\text{train} \cap \text{val} = \text{train} \cap \text{test} = \text{val} \cap \text{test} = \emptyset$), sehingga tidak pernah ada salinan augmentasi dari gambar validasi atau uji yang bocor ke pelatihan:
\begin{enumerate}
    \item \textbf{Protokol T0 (\emph{Within-Grid 3-Way}):} $N_{\text{train}} = 576$ citra mentah ($2.304$ dengan $3\times$ augmentasi khusus train), $N_{\text{val}} = 96$ citra mentah (untuk seleksi model dan pencarian ambang $\tau^*$), serta $N_{\text{test}} = 96$ citra mentah independen ($32$ per elevasi; $12$ per azimut).
    \item \textbf{Protokol T1 (\emph{Global Held-Out Azimuth}):} Seluruh sudut azimut $90^\circ$ dan $270^\circ$ ($N_{\text{test}} = 192$) dikeluarkan total dari data latih dan validasi untuk menguji ekstrapolasi sudut horizontal.
    \item \textbf{Protokol T2 (\emph{Leave-Top-Elevation-Out}):} Seluruh elevasi tampak atas \texttt{top} ($N_{\text{test}} = 256$) dikeluarkan total dari pelatihan untuk menguji ekstrapolasi elevasi.
    \item \textbf{Protokol T6 (\emph{OOD Visual Corruptions \& Spatial Shift}):} Uji ketahanan pada \texttt{T0} dengan derau Gaussian ($\sigma \in \{0.05, 0.10\}$), perubahan kecerahan ($0.75\times, 1.25\times$), blur kotak $3\times 3$, dan pergeseran crop spasial tanpa kompensasi ($6\text{ px}$ hingga $48\text{ px}$).
\end{enumerate}

Dengan memasangkan status komplemen ($y_k=0$ dan $y_k=1$) secara seimbang di setiap sudut pandang, mutual information antara sudut azimut kamera dan label target bernilai tepat nol:
\begin{equation}
I(Y_k; \Theta) = \sum_{y\in\{0,1\}}\sum_{\theta\in\Theta} P(y,\theta)\log\frac{P(y,\theta)}{P(y)P(\theta)} = 0.
\label{eq:book_mi}
\end{equation}
Selain itu, seluruh evaluasi dan sistem produksi menggunakan \textbf{kebijakan ambang tunggal} ($\hat{y}_k = \mathbb{I}[p_k \ge \tau_k^*]$) dengan $\tau_k^*$ dicari \textbf{hanya pada split validasi} lalu dibekukan saat uji independen, serta memisahkan secara tegas \emph{open probability} $p_k = P(\text{OPEN})$ dari \emph{predicted-class confidence}:
\begin{equation}
\tau_k^* = \arg\max_{\tau \in [0.20, 0.80]} F_1^{\text{val}}(\tau), \qquad
c_k = \hat{y}_k\,p_k + (1 - \hat{y}_k)(1 - p_k) \in [0.5, 1.0].
\label{eq:book_policy}
\end{equation}

% =============================================================================
% BAB 3: PAPER 1 — ARSITEKTUR & MATEMATIKA PA-SCAN v2
% =============================================================================
\chapter[Paper 1: Arsitektur PA-SCAN v2]{Paper 1: Arsitektur dan Formulasi Matematis Multi-Scale PA-SCAN v2}
\label{ch:paper1_arch}

\begin{intisari}[Intisari Bab 3]
Bab ini membedah secara mendalam arsitektur inti \textbf{Paper 1} (\texttt{cs.CV}): \emph{Multi-Scale PA-SCAN v2} ($7{,}57\text{M}$--$7{,}64\text{M}$ parameter, $0{,}875$ GMACs, dilatih 100\% dari nol). Setiap blok dijelaskan alasan desainnya, rumus matematisnya, hingga biaya komputasinya.
\end{intisari}

\section{Gambaran Besar Arsitektur Multi-Scale PA-SCAN v2}
PA-SCAN v2 (\emph{Pose-Aware Spatial \& Component Attention Network}) dirancang dari prinsip pertama untuk memecahkan tiga akar masalah sekaligus: keruntuhan spasial GAP, ketidakstabilan varians perhatian kanal/spasial pada pelatihan dari nol, dan oklusi-diri skala mikro pada pintu sisi jauh. Gambar~\ref{fig:book_p1_arch} menampilkan skematik vektor lengkap alur sinyal dari citra crop hingga lima kepala klasifikasi terpisah (\emph{disentangled heads}).

\begin{figure}[htbp]
\centering
@@TIKZ_P1_ARCH@@
\caption{Skematik arsitektur vektor \textbf{Multi-Scale PA-SCAN v2}: (a) ROI \texttt{full\_vehicle} + 5-kanal CoordConv, (b) backbone residual berlangkah 5-tahap + Unit-Centered CBAM dan fusi multi-skala, (c) Zero-Init Pose FiLM, Component Spatial Attention ($A_1\dots A_5$), dan Visibility Prediction Head ($\hat{\mathbf{v}}$), serta (d) lima kepala MLP terpisah dan objektif multi-task. Jalur merah putus-putus hanya aktif saat training (nol beban saat inferensi).}
\label{fig:book_p1_arch}
\end{figure}

\section{Pilar 1: 5-Channel CoordConv dan Strided Residual Backbone}
Citra ROI berukuran $224\times 224$ digabung dengan dua kanal kisi koordinat Kartesius ternormalisasi $X, Y \in [-1, 1]$ \cite{liu2018coordconv}:
\begin{equation}
\mathbf{X}_0 = \mathrm{Concat}(I_{\text{ROI}}, X, Y) \in \mathbb{R}^{5\times 224\times 224}, \qquad
X_{h,w} = -1 + \frac{2w}{W-1}, \quad Y_{h,w} = -1 + \frac{2h}{H-1}.
\end{equation}
Setiap tahap backbone $l \in \{1,\dots,5\}$ dengan lebar kanal $C_l \in \{32, 64, 128, 256, 512\}$ menurunkan resolusi secara langsung melalui konvolusi berlangkah $s=2$ ($224 \to 112 \to 56 \to 28 \to 14 \to 7$):
\begin{equation}
\mathbf{F}_l = \mathrm{GELU}\!\Big(\mathrm{BN}\big(W_{l,2} * \mathrm{Drop}(\mathrm{GELU}(\mathrm{BN}(W_{l,1}^{(s=2)} * \mathbf{F}_{l-1})))\big) + \mathrm{BN}(W_{l,\text{proj}}^{(s=2)} * \mathbf{F}_{l-1})\Big).
\end{equation}
Menempatkan \emph{downsampling} langsung pada konvolusi pertama $W_{l,1}^{(s=2)}$ memangkas jumlah operasi \emph{multiply-accumulate} (MACs) hampir $4\times$ dibandingkan pola klasik \emph{stride-1 conv + MaxPool}:
\begin{equation}
\mathrm{MACs}_l^{\text{strided}} = \frac{H_{l-1}W_{l-1}}{4}\Big(k^2 C_{l-1} C_l + k^2 C_l^2 + C_{l-1} C_l\Big) \approx \frac{1}{4}\mathrm{MACs}_l^{\text{pool}},
\end{equation}
sehingga seluruh jaringan hanya memerlukan \textbf{0,867 GMACs} (PA-SCAN v1) hingga \textbf{0,875 GMACs} (PA-SCAN v2 Full, tambahan komputasi hanya $+0{,}9\%$).

\section{Pilar 2: Unit-Centered Residual CBAM (Solusi Atenuasi Varians $16\times$)}
Pada CBAM standar \cite{woo2018cbam}, perkalian dua gerbang Sigmoid berurutan (atensi kanal SE dan atensi spasial SA) saat bobot awal berada di sekitar nol ($\sigma(0) = 0{,}5$) melemahkan amplitudo sinyal Stage-5 menjadi seperempat dan mengecilkan variansnya hingga $16\times$:
\begin{equation}
\mathbb{E}[\tilde{\mathbf{F}}_5^{\text{std}}] = (0.5 \cdot 0.5)\,\mathbb{E}[\mathbf{F}_5] = 0.25\,\mathbb{E}[\mathbf{F}_5], \qquad
\mathrm{Var}(\tilde{\mathbf{F}}_5^{\text{std}}) = \frac{1}{16}\,\mathrm{Var}(\mathbf{F}_5).
\label{eq:book_cbam_var}
\end{equation}
Ketidakseimbangan varians ini mengganggu fusi dengan peta fitur Stage-4 ($\mathbf{F}_4$) yang tidak teredam. PA-SCAN v2 memperbaikinya melalui \textbf{Unit-Centered Residual CBAM} yang menggeser pusat kedua gerbang ke $0.5 + \sigma(0) = 1.0$:
\begin{align}
\mathbf{w}_{\text{SE}} &= 0.5 + \sigma\big(W_2\,\mathrm{ReLU}(W_1\,\mathrm{GAP}(\mathbf{F}_5))\big) \in [0.5, 1.5]^{512}, \\
\tilde{\mathbf{F}}_5 &= (\mathbf{F}_5 \odot \mathbf{w}_{\text{SE}}) \odot \Big(0.5 + \sigma\big(\mathrm{Conv}_{3\times 3}([\mathrm{Mean}_c \,\|\, \mathrm{Max}_c])\big)\Big).
\end{align}
Fitur $\mathbf{F}_4$ ($256\times 14\times 14$) dan $\tilde{\mathbf{F}}_5$ yang di-\emph{upsample} $2\times$ diproyeksikan via konvolusi $1\times 1$ menjadi $\mathbf{F}_{\text{ms}} \in \mathbb{R}^{64\times 14\times 14}$, lalu diringkas oleh kisi hibrida $6\times 6$:
\begin{equation}
\mathbf{s} = \mathrm{Flatten}\!\Big(0.5\,\mathrm{AvgPool}_{6\times 6}(\mathbf{F}_{\text{ms}}) + 0.5\,\mathrm{MaxPool}_{6\times 6}(\mathbf{F}_{\text{ms}})\Big) \in \mathbb{R}^{2304}.
\end{equation}

\section{Pilar 3: Zero-Initialized Pose FiLM dan Component Spatial Attention}
Dari fitur global $\mathbf{g} = \mathrm{GAP}(\tilde{\mathbf{F}}_5) \in \mathbb{R}^{512}$, dua kepala bantu memprediksi 8 kelas azimut $\mathbf{z}_{\text{az}}$ dan 3 kelas elevasi $\mathbf{z}_{\text{el}}$. Vektor probabilitas pose yang diputus gradiennya $\mathbf{p}_{\text{pose}} = [\mathrm{Softmax}(\mathrm{sg}(\mathbf{z}_{\text{az}})) \,\|\, \mathrm{Softmax}(\mathrm{sg}(\mathbf{z}_{\text{el}}))] \in \mathbb{R}^{11}$ mengondisikan generator FiLM \cite{perez2018film} berinisialisasi nol:
\begin{equation}
\tilde{\mathbf{s}} = \big(\mathbf{1} + \tanh(\boldsymbol{\gamma})\big) \odot \mathbf{s} + \boldsymbol{\beta}, \qquad
\left.\frac{\partial \tilde{\mathbf{s}}}{\partial \mathbf{s}}\right|_{t=0} = \mathrm{diag}\big(\mathbf{1} + \tanh(\mathbf{0})\big) = \mathbf{I}.
\label{eq:book_film}
\end{equation}
Persamaan~\eqref{eq:book_film} menjamin pada Epoch-0 blok FiLM bertindak tepat sebagai matriks identitas $\mathbf{I}$ tanpa mendistorsi gradien, sementara \emph{stop-gradient} ($\mathrm{sg}$) mencegah gradien klasifikasi pintu merusak akurasi prediksi sudut kamera.

Secara paralel, modul \textbf{Component-Specific Spatial Attention} memprediksi $K=5$ peta atensi spasial khusus per komponen $A_k \in [0,1]^{14\times 14}$ dari $[\mathbf{F}_{\text{ms}}, X_{14}, Y_{14}]$ yang dipandu $\mathbf{p}_{\text{pose}}$, menghasilkan deskriptor lokal $\mathbf{f}_k \in \mathbb{R}^{64}$:
\begin{equation}
\mathbf{f}_k = 0.5\,\frac{\sum_{h,w} A_k(h,w)\,\mathbf{F}_{\text{ms}}(h,w)}{\sum_{h,w} A_k(h,w) + \epsilon} + 0.5\,\mathrm{MaxPool}\!\big(\mathbf{F}_{\text{ms}} \odot (0.5 + A_k)\big).
\end{equation}
Lima kepala MLP LayerNorm independen memetakan $[\tilde{\mathbf{s}} \,\|\, \mathbf{f}_k] \in \mathbb{R}^{2368}$ menjadi logit $\ell_1,\dots,\ell_5$, sementara \textbf{Visibility Prediction Head} memetakan $[\mathbf{g} \,\|\, \mathbf{p}_{\text{pose}}]$ menjadi estimasi visibilitas fisik $\hat{\mathbf{v}} \in [0,1]^5$.

\section{Pilar 4: Supervisi Counterfactual Part-Mask dan Fungsi Kerugian Multi-Task}
Karena dataset mencakup seluruh hiperkubus $2^5 = 32$ status pada setiap sudut pandang $(\theta, \phi)$, selisih piksel berpasangan untuk komponen $k$ (dihitung dalam presisi \texttt{float32} agar bebas \emph{wraparound} \texttt{uint8}) mengisolasi lokasi piksel pintu/kap mesin secara presisi:
\begin{align}
\Delta_k(\theta,\phi) &= \frac{1}{16}\sum_{y_{-k}\in\{0,1\}^4} \big\|I_{\text{ROI}}(y_k=1, y_{-k}, \theta, \phi) - I_{\text{ROI}}(y_k=0, y_{-k}, \theta, \phi)\big\|_\infty, \\
M_k(\theta,\phi) &= \mathrm{Pool}_{14\times 14}\!\big(\mathbb{I}[\Delta_k \ge 18]\big), \qquad
v_k(\theta,\phi) = \frac{\mathrm{Area}(M_k(\theta,\phi))}{\max_{\theta',\phi'}\mathrm{Area}(M_k(\theta',\phi'))} \in [0,1].
\end{align}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.98\textwidth]{figures/fig3_counterfactual_visibility.png}
\caption{(a) Alur ekstraksi masker \emph{counterfactual} pada sudut (\texttt{high}, $45^\circ$) yang mengisolasi piksel komponen bergerak menjadi lima masker warna $M_k$. (b) Matriks visibilitas fisik $v_k(\theta,\phi) \in [0,1]$ lintas 5 komponen $\times$ 24 sudut pandang yang memperlihatkan secara transparan zona oklusi mikro ($v_k < 0{,}15$).}
\label{fig:book_cf}
\end{figure}

Gambar~\ref{fig:book_cf} memperlihatkan matriks visibilitas fisik lengkap $v_k(\theta,\phi)$. Masker $M_k$ dan visibilitas $v_k$ hanya digunakan sebagai target supervisi tambahan saat training (nol biaya saat inferensi) dalam fungsi kerugian multi-task berikut (dengan \emph{label smoothing} $\epsilon = 0.03$ \cite{muller2019labelsmoothing}):
\begin{align}
\mathcal{L}_{\text{BCE}}^{\text{smooth}} &= -\frac{1}{K}\sum_{k=1}^{K}\Big[w_{\text{pos},k}\,y_k^{\text{smooth}}\log\sigma(\ell_k) + (1 - y_k^{\text{smooth}})\log\big(1-\sigma(\ell_k)\big)\Big], \\
\mathcal{L}_{\text{total}} &= \mathcal{L}_{\text{BCE}}^{\text{smooth}} + 0.35\,\mathcal{L}_{\text{pose}} + 0.20\,\|\hat{\mathbf{v}}-\mathbf{v}\|_2^2 + 0.25\,\|A - M\|_2^2,
\end{align}
yang dioptimalkan dengan AdamW ($\text{wd} = 5\times 10^{-4}$) dan OneCycleLR selama 28 epoch.

% =============================================================================
% BAB 4: PAPER 1 — HASIL EKSPERIMEN, KALIBRASI & EXPLAINABILITY
% =============================================================================
\chapter[Paper 1: Eksperimen \& Explainability]{Paper 1: Eksperimen, Ablasi Ortogonal, Kalibrasi, dan Explainability}
\label{ch:paper1_results}

\begin{intisari}[Intisari Bab 4]
Bab ini merangkum seluruh bukti empiris \textbf{Paper 1}: perbandingan terhadap baseline dari nol (termasuk ResNet-18 11,18M), matriks ablasi ortogonal E0--E10, stabilitas 3-seed, diagnostik bin visibilitas, kurva risiko selektif, serta bukti \emph{explainability} kuantitatif dengan rasio kausalitas $799{,}6\times$.
\end{intisari}

\section{Matriks Ablasi Ortogonal dan Dominasi Efisiensi Pareto}
Setiap fitur arsitektur diuji secara ortogonal (mengisolasi satu modul pada satu waktu) pada split uji independen \textbf{T0} ($N=96$), \textbf{T1} ($N=192$), dan \textbf{T2} ($N=256$) dengan ambang terbekukan $\tau^*$ dari validasi. Tabel~\ref{tab:book_p1_ablation} dan Gambar~\ref{fig:book_p1_ablation} menyajikan hasil lengkapnya.

\begin{table}[htbp]
\centering
\caption{Matriks ablasi PA-SCAN v2 dan perbandingan baseline (semua dilatih dari nol, ROI = \texttt{full\_vehicle}, 28 epoch, ambang beku $\tau^*$). Entri 3-seed melaporkan rata-rata $\pm$ simpangan baku sampel ($\text{ddof}=1$) pada seed $\{42, 123, 999\}$.}
\label{tab:book_p1_ablation}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccccc}
\toprule
\textbf{Varian Model (From Scratch)} & \textbf{Params} & \textbf{T0 Acc ($\tau^*$)} & \textbf{T0 Exact} & \textbf{T0 Macro F1} & \textbf{Worst-Elev F1} & \textbf{T1 F1} & \textbf{T2 F1} & \textbf{ECE $\downarrow$} \\
\midrule
Plain CNN + GAP ($\text{aug}=0$) & 1.82\,M & 65.21\% & 6.25\% & 0.7354 & 0.7203 & --- & --- & 0.1349 \\
MobileNetV3-Small ($\text{aug}=0$) \cite{howard2019mobilenetv3} & 1.52\,M & 87.71\% & 44.79\% & 0.9063 & 0.8598 & --- & --- & 0.0275 \\
Residual CNN + GAP ($\text{aug}=0$) & 5.14\,M & 95.00\% & 79.17\% & 0.9503 & 0.8522 & --- & --- & 0.0438 \\
\midrule
E0: PA-SCAN v1 (8-Azimuth FiLM) & 7.50\,M & 96.25\% (97.43$\pm$1.07\%) & 85.42\% (88.89$\pm$3.18\%) & 0.9627 (0.9743$\pm$0.0105) & 0.9078 & 0.4573 & 0.4938 & 0.0293 \\
E5: PA-SCAN + Joint Az/Elev Pose & 7.53\,M & 95.83\% & 81.25\% & 0.9582 & 0.8903 & --- & --- & 0.0309 \\
\textbf{E6: PA-SCAN + PartAttn + Mask} & \textbf{7.57\,M} & \textbf{98.12\%} & \textbf{90.62\%} & \textbf{0.9811} & \textbf{0.9418} & --- & --- & \textbf{0.0190} \\
E7: PA-SCAN + Visibility Head & 7.53\,M & 97.50\% & 88.54\% & 0.9751 & 0.9311 & --- & --- & 0.0238 \\
\textbf{E9: PA-SCAN v2 Full} & \textbf{7.64\,M} & 97.29\% (\textbf{97.50$\pm$0.36\%}) & 88.54\% (88.54$\pm$1.04\%) & 0.9732 (\textbf{0.9752$\pm$0.0034}) & 0.9211 (\textbf{0.9296}) & 0.4682 & \textbf{0.5068} & 0.0267 \\
E10: ResNet-18 Baseline \cite{he2016resnet} & 11.18\,M & 97.50\% (97.57$\pm$0.12\%) & 89.58\% (89.93$\pm$0.60\%) & 0.9748 (0.9755$\pm$0.0012) & 0.9233 (0.9253) & \textbf{0.4982} & 0.3281 & 0.0209 \\
\bottomrule
\end{tabular}%
}
\end{table}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.98\textwidth]{figures/fig2_roi_and_ablation.png}
\caption{(a) Audit kuantitatif retensi piksel ROI pada 768 citra mentah dan lonjakan $+5{,}21\%$ Exact Match dari \texttt{full\_vehicle}. (b) Perbandingan T0 Macro-F1 dan Exact Match antar baseline dan varian ablasi PA-SCAN v2.}
\label{fig:book_p1_ablation}
\end{figure}

Empat temuan kunci dari Tabel~\ref{tab:book_p1_ablation} dan Gambar~\ref{fig:book_p1_polar}:
\begin{enumerate}
    \item \textbf{Keunggulan Puncak Varian E6 (Part Attention + Mask):} Mencapai akurasi uji tertinggi \textbf{98,12\%}, Exact Match \textbf{90,62\%} ($+5{,}20\%$ di atas PA-SCAN v1), Worst-Elevation F1 \textbf{0,9418}, serta galat kalibrasi terendah (\textbf{0,0190 ECE} dan \textbf{0,0172 Brier Score})---melampaui ResNet-18 dengan \textbf{32\% lebih sedikit parameter}.
    \item \textbf{Stabilitas Multi-Seed \& Ekstrapolasi Top-Down pada E9:} PA-SCAN v2 Full memangkas simpangan baku antar-seed hingga \textbf{3,0$\times$} ($\pm 0{,}36\%$ vs.\ $\pm 1{,}07\%$) dan melampaui ResNet-18 sebesar \textbf{+17,87\% Macro-F1} pada elevasi tampak atas yang belum pernah dilatih (\textbf{T2}: $0{,}5068$ vs.\ $0{,}3281$).
    \item \textbf{Akurasi Sempurna pada Elevasi \texttt{high} \& \texttt{top}:} Pada \texttt{T0} ($N=96$), PA-SCAN v2 mencapai $100{,}0\%$ akurasi dan Exact Match pada elevasi \texttt{high} ($n=32$) dan \texttt{top} ($n=32$) serta pada lima dari delapan azimut ($45^\circ, 90^\circ, 135^\circ, 225^\circ, 270^\circ$), dengan seluruh sisa galat terkonsentrasi pada sudut oklusi-diri setinggi mata (\texttt{mid} $0^\circ, 180^\circ, 315^\circ$).
    \item \textbf{Efisiensi Perangkat Keras:} Pada RTX 3050 Laptop GPU ($4\text{ GB}$), PA-SCAN v1 berjalan pada $4{,}31\text{ ms}$ ($231{,}9\text{ FPS}$, $47{,}91\text{ MB}$ VRAM) dan PA-SCAN v2 Full pada $6{,}01\text{ ms}$ ($166{,}3\text{ FPS}$, $48{,}46\text{ MB}$ VRAM), serta $47{,}2\text{ FPS}$ di CPU host.
\end{enumerate}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.98\textwidth]{figures/fig5_polar_and_pareto.png}
\caption{(a) Profil polar $360^\circ$ PA-SCAN v2 pada split uji independen T0 ($N=96$). (b) Batas efisiensi Pareto parameter (juta) terhadap Exact Match (\%) yang memperlihatkan dominasi varian E6.}
\label{fig:book_p1_polar}
\end{figure}

\section{Diagnostik Visibilitas, Prediksi Selektif, dan Uji Stres OOD (T6)}
Membedah 480 keputusan komponen uji berdasarkan tingkat visibilitas fisik (Gambar~\ref{fig:book_p1_vis}) menunjukkan bahwa PA-SCAN v2 mencapai \textbf{1,0000 F1} pada komponen \texttt{visible} ($n=224$) dan \texttt{partially\_visible} ($n=128$), sambil mengangkat F1 slice \texttt{low\_visible\_occluded} ($n=128$) sebesar $+3{,}29\%$ ($0{,}8722 \to 0{,}9051$). Dengan mekanisme \emph{selective classification} \cite{geifman2017selective}, menahan $25\%$ prediksi teroklusi berkeyakinan terendah menurunkan risiko galat dari $2{,}71\%$ menjadi \textbf{0,83\%} (\textbf{99,17\% akurasi} pada cakupan $75\%$).

\begin{figure}[htbp]
\centering
\includegraphics[width=0.98\textwidth]{figures/fig3_visibility_selective.png}
\caption{(a) Perbandingan F1 lintas bin visibilitas fisik dan ekstrapolasi T2. (b) Kurva cakupan vs.\ risiko galat pada prediksi selektif.}
\label{fig:book_p1_vis}
\end{figure}

Pada uji stres fotometrik \textbf{T6} (Gambar~\ref{fig:book_p1_ood}), PA-SCAN v2 hanya mengalami penurunan $\le 0{,}0019$ Macro-F1 di bawah derau Gaussian berat ($\sigma=0.10$), peredupan/silau ($0.75\times/1.25\times$), dan blur $3\times 3$. Sebaliknya, pergeseran crop spasial $6\text{ px}$ tanpa kompensasi menurunkan seluruh model ber-ROI statis (PA-SCAN v2 ke $0{,}4815$ F1, masih $+14{,}63\%$ di atas ResNet-18 $0{,}3352$ F1)---temuan jujur inilah yang menjadi motivasi utama lahirnya kompensator \emph{Stream-Calibrated Adaptive ROI} di Paper 3.

\begin{figure}[htbp]
\centering
\includegraphics[width=0.98\textwidth]{figures/fig6_robustness_ood_aug.png}
\caption{(a) Uji ketahanan korup fotometrik OOD (T6) dengan degradasi $\le 0{,}19\%$ F1. (b) Ablasi volume augmentasi offline ($\text{aug} \in \{0, 3, 7\}$) pada split uji independen T0.}
\label{fig:book_p1_ood}
\end{figure}

\section{Explainability Kuantitatif dan Bukti Kausalitas Penghapusan Piksel}
Mengikuti prinsip \emph{sanity checks} atribusi \cite{selvaraju2017gradcam,adebayo2018sanity}, kualitas lokalisasi diukur secara objektif pada 160 evaluasi komponen uji independen melalui \emph{Energy-in-Mask} ($E_{\text{mask}}$) dan rasio penghapusan kausal ($\rho_{\text{causal}}$):
\begin{equation}
E_{\text{mask}} = \frac{\sum_{h,w} H_k M_k^{\text{dil}}}{\sum_{h,w} H_k + \epsilon}, \qquad
\rho_{\text{causal}} = \frac{\mathbb{E}[\Delta P_{\text{fg}}]}{\mathbb{E}[\Delta P_{\text{bg}}]}.
\end{equation}
Seperti dirangkum pada Gambar~\ref{fig:book_p1_xai}, Grad-CAM standar hanya memusatkan $22{,}12\%$--$29{,}87\%$ energi di dalam masker pintu, sedangkan peta atensi \texttt{part\_attn\_14x14} milik PA-SCAN v2 mencapai \textbf{85,61\%} (\textbf{3,81$\times$} lebih terfokus dari Stage-5 Grad-CAM). Lebih kuat lagi, menghapus piksel masker komponen menurunkan probabilitas \texttt{OPEN} sebesar $\Delta P_{\text{fg}} = 25{,}39\%$, dibandingkan hanya $\Delta P_{\text{bg}} = 0{,}03\%$ saat menghapus area latar belakang berukuran identik---menghasilkan rasio kausalitas \textbf{$\rho_{\text{causal}} = 799{,}6\times$}. Galeri visual 4 sudut kardinal ($0^\circ, 90^\circ, 180^\circ, 270^\circ$) ditampilkan pada Gambar~\ref{fig:book_p1_gal}.

\begin{figure}[htbp]
\centering
\includegraphics[width=0.98\textwidth]{figures/fig4_explainability_faithfulness.png}
\caption{(a) Perbandingan kuantitatif \emph{Energy-in-Mask} (\%) antara Grad-CAM standar dan atensi komponen PA-SCAN v2 ($85{,}61\%$). (b) Uji penghapusan kausal yang mengonfirmasi rasio foreground/background $799{,}6\times$.}
\label{fig:book_p1_xai}
\end{figure}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.98\textwidth]{figures/fig8_gradcam_4angles.png}
\caption{Galeri atribusi spasial lengkap pada 4 sudut kardinal uji independen ($0^\circ, 90^\circ, 180^\circ, 270^\circ$) menampilkan label ground-truth, prediksi, $P(\text{Open})$, keyakinan kelas terprediksi, ambang beku $\tau^*$, dan tanda skor target ($+\text{logit}$ / $-\text{logit}$).}
\label{fig:book_p1_gal}
\end{figure}

% =============================================================================
% BAB 5: PAPER 2 — SPESIALIS CNN VS. OPEN-WEIGHT VLM
% =============================================================================
\chapter[Paper 2: Spesialis CNN vs.\ VLM]{Paper 2: Spesialis CNN vs.\ Open-Weight Vision-Language Models}
\label{ch:paper2}

\begin{intisari}[Intisari Bab 5]
Bab ini membedah \textbf{Paper 2} (\texttt{cs.CV / cs.AI}): studi terkontrol bebas kebocoran yang mengadu empat paradigma visi modern pada split identik, menemukan fenomena \textbf{Specialist--Foundation Crossover}, mengaudit halusinasi struktural VLM dan kegagalan \emph{coarse-box} Grounding DINO, serta mengukur secara empiris kinerja \emph{Visibility-Gated Hybrid Cascade}.
\end{intisari}

\section{Empat Paradigma Visi dan Formulasi Cascade Hibrida}
Pertanyaan sentral Paper 2 adalah: \emph{apakah model fondasi multimodal berbobot terbuka (VLM, CLIP, Grounding DINO) dapat menggantikan CNN spesialis kecil dalam inspeksi komponen kendaraan, atau justru keduanya saling melengkapi pada rezim berbeda?} Untuk menjawabnya tanpa bias, keempat paradigma dijalankan pada crop $224\times 224$ dan split \texttt{source\_id}-disjoint yang persis sama (\textbf{T0}, \textbf{T1}, \textbf{T2}, dan \textbf{T6-Heavy} $\sigma_{\text{pix}}=0{,}10$):
\begin{enumerate}
    \item \textbf{Tier 1 --- Spesialis CNN dari Nol:} Multi-Scale PA-SCAN v2 ($7{,}64\text{M}$, FP32, $6{,}01\text{ ms}$, $48{,}46\text{ MB}$ VRAM) dan ResNet-18 ($11{,}18\text{M}$).
    \item \textbf{Tier 2a --- Dual-Encoder Contrastive (CLIP ViT-B/32, $151\text{M}$)} \cite{radford2021clip}: Diuji dalam mode \emph{Zero-Shot} ($p_k^{\text{CLIP-ZS}} = \sigma(\gamma_{\text{CLIP}}\,\mathbf{e}_v(I)^\top(\mathbf{e}_t^{(\text{open},k)} - \mathbf{e}_t^{(\text{closed},k)}))$) dan \emph{Leak-Free Linear Probe} (fit terpisah murni pada \texttt{T0\_train}, \texttt{T1\_train}, dan \texttt{T2\_train}).
    \item \textbf{Tier 2b --- Generative Open-Weight VLM (SmolVLM-500M-Instruct, $508\text{M}$, BF16)} \cite{marafioti2025smolvlm}: Diuji \emph{Zero-Shot} dan diadaptasi dengan \textbf{LoRA} \cite{hu2022lora} ($r=16, \alpha=32$, $4{,}16\text{M}$ parameter latih $= 0{,}81\%$ bobot) pada proyeksi atensi $\{W_q, W_k, W_v, W_o\}$ menggunakan \emph{assistant-only loss masking} (hanya menghitung kerugian pada token jawaban $t > T_{\text{prompt}}$):
    \begin{equation}
    \mathbf{h} = \mathbf{W}_0\mathbf{x} + \frac{\alpha}{r}\mathbf{B}\mathbf{A}\mathbf{x}, \qquad
    \mathcal{L}_{\text{SFT}} = -\frac{1}{|T_{\text{ans}}|}\sum_{t > T_{\text{prompt}}} \log P_\theta(w_t \mid w_{<t}, I_{\text{ROI}}, \mathbf{q}).
    \end{equation}
    \item \textbf{Tier 3 --- Open-Vocabulary Grounding (Grounding DINO Swin-T, $172\text{M}$, FP16)} \cite{liu2024groundingdino}: Diaudit langsung melawan masker \emph{counterfactual} biner $M_k$ ($224\times 224$) menggunakan 5 kueri teks per komponen.
\end{enumerate}

Gambar~\ref{fig:book_p2_cascade} menampilkan skematik vektor \emph{Visibility-Gated Hybrid Cascade} yang merutekan frame bervisibilitas rendah atau bermargin tipis dari PA-SCAN v2 ke model fondasi dengan biaya latensi terduga $\mathbb{E}[t_{\text{cascade}}] = t_{\text{CNN}} + \alpha\,t_{\text{VLM}}$ \cite{chen2024frugalgpt}.

\begin{figure}[htbp]
\centering
@@TIKZ_P2_CASCADE@@
\caption{Skematik vektor \textbf{Visibility-Gated Hybrid Cascade} dan kerangka audit lintas-paradigma pada Paper 2: PA-SCAN v2 menangani $(1-\alpha)$ frame berkeyakinan tinggi secara instan, sedangkan $\alpha$ frame tersulit dieskalasi secara selektif ke CLIP Probe, SmolVLM-500M LoRA, dan audit spasial Grounding DINO.}
\label{fig:book_p2_cascade}
\end{figure}

\section{Metrik Diagnostik Halusinasi Struktural dan Grounding}
Akurasi agregat saja sering menyembunyikan kegagalan fatal VLM. Paper 2 memformalkan empat metrik audit struktural:
\begin{align}
\mathrm{FVR} &= 1 - \frac{|\mathcal{D}_{\text{valid}}|}{N} \quad\text{(pelanggaran skema JSON ketat)}, \\
\mathrm{CFR} &= \frac{1}{2N}\sum_{i=1}^{N}\sum_{(L,R)\in\{(FL,FR),(RL,RR)\}} \mathbb{I}\big[\hat{y}_{i,L} = y_{i,R} \land \hat{y}_{i,R} = y_{i,L} \land y_{i,L} \neq y_{i,R}\big], \\
\mathrm{FOHR} &= \frac{\sum_{i,k}\mathbb{I}[\hat{y}_{i,k}=1 \land y_{i,k}=0]}{\sum_{i,k}\mathbb{I}[y_{i,k}=0]}, \qquad
\mathrm{IoU}_k(b^*, M_k) = \frac{|\mathrm{Mask}(b^*) \cap M_k|}{|\mathrm{Mask}(b^*) \cup M_k| + \epsilon}.
\end{align}

\section{Penemuan Utama: Specialist--Foundation Crossover}
Tabel~\ref{tab:book_p2_main} dan Gambar~\ref{fig:book_p2_cross} mengungkap fenomena \textbf{Specialist--Foundation Crossover} yang sangat tajam:

\begin{table}[htbp]
\centering
\caption{Perbandingan empiris lintas-paradigma pada split bebas kebocoran identik (RTX 3050 4\,GB). Seluruh model adaptif dilatih terpisah ketat pada split latih masing-masing protokol.}
\label{tab:book_p2_main}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccccc}
\toprule
\textbf{Paradigma Model (Params)} & \textbf{T0 Acc} & \textbf{T0 F1} & \textbf{T0 Exact} & \textbf{T0 Occ.\ F1} & \textbf{T1 Unseen-Az} & \textbf{T2 Unseen-Top} & \textbf{T6-Heavy F1} \\
\midrule
\textbf{PA-SCAN v2 Full (7.64\,M)} & \textbf{97.29\%} & \textbf{0.9732} & \textbf{88.54\%} & \textbf{0.9353} & 0.4682 & 0.5068 & \textbf{0.9273} \\
ResNet-18 Scratch (11.18\,M) & 97.50\% & 0.9749 & 89.58\% & --- & 0.4982 & 0.3281 & --- \\
\midrule
CLIP ViT-B/32 Zero-Shot (151\,M) & 49.38\% & 0.5971 & 4.17\% & 0.6307 & 0.6128 & 0.5982 & 0.1047 \\
\textbf{CLIP ViT-B/32 Probe (151\,M)} & 68.96\% & 0.7500 & 9.38\% & 0.6840 & \textbf{0.6652} & \textbf{0.6680} & 0.6802 \\
\midrule
SmolVLM-500M Zero-Shot (508\,M) & 50.00\% & 0.0000 & 3.12\% & 0.0000 & 0.0000 & 0.0000 & 0.0000 \\
SmolVLM-500M LoRA SFT (508\,M) & 64.79\% & 0.5602 & 10.42\% & 0.4348 & 0.5837 & 0.5409 & 0.2598 \\
\bottomrule
\end{tabular}%
}
\end{table}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.98\textwidth]{figures/fig_p2_cross_paradigm_crossover.png}
\caption{Bukti visual \textbf{Specialist--Foundation Crossover}: (a) PA-SCAN v2 mendominasi T0 dan derau berat T6-Heavy, tetapi CLIP Probe dan SmolVLM LoRA berbalik unggul jauh pada sudut pandang global belum terlihat (T1 \& T2); (b) konsistensi struktural 5-komponen tepat (88,54\%) dan oklusi mikro (0,9353) hanya dikuasai PA-SCAN v2.}
\label{fig:book_p2_cross}
\end{figure}

Tiga pelajaran penting dari audit halusinasi, grounding, dan cascade (Gambar~\ref{fig:book_p2_hall} dan Gambar~\ref{fig:book_p2_cost}):
\begin{enumerate}
    \item \textbf{Halusinasi Kiralitas \& Skema VLM:} SmolVLM-500M Zero-Shot mengalami \textbf{100\% FVR} (meniru tanda kutip tunggal contoh prompt sehingga gagal parse JSON). Adaptasi LoRA bebas bocor memangkas FVR menjadi \textbf{0,00\%}, tetapi masih mengalami \textbf{10,68\%} (T1) dan \textbf{10,55\%} (T2) \emph{SO(2) chirality flips} (terbalik kiri--kanan), sementara CLIP Zero-Shot menderita \textbf{77,50\%--90,94\% FOHR}. Sebaliknya, PA-SCAN v2 mencetak \textbf{0,00\% CFR} pada T0 dan T6-Heavy.
    \item \textbf{Kegagalan \emph{Coarse-Box} Grounding DINO:} Meskipun Grounding DINO menembakkan kotak deteksi pada $100\%$ frame ($1775\text{ ms}$, $828{,}5\text{ MB}$ VRAM), kotaknya membungkus seluruh bodi mobil alih-alih pintu artikulasi sehingga hanya mencapai \textbf{4,41\% mIoU} ($0{,}0\%$ Hit@0.5 dan $0{,}0\%$ Hit@0.25) melawan masker \emph{counterfactual} $M_k$.
    \item \textbf{Component-Selective Cascade vs.\ Full-Frame Override:} PA-SCAN v2 berjalan \textbf{277,5$\times$ lebih cepat} dari SmolVLM LoRA ($6{,}01\text{ ms}$ vs.\ $1667{,}7\text{ ms}$) dan \textbf{25,3$\times$ lebih hemat VRAM} ($48{,}46\text{ MB}$ vs.\ $1226\text{ MB}$). Pada cascade empiris T0, mengeskalasi $\alpha = 0{,}10$ frame tersulit dengan \emph{Component-Selective Override} menaikkan akurasi menjadi \textbf{97,50\%} ($0{,}9747$ F1, oklusi $0{,}9353 \to 0{,}9375$), sedangkan \emph{Full-Frame Override} justru menjatuhkan F1 seketika ($0{,}9732 \to 0{,}9536$).
\end{enumerate}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.98\textwidth]{figures/fig_p2_hallucination_grounding.png}
\caption{(a) Audit FVR, CFR, dan FOHR pada T0. (b) Audit lokalisasi spasial melawan masker $M_k$: Grounding DINO hanya 4,41\% mIoU vs.\ 85,61\% Energy-in-Mask pada PA-SCAN v2.}
\label{fig:book_p2_hall}
\end{figure}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.98\textwidth]{figures/fig_p2_cascade_frontier.png}
\caption{(a) Sapuan empiris Visibility-Gated Cascade ($\alpha \in [0,1]$) pada T0. (b) Frontier log-log latensi vs.\ penggunaan VRAM di RTX 3050 4\,GB.}
\label{fig:book_p2_cost}
\end{figure}

% =============================================================================
% BAB 6: PAPER 3 — SYNCTWIN-VISION (SISTEM REAL-TIME & DIGITAL TWIN)
% =============================================================================
\chapter[Paper 3: SyncTwin-Vision Real-Time]{Paper 3: SyncTwin-Vision --- Rekayasa Sistem Streaming Real-Time}
\label{ch:paper3}

\begin{intisari}[Intisari Bab 6]
Bab ini membedah \textbf{Paper 3} (\texttt{cs.CV / cs.DC}): bagaimana menjembatani model visi statis menjadi sistem sinkronisasi \emph{real-time} ke Digital Twin 3D yang tahan banting terhadap tiga musuh produksi---kedipan status orbital ($>240$ flips/menit), kontensi/kebocoran multi-klien, serta pergeseran posisi dan zoom kamera.
\end{intisari}

\section{Arsitektur 6-Tahap End-to-End dan Kontrak Keamanan Produksi}
Setiap frame video $I_t$ mengalir melalui enam tahap deterministik (Gambar~\ref{fig:book_p3_sys}) dengan anggaran latensi total:
\begin{equation}
T_{\text{E2E}} = T_{\text{cap}} + T_{\text{dec}} + T_{\text{roi}} + T_{\text{inf}} + T_{\text{hyst}} + T_{\text{ws}}.
\end{equation}
Di sisi keamanan dan keandalan layanan, SyncTwin-Vision menegakkan empat kontrak invarian (terverifikasi 8/8 lulus pengujian regresi otomatis):
\begin{enumerate}[nosep]
    \item \textbf{Isolasi \texttt{SessionStateStore} per \texttt{vehicle\_id}:} Setiap koneksi WebSocket memiliki buffer probabilitas dan status histeresis terisolasi serta dibersihkan otomatis saat putus koneksi ($0{,}00\%$ kontaminasi lintas kendaraan).
    \item \textbf{Fail-Closed HTTP 503 \& CORS Allowlist:} Tidak menggunakan wildcard CORS dan menolak permintaan inferensi dengan HTTP \texttt{503} apabila bobot model belum termuat.
    \item \textbf{Least-Privilege Browser Capture (Chrome MV3):} Menghapus izin luas \texttt{<all\_urls>}, mengecualikan tab dashboard untuk mencegah \emph{infinite feedback loop}, dan membatalkan timer \emph{reconnect} secara deterministik.
    \item \textbf{Semantik Terpadu Probabilitas vs.\ Keyakinan:} Setiap paket telemetri memisahkan raw $p_{t,k} = P(\text{OPEN})$ dari $c_{t,k}$ di bawah aturan tunggal $\ge \tau_k^*$.
\end{enumerate}

\begin{figure}[htbp]
\centering
@@TIKZ_P3_SYSTEM@@
\caption{Skematik sistem \textbf{SyncTwin-Vision} end-to-end dengan jalur isolasi \texttt{SessionStateStore}, umpan balik median berjalan \emph{Stream-Calibrated Adaptive ROI}, inferensi FP16 AMP \cite{micikevicius2018mixed}, blok \emph{Temporal Hysteresis} lengkap dengan kurva transfer pita mati $\Delta$, hingga telemetri Digital Twin 3D.}
\label{fig:book_p3_sys}
\end{figure}

\section{Dual-Threshold dan Visibility-Aware Temporal Hysteresis}
Mengadopsi prinsip pita mati histeresis klasik \cite{canny1986edge}, setiap sesi kendaraan menghitung rata-rata berjalan $W=3$ frame $\bar{p}_{t,k}$ dengan ambang buka dan tutup berjarak $\Delta = 0{,}16$ mengelilingi $\tau_k^*$:
\begin{equation}
\tau_{\text{open},k} = \min(\tau_k^* + \tfrac{\Delta}{2},\; 0.95), \qquad
\tau_{\text{close},k} = \max(\tau_k^* - \tfrac{\Delta}{2},\; 0.05).
\end{equation}
Mesin status \textbf{Visibility-Aware Hysteresis} memperbarui status terkonfirmasi $s_{t,k} \in \{0,1\}$ sebagai:
\begin{equation}
s_{t,k} =
\begin{cases}
s_{t-1,k}, & \text{jika } \hat{v}_{t,k} < v_{\min} \;\land\; |\bar{p}_{t,k} - 0.5| < \delta_{\text{conf}} \;\;(\text{tahan oklusi ambigu}),\\
1, & \text{jika } \bar{p}_{t,k} \ge \tau_{\text{open},k},\\
0, & \text{jika } \bar{p}_{t,k} \le \tau_{\text{close},k},\\
s_{t-1,k}, & \text{selainnya (tahan pita mati)}.
\end{cases}
\end{equation}
Di bawah derau Gaussian $\eta_t \sim \mathcal{N}(0, \sigma_p^2)$ tepat di batas keputusan, probabilitas kedipan palsu per frame terikat secara eksponensial oleh fungsi distribusi normal kumulatif $\Phi(\cdot)$:
\begin{equation}
P_{\text{flip}}^{\text{hyst}} \le 1 - \Phi\!\left(\frac{\Delta\sqrt{W}}{2\sigma_p}\right).
\end{equation}
Untuk $\Delta = 0{,}16, W=3, \sigma_p = 0{,}04$, rasio $\Delta\sqrt{W}/(2\sigma_p) = 3{,}46$ menekan probabilitas kedipan batas dari $50\%$ turun menjadi hanya \textbf{0,027\%}, dengan lag transisi terikat oleh $\Delta t_{\text{lag}} \le (\lfloor W/2 \rfloor + \lceil \Delta/(2m) \rceil)\Delta t$.

\section{Stream-Calibrated Adaptive ROI: Mengatasi Kerapuhan CoordConv}
Pergeseran dudukan kamera atau perubahan zoom menghasilkan transformasi kesebangunan 2D $\mathbf{u}' = s(\mathbf{u}-\mathbf{c}_0) + \mathbf{c}_0 + \boldsymbol{\delta}$. Menariknya, eksperimen Paper 3 mengungkap jebakan geometris penting: \textbf{pemotongan adaptif per-frame tunggal justru menghancurkan akurasi CoordConv} (turun dari $0{,}9732$ ke $0{,}5232$ F1 bahkan pada video normal!) karena saat mobil berputar $360^\circ$ dengan pintu terbuka asimetris, titik tengah siluet sesaat berosilasi $\pm 15$--$35\text{ px}$ dan mengacaukan kanal koordinat $(X,Y)$.

Solusinya adalah \textbf{Stream-Calibrated Adaptive ROI} tanpa label dan tanpa \emph{pose oracle}: dengan membandingkan median berjalan kotak foreground sepanjang stream terhadap referensi tak berlabel $(c_x^{\text{ref}}, c_y^{\text{ref}}, d^{\text{ref}})$ dari split latih, variasi asimetri sudut saling meniadakan dan parameter kamera pulih secara eksak:
\begin{align}
\hat{s} &= \mathrm{Clip}_{[0.65, 1.40]}\!\left(\frac{\mathrm{median}_t\sqrt{w_t^2 + h_t^2}}{d^{\text{ref}}}\right), \\
\widehat{\Delta x} &= \mathrm{median}_t(c_{x,t}) - \Big(\hat{s}\big(c_x^{\text{ref}} - \tfrac{W}{2}\big) + \tfrac{W}{2}\Big), \quad
\widehat{\Delta y} = \mathrm{median}_t(c_{y,t}) - \Big(\hat{s}\big(c_y^{\text{ref}} - \tfrac{H}{2}\big) + \tfrac{H}{2}\Big).
\end{align}

\section{Hasil Empiris Skala Konkurensi, Stabilitas Temporal, dan Pemulihan Drift}
Ringkasan tiga tolok ukur empiris Paper 3 pada NVIDIA RTX 3050 (Gambar~\ref{fig:book_p3_conc}--\ref{fig:book_p3_roi}):
\begin{enumerate}
    \item \textbf{Konkurensi Multi-Klien \& Isolasi Sesi (Gambar~\ref{fig:book_p3_conc}):} 1 stream mencapai \textbf{12,76 ms} median E2E (\textbf{71,4 FPS}, melampaui target 60 FPS / 16,67 ms) dalam $64{,}34\text{ MB}$ VRAM. Pada 4 klien serentak, throughput agregat memuncak pada \textbf{93,1 FPS} ($91{,}02\text{ MB}$ VRAM), 8 klien tetap di $125{,}82\text{ MB}$ ($3{,}1\%$ dari 4\,GB), dan audit lintas-sesi mencatat \textbf{0,00\% kontaminasi} ($0/576$ frame tercampur).
    \item \textbf{Stabilitas Stream Orbital $360^\circ$ (Gambar~\ref{fig:book_p3_hyst}):} Pada stream berderau ($\sigma_{\text{img}}=0{,}10, \sigma_p=0{,}04$), \emph{Dual-Threshold Hysteresis} ($\Delta=0{,}16$) menekan laju kedipan palsu sebesar \textbf{3,85$\times$} ($240{,}6 \to 62{,}5\text{ flips/min}$) sekaligus menaikkan TEM ($90{,}28\% \to 92{,}36\%$) dengan lag hanya $39{,}2\text{ ms}$. \emph{Visibility-Aware Hysteresis} mencapai reduksi maksimum \textbf{4,28$\times$} ($56{,}25\text{ flips/min}$) pada lag $54{,}9\text{ ms}$.
    \item \textbf{Pemulihan Pergeseran \& Zoom Kamera (Gambar~\ref{fig:book_p3_roi}):} Sementara ROI statis ambruk ke $0{,}2681$--$0{,}5495$ F1 dan adaptasi per-frame macet di $0{,}3759$--$0{,}5232$ F1, \emph{Stream-Calibrated Adaptive ROI} memulihkan \textbf{0,9732 F1} ($88{,}54\%$ Exact) pada translasi $+24/+48\text{ px}$ \& zoom-out $0{,}85\times$, \textbf{0,9672 F1} pada zoom-in $1{,}15\times$, dan \textbf{0,9585 F1} ($83{,}33\%$ Exact) pada kombinasi shift + zoom---\textbf{lonjakan $+0{,}4177$ hingga $+0{,}7051$ Macro-F1} tanpa label apa pun.
\end{enumerate}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.98\textwidth]{figures/fig_p3_concurrency_scaling.png}
\caption{Skala konkurensi multi-klien SyncTwin-Vision pada RTX 3050: (a) latensi median/p95 dan puncak throughput agregat $93{,}1\text{ FPS}$ pada 4 klien; (b) pertumbuhan VRAM linear ($\le 125{,}8\text{ MB}$) dengan $0/576$ kontaminasi sesi.}
\label{fig:book_p3_conc}
\end{figure}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.98\textwidth]{figures/fig_p3_hysteresis_tradeoff.png}
\caption{Analisis temporal stream orbital $360^\circ$: (a) penekanan SFR $3{,}85\times$--$4{,}28\times$ pada stream berderau; (b) frontier Pareto stabilitas vs.\ lag transisi.}
\label{fig:book_p3_hyst}
\end{figure}

\begin{figure}[htbp]
\centering
\includegraphics[width=0.98\textwidth]{figures/fig_p3_adaptive_roi_recovery.png}
\caption{Pemulihan Macro-F1 dan Exact Match oleh \emph{Stream-Calibrated Adaptive ROI} (+0,4177 hingga +0,7051 F1) di bawah translasi, zoom, dan kombinasi pergeseran kamera.}
\label{fig:book_p3_roi}
\end{figure}

% =============================================================================
% BAB 7: SINTESIS LINTAS-TIGA-PAPER & MATRIKS KEPUTUSAN
% =============================================================================
\chapter[Sintesis \& Matriks Keputusan]{Sintesis Lintas-Paper dan Matriks Keputusan Teknis}
\label{ch:synthesis}

\begin{intisari}[Intisari Bab 7]
Bab ini menyatukan ketiga paper dalam satu tabel komparatif terpadu dan memberikan panduan praktis bagi insinyur maupun peneliti tentang kapan harus memilih masing-masing komponen dari program riset ini.
\end{intisari}

\section{Perbandingan Menyeluruh Ketiga Paper arXiv}
Tabel~\ref{tab:book_3papers} merangkum perbedaan fokus, metode, angka puncak terverifikasi, dan audiens dari seluruh trilogi paper Anda.

\begin{table}[htbp]
\centering
\caption{Matriks sintesis tiga paper arXiv yang dibangun dari program riset terpadu.}
\label{tab:book_3papers}
\renewcommand{\arraystretch}{1.18}
\resizebox{\textwidth}{!}{%
\begin{tabular}{>{\bfseries}p{2.4cm} p{4.2cm} p{4.4cm} p{4.4cm}}
\toprule
Dimensi & Paper 1: PA-SCAN v2 & Paper 2: Specialist vs.\ VLM & Paper 3: SyncTwin-Vision \\
\midrule
Kategori arXiv & \texttt{cs.CV} & \texttt{cs.CV} / \texttt{cs.AI} & \texttt{cs.CV} / \texttt{cs.DC} \\
Fokus Utama & Desain arsitektur CNN kustom, kalibrasi, \& explainability kausal. & Audit lintas-paradigma 4 model (CNN, CLIP, VLM, Grounding) \& cascade. & Rekayasa sistem streaming real-time, histeresis temporal, \& drift ROI. \\
Inovasi Inti & Unit-Centered CBAM, Zero-Init FiLM, PartAttn + Counterfactual Mask. & Diagnostik FVR/CFR/FOHR/mIoU, \emph{Crossover}, Component-Selective Cascade. & \texttt{SessionStateStore}, Visibility-Aware Hysteresis, Stream-Calibrated ROI. \\
Angka Puncak Terverifikasi & 98.12\% Acc (E6), 90.62\% Exact, 0.0190 ECE, 85.61\% Mask, $799.6\times$ Causal. & PA-SCAN 88.54\% Exact (6.01\,ms); CLIP $+19.7\%$ T1 / $+16.1\%$ T2; Cascade 97.50\%. & 12.76\,ms E2E (71.4 FPS), 93.1 FPS (4-str), $3.85$--$4.28\times$ flicker cut, 0.973 F1 drift fix. \\
Target Jurnal Lanjutan & \emph{Image and Vision Computing} (Elsevier) / IEEE T-ITS. & \emph{Transactions on Machine Learning Research} (TMLR). & \emph{Machine Vision and Applications} (Springer) / IEEE IoT-J. \\
\bottomrule
\end{tabular}%
}
\end{table}

\section{Panduan Praktis Pemilihan Arsitektur di Produksi}
Berdasarkan seluruh bukti empiris Bab 3--6, aturan keputusan praktisnya sangat jelas:
\begin{itemize}
    \item \textbf{Gunakan PA-SCAN v2 murni} bila kamera berada dalam amplop sudut pandang terkalibrasi (misalnya ruang inspeksi otomotif atau simulator 3D), membutuhkan latensi $<10\text{ ms}$, VRAM $<50\text{ MB}$, akurasi 5-komponen eksak tinggi, dan bebas halusinasi kiri--kanan ($0{,}00\%$ CFR).
    \item \textbf{Tambahkan CLIP ViT-B/32 Linear Probe / Hybrid Cascade} bila sistem sewaktu-waktu menerima sudut kamera global yang benar-benar belum pernah dilatih (\textbf{T1/T2}) dan anggaran latensi mengizinkan $\approx 20\text{ ms}$ ($+13{,}8\text{ ms}$ CLIP) dengan VRAM $\approx 640\text{ MB}$. Hindari VLM generatif \emph{zero-shot} tanpa adaptasi LoRA atau \emph{constrained decoding} karena $100\%$ FVR dan bias halusinasi terbuka.
    \item \textbf{Aktifkan SyncTwin-Vision (Histeresis $\Delta=0{,}16$ + Stream-Calibrated Adaptive ROI)} pada setiap implementasi video streaming kontinu agar tampilan Digital Twin 3D bebas kedipan dan tahan terhadap getaran, pergeseran dudukan kamera, serta perubahan zoom.
\end{itemize}

% =============================================================================
% BAB 8: BATASAN JUJUR & PETA JALAN RISET LANJUTAN
% =============================================================================
\chapter[Batasan \& Peta Jalan Riset]{Batasan Jujur dan Peta Jalan Riset Lanjutan}
\label{ch:limitations}

\begin{intisari}[Intisari Bab 8]
Kejujuran ilmiah adalah kekuatan terbesar di hadapan reviewer internasional. Bab ini merangkum secara transparan lima batasan penelitian saat ini dan merumuskan peta jalan teknis untuk fase riset berikutnya (\textbf{Protokol T3}).
\end{intisari}

\begin{integritas}[Lima Batasan yang Wajib Dinyatakan Secara Jujur]
\begin{enumerate}[nosep]
    \item \textbf{Mesh Kendaraan 3D Tunggal (Batas T3):} Seluruh 768 render kanonis berasal dari satu model SUV 3D. Oleh sebab itu, generalisasi ke tipe bodi kendaraan lain (sedan, hatchback, MPV) dan foto dunia nyata (\textbf{Protokol T3}) \emph{belum diklaim} dalam ketiga paper ini.
    \item \textbf{Ekstrapolasi Zero-Shot CNN dari Nol (T1/T2):} Meskipun PA-SCAN v2 mengalahkan ResNet-18 sebesar $+17{,}87\%$ F1 pada T2, skor absolut $0{,}4682$ (T1) dan $0{,}5068$ (T2) membuktikan CNN dari nol tetap bergantung pada cakupan sudut pandang saat pelatihan.
    \item \textbf{Skala VLM 500M pada GPU 4\,GB:} Agar seluruh pelatihan LoRA dan evaluasi berjalan penuh tanpa angka kosong pada RTX 3050 4\,GB, Paper 2 mengevaluasi SmolVLM-500M alih-alih VLM 3B--7B seperti PaliGemma-3B \cite{beyer2024paligemma} atau Qwen2.5-VL.
    \item \textbf{Asumsi Latar Studio pada Ekstraktor Foreground:} Ekstraktor morfologis di Paper 3 mengasumsikan latar seragam/tersegmentasi; untuk jalan raya penuh objek, kotak foreground harus diganti detektor kendaraan ringan sambil tetap mempertahankan rumus median berjalan yang sama.
    \item \textbf{Kebijakan Source Code Tertutup Sementara:} Sesuai keputusan penulis, seluruh source code tidak dipublikasikan ke repositori publik saat rilis arXiv awal, melainkan tersedia melalui permintaan email ke \texttt{afidz.ulinnuha@omniateknologi.com}.
\end{enumerate}
\end{integritas}

\section{Peta Jalan Riset Fase Berikutnya (Menuju Protokol T3 \& Dunia Nyata)}
\begin{enumerate}
    \item \textbf{Domain Randomization Multi-Mesh \cite{tobin2017domain}:} Merender 5--10 model bodi kendaraan berbeda (sedan, MPV, hatchback, pickup, SUV) dengan variasi warna cat, pencahayaan HDRI, bayangan lantai, dan tekstur latar untuk menembus Protokol \textbf{T3}.
    \item \textbf{Kalibrasi Sim-to-Real dengan Data Lapangan:} Mengumpulkan rekaman kamera nyata ruang pamer/inspeksi kendaraan berpasangan dengan ground-truth status pintu untuk mengukur celah \emph{sim-to-real} secara objektif.
    \item \textbf{Skalabilitas VLM 3B--7B QLoRA Multi-GPU \cite{dettmers2023qlora}:} Menjalankan protokol bebas bocor Paper 2 pada PaliGemma-3B dan Qwen2.5-VL-7B untuk menguji apakah \emph{chirality flip} ($10{,}6\%$) berkurang pada VLM berkapasitas besar.
    \item \textbf{Kompilasi Edge ONNX / TensorRT:} Mengekspor PA-SCAN v2 ke FP16/INT8 TensorRT untuk menargetkan $<2\text{ ms}$ pada perangkat tertanam otomotif (Jetson Orin Nano).
\end{enumerate}

% =============================================================================
% BAB 9: PANDUAN PUBLIKASI ARXIV & STRATEGI JURNAL
% =============================================================================
\chapter[Panduan Publikasi arXiv]{Panduan Praktis Publikasi arXiv dan Strategi Jurnal}
\label{ch:submission}

\begin{intisari}[Intisari Bab 9]
Bab ini menyajikan langkah operasional konkret untuk mengunggah ketiga paper Anda ke akun arXiv terverifikasi (\texttt{afidz.ulinnuha@omniateknologi.com}) dengan mematuhi batas kuota bulanan arXiv, diikuti strategi pengajuan ke jurnal internasional bereputasi.
\end{intisari}

\section{Strategi Urutan Upload Sesuai Kuota arXiv}
Berdasarkan status akun arXiv Anda yang sudah terverifikasi, arXiv membatasi maksimal \textbf{2 submisi paper baru per bulan kalender}. Dengan tiga naskah yang seluruhnya sudah bersih dari tautan GitHub, bebas peringatan \LaTeX{}, dan menggunakan diagram vektor \texttt{TikZ}, jadwal pengajuan optimalnya adalah:
\begin{itemize}
    \item \textbf{Bulan 1 --- Gelombang Pertama (2 Paper):}
    \begin{enumerate}[nosep]
        \item \textbf{Paper 1 (\texttt{cs.CV}):} \emph{PA-SCAN v2} --- sebagai fondasi arsitektur utama agar bisa langsung dikutip oleh Paper 2 dan Paper 3.
        \item \textbf{Paper 2 (\texttt{cs.CV}, cross-list \texttt{cs.AI}):} \emph{Small Specialists vs.\ Open-Weight VLMs} --- topik paling hangat di komunitas visi/VLM untuk membangun visibilitas sitasi cepat.
    \end{enumerate}
    \item \textbf{Bulan 2 --- Gelombang Kedua (1 Paper):}
    \begin{enumerate}[nosep]
        \item \textbf{Paper 3 (\texttt{cs.CV}, cross-list \texttt{cs.DC}):} \emph{SyncTwin-Vision} --- melengkapi trilogi pada sisi rekayasa sistem \emph{real-time} Digital Twin (dapat sekaligus menyertakan nomor ID arXiv Paper 1 dan Paper 2 di daftar pustaka!).
    \end{enumerate}
\end{itemize}

\section{Daftar Periksa Sebelum Klik Submit di arXiv}
\begin{enumerate}[nosep]
    \item Unggah arsip sumber \texttt{*\_upload.tar.gz} (berisi \texttt{main.tex}, \texttt{main.bbl}, \texttt{references.bib}, dan folder \texttt{figures/}---jangan unggah PDF langsung karena arXiv mewajibkan sumber \TeX{}).
    \item Pastikan nama penulis (\textbf{Afidz Ulinnuha}), afiliasi (\textbf{Independent Researcher, Indonesia}), dan email (\texttt{afidz.ulinnuha@omniateknologi.com}) konsisten antara metadata formulir web arXiv dan halaman 1 PDF pratinjau AutoTeX.
    \item Periksa pratinjau PDF hasil kompilasi AutoTeX arXiv khususnya pada Halaman 3 (diagram vektor \texttt{TikZ} Figure 1) dan seluruh tabel hasil.
    \item Pastikan tidak ada tautan repositori pribadi yang bocor; pembaca yang tertarik akan menghubungi Anda langsung lewat email untuk meminta akses source code.
\end{enumerate}

% =============================================================================
% LAMPIRAN A: GLOSARIUM ISTILAH A--Z
% =============================================================================
\appendix
\chapter[Glosarium A--Z]{Glosarium Istilah Penelitian dari A sampai Z}
\label{app:glossary}

Bagian ini merangkum istilah kunci yang muncul di ketiga paper secara alfabetis dari \textbf{A} hingga \textbf{Z} agar mudah dipahami dan dijelaskan kembali dalam diskusi maupun presentasi akademis.

{\renewcommand{\arraystretch}{1.15}
\begin{longtable}{>{\raggedright\arraybackslash\bfseries\color{navy}}p{4.1cm} p{10.6cm}}
\toprule
Istilah (A--Z) & Penjelasan Ringkas dalam Konteks Riset Ini \\
\midrule
\endfirsthead
\toprule
Istilah (A--Z) & Penjelasan Ringkas dalam Konteks Riset Ini \\
\midrule
\endhead
\bottomrule
\endfoot
Ablation Study & Pengujian sistematis dengan mengaktifkan atau mematikan satu modul arsitektur pada satu waktu (E0--E9) guna membuktikan kontribusi nyata setiap komponen secara ortogonal. \\
Adaptive ROI (Stream-Calibrated) & Metode kompensasi pergeseran dan zoom kamera tanpa label di Paper 3 menggunakan median berjalan kotak foreground untuk menjaga keselarasan kanal CoordConv ($0{,}9585$--$0{,}9732$ F1). \\
AMP (FP16) & \emph{Automatic Mixed Precision}: eksekusi inferensi GPU dalam presisi 16-bit untuk mempercepat komputasi dan menghemat VRAM tanpa mengorbankan akurasi \cite{micikevicius2018mixed}. \\
Brier Score & Metrik kalibrasi probabilitas berbasis rata-rata galat kuadrat antara probabilitas terprediksi $p_k$ dan label biner $y_k$ (lebih rendah lebih baik; E6 mencapai $0{,}0172$). \\
Causal Deletion Ratio ($\rho_{\text{causal}}$) & Rasio penurunan probabilitas \texttt{OPEN} saat piksel pintu dihapus vs.\ saat piksel latar seluas sama dihapus ($799{,}6\times$ pada PA-SCAN v2). \\
CBAM (Unit-Centered) & \emph{Convolutional Block Attention Module} yang pusat gerbang Sigmoid-nya digeser ke $0{,}5 + \sigma(0) = 1{,}0$ agar menghilangkan atenuasi varians $16\times$ saat pelatihan dari nol. \\
CFR ($SO(2)$ Chirality Flip Rate) & Laju kesalahan VLM/model ketika mendeteksi pintu terbuka namun tertukar sisi kiri vs.\ kanan (FL$\leftrightarrow$FR atau RL$\leftrightarrow$RR); PA-SCAN v2 $0{,}00\%$, SmolVLM LoRA $10{,}68\%$ di T1. \\
CLIP ViT-B/32 & Model fondasi \emph{dual-encoder} kontrastif ($151\text{M}$) \cite{radford2021clip}; representasi bekunya unggul $+19{,}70\%$ (T1) dan $+16{,}12\%$ (T2) di sudut belum pernah dilihat. \\
CoordConv & Penyisipan dua kanal koordinat Kartesius $(X,Y) \in [-1,1]^2$ ke citra RGB masukan agar jaringan konvolusi sadar posisi spasial absolut \cite{liu2018coordconv}. \\
Counterfactual Part Mask ($M_k$) & Masker biner $14\times 14$ / $224\times 224$ yang diekstrak dari selisih piksel \texttt{float32} $L_\infty$ antara pasangan render identik yang hanya berbeda pada status komponen $k$. \\
Deadband ($\Delta$) & Zona penyangga di sekitar ambang keputusan ($\Delta = 0{,}16$) pada histeresis temporal agar fluktuasi derau kecil tidak memicu pergantian status buka/tutup berulang. \\
Digital Twin (Mobility) & Replika virtual 3D kendaraan yang status komponen fisiknya disinkronkan secara \emph{real-time} dari aliran kamera \cite{wang2022mobility}. \\
Disentangled Heads & Lima cabang klasifikasi MLP independen (masing-masing untuk FL, FR, RL, RR, dan hood) yang memproses fitur global termodulasi FiLM digabung fitur atensi part lokal. \\
ECE (Expected Calibration Error) & Selisih rata-rata berbobot antara tingkat keyakinan probabilitas model dan akurasi aktual pada 10 bin \cite{guo2017calibration} (E6 mencapai $0{,}0190$). \\
Energy-in-Mask ($E_{\text{mask}}$) & Proporsi energi peta atribusi/atensi yang jatuh tepat di dalam masker komponen ground-truth ($85{,}61\%$ pada PA-SCAN v2 vs.\ $22{,}49\%$ pada Stage-5 Grad-CAM). \\
Exact 5-Component Match & Persentase citra di mana \textbf{kelima} komponen kendaraan sekaligus diprediksi $100\%$ benar tanpa satu pun bit yang keliru (E6 mencapai $90{,}62\%$). \\
FiLM (Zero-Initialized) & \emph{Feature-wise Linear Modulation} \cite{perez2018film} terkondisi pose kamera dengan inisialisasi nol sehingga turunan Jacobian Epoch-0 bernilai tepat matriks identitas $\mathbf{I}$. \\
FOHR (False-Open Hallucination) & Proporsi komponen yang sebenarnya tertutup ($y_k=0$) namun salah diprediksi terbuka ($\hat{y}_k=1$); CLIP Zero-Shot mencapai $77{,}50\%$--$90{,}94\%$. \\
FVR (Format Violation Rate) & Persentase keluaran VLM generatif yang melanggar skema JSON ketat 5-kunci; SmolVLM Zero-Shot $100{,}0\%$, turun ke $0{,}00\%$ pasca LoRA. \\
GAP (Global Average Pooling) & Operasi perataan spasial menjadi $1\times 1$ yang bersifat invarian translasi sehingga menghancurkan pemetaan pintu kiri/kanan pada kendaraan berputar. \\
GMACs & \emph{Giga Multiply-Accumulate Operations}: ukuran beban komputasi teoritis per satu kali inferensi ($0{,}867$--$0{,}875$ GMACs pada PA-SCAN v2). \\
Grad-CAM & Metode visualisasi gradien konvolusional klasik \cite{selvaraju2017gradcam} yang dijadikan tolok ukur pembanding terhadap \emph{Component Spatial Attention}. \\
Grounding DINO & Detektor \emph{open-vocabulary} berbasis Swin-T ($172\text{M}$) \cite{liu2024groundingdino} yang terbukti mengalami \emph{coarse whole-vehicle box collapse} ($4{,}41\%$ mIoU) pada sub-bagian pintu. \\
Hysteresis (Temporal) & Mesin status berambang ganda ($\tau_{\text{open}}, \tau_{\text{close}}$) yang menekan kedipan status orbital hingga $3{,}85\times$--$4{,}28\times$ pada Paper 3 \cite{canny1986edge}. \\
Hyper-Cube ($2^5 = 32$) & Ruang kombinasi biner lengkap lima komponen independen sehingga tidak ada bias korelasi antar-pintu. \\
Label Smoothing ($\epsilon=0.03$) & Regularisasi target biner $y_k^{\text{smooth}} = (1-\epsilon)y_k + 0.5\epsilon$ untuk mencegah \emph{overconfidence} dan memperbaiki kalibrasi \cite{muller2019labelsmoothing}. \\
Leak-Free 3-Way Split & Pemisahan train/val/test yang saling lepas ketat berdasarkan \texttt{source\_id} sehingga salinan augmentasi tidak pernah bocor ke validasi atau uji. \\
LoRA / QLoRA & Adaptasi parameter-efisien peringkat rendah ($r=16, \alpha=32$) untuk menyetel VLM dengan melatih $<1\%$ bobot \cite{hu2022lora,dettmers2023qlora}. \\
Macro-F1 & Rata-rata harmonik presisi dan recall yang dihitung terpisah per komponen lalu dirata-ratakan sama bobotnya. \\
Micro-Scale Self-Occlusion & Fenomena pintu sisi jauh terhalang bodi kendaraan sehingga perubahan visualnya hanya $0{,}91\%$--$1{,}15\%$ dari total piksel crop. \\
OOD (Out-of-Distribution, T6) & Pengujian ketahanan terhadap korup visual yang tidak dilatih (derau Gaussian, kecerahan ekstrem, blur, pergeseran spasial). \\
PA-SCAN v2 & \emph{Pose-Aware Spatial \& Component Attention Network v2}: arsitektur CNN spesialis $7{,}64\text{M}$ yang menjadi kontribusi utama Paper 1. \\
Pareto Efficiency Frontier & Kurva batas optimal antara biaya (parameter/latensi/VRAM) dan kualitas (akurasi/F1) di mana tidak ada model lain yang lebih baik pada kedua sumbu sekaligus. \\
Predicted-Class Confidence ($c_k$) & Keyakinan terhadap kelas yang diprediksi ($p_k$ jika OPEN, $1-p_k$ jika CLOSED), selalu berada di $[0.5, 1.0]$ dan dibedakan tegas dari $P(\text{OPEN})$. \\
Response-Only Loss Masking & Teknik pelatihan VLM SFT yang hanya menghitung kerugian pada token jawaban asisten agar model tidak menghafal teks prompt. \\
ROI (\texttt{full\_vehicle}) & Kotak potong terverifikasi $(0.24, 0.08, 0.76, 0.92)$ dengan $100{,}0\%$ retensi piksel objek dan penguatan kepadatan $2{,}29\times$. \\
Selective Classification & Strategi menolak (\emph{abstain}) prediksi dengan ketidakpastian/oklusi tertinggi untuk menekan risiko galat hingga $0{,}83\%$ \cite{geifman2017selective}. \\
SessionStateStore & Penyimpanan status temporal terisolasi per \texttt{vehicle\_id} di FastAPI SyncTwin-Vision yang menjamin $0{,}00\%$ kontaminasi lintas klien. \\
SFR (Spurious State-Flip Rate) & Jumlah pergantian status buka/tutup palsu per menit pada aliran video orbital kontinu (di luar konvergensi sah transisi fisik). \\
SmolVLM-500M-Instruct & Model VLM generatif terbuka $508\text{M}$ parameter \cite{marafioti2025smolvlm} yang dievaluasi zero-shot dan LoRA pada Paper 2. \\
Specialist--Foundation Crossover & Temuan inti Paper 2: CNN spesialis mendominasi in-grid T0 \& T6, tetapi representasi fondasi CLIP/VLM berbalik unggul pada sudut pandang baru T1 \& T2. \\
SyncTwin-Vision & Sistem sinkronisasi visual-ke-Digital-Twin \emph{real-time} end-to-end ($71{,}4$--$93{,}1\text{ FPS}$) yang menjadi kontribusi utama Paper 3. \\
T0 / T1 / T2 / T3 / T6 & Kode protokol uji: T0 (within-grid), T1 (unseen azimuth $90^\circ/270^\circ$), T2 (unseen top elevation), T3 (unseen vehicles/real-world future work), T6 (OOD corruptions). \\
TEM (Temporal Exact Match) & Persentase frame pada stream orbital kontinu di mana status 5 komponen terfilter tepat sama dengan ground-truth fisik. \\
Validation-Frozen Threshold ($\tau_k^*$) & Ambang keputusan per komponen yang dicari eksklusif di split validasi lalu dikunci permanen saat pengujian independen untuk menghilangkan bias seleksi. \\
Visibility-Gated Hybrid Cascade & Sistem routing dua-lapis yang meloloskan frame mudah melalui CNN cepat dan mengeskalasi hanya $\alpha$ frame teroklusi/ambigu ke model fondasi. \\
Zero-MI Split & Desain split berpasangan dengan $I(Y_k; \Theta) = 0$ sehingga sudut kamera tidak membocorkan probabilitas prior label pintu. \\
Zero-Shot & Evaluasi model fondasi langsung dari bobot pra-latih tanpa pelatihan ulang pada data tugas target. \\
\end{longtable}}

% =============================================================================
% DAFTAR PUSTAKA
% =============================================================================
\bibliographystyle{plainnat}
\bibliography{references}

\end{document}
"""
    return (
        tex.replace("@@TIKZ_PROGRAM_ROADMAP@@", TIKZ_PROGRAM_ROADMAP)
        .replace("@@TIKZ_P1_ARCH@@", TIKZ_P1_ARCH)
        .replace("@@TIKZ_P2_CASCADE@@", TIKZ_P2_CASCADE)
        .replace("@@TIKZ_P3_SYSTEM@@", TIKZ_P3_SYSTEM)
    )


def run_step(cmd: list[str], cwd: Path, label: str, allow_fail: bool = False):
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="latin-1", errors="ignore", timeout=120)
    if res.returncode != 0 and not allow_fail:
        print(f"--- {label} STDOUT ---\n{res.stdout[-2500:]}")
        print(f"--- {label} STDERR ---\n{res.stderr[-2500:]}")
        raise RuntimeError(f"{label} failed with exit code {res.returncode}")
    return res


def main():
    BOOK_DIR.mkdir(parents=True, exist_ok=True)
    BOOK_FIG_DIR.mkdir(parents=True, exist_ok=True)

    for fname in BOOK_FIGURES:
        src = FIG_SRC / fname
        if not src.exists():
            raise FileNotFoundError(f"Missing required figure for book: {src}")
        shutil.copy2(src, BOOK_FIG_DIR / fname)

    bib_path = BOOK_DIR / "references.bib"
    bib_path.write_text(UNIFIED_BIB.strip() + "\n", encoding="utf-8")

    tex_name = "monograf_riset_car_detection"
    tex_path = BOOK_DIR / f"{tex_name}.tex"
    tex_path.write_text(build_book_tex(), encoding="utf-8")

    # Compile full book: pdflatex -> bibtex -> pdflatex -> pdflatex
    run_step(["pdflatex", "--disable-installer", "-interaction=nonstopmode", f"{tex_name}.tex"], BOOK_DIR, "pdflatex-1", allow_fail=True)
    run_step(["bibtex", tex_name], BOOK_DIR, "bibtex", allow_fail=True)
    run_step(["pdflatex", "--disable-installer", "-interaction=nonstopmode", f"{tex_name}.tex"], BOOK_DIR, "pdflatex-2", allow_fail=True)
    res = run_step(["pdflatex", "--disable-installer", "-interaction=nonstopmode", f"{tex_name}.tex"], BOOK_DIR, "pdflatex-3", allow_fail=True)

    pdf_path = BOOK_DIR / f"{tex_name}.pdf"
    log_text = (BOOK_DIR / f"{tex_name}.log").read_text(encoding="utf-8", errors="ignore")
    undef_warns = [ln for ln in log_text.splitlines() if "Undefined" in ln or "undefined" in ln]
    err_lines = [ln for ln in log_text.splitlines() if ln.startswith("! ")]

    if not pdf_path.exists():
        raise RuntimeError("Book PDF was not generated.")

    print(
        f"BOOK PDF: {pdf_path} ({pdf_path.stat().st_size:,} bytes) | "
        f"LaTeX exit={res.returncode} | errors={len(err_lines)} | undef_warnings={len(undef_warns)}"
    )
    if err_lines:
        print("FIRST ERRORS:", err_lines[:5])
    if undef_warns:
        print("UNDEF WARNINGS:", undef_warns[:5])


if __name__ == "__main__":
    main()
