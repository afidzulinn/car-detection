"""
Rasterizes docs/figures/paper/*.svg to crisp 2x HiDPI PNGs (for Overleaf LaTeX \includegraphics)
and compiles docs/papers/paper_pascan_elsevier_print.html -> docs/papers/paper_pascan_elsevier.pdf
via Chrome Headless.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
PAPERS_DIR = ROOT_DIR / "docs" / "papers"
FIG_DIR = ROOT_DIR / "docs" / "figures" / "paper"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

SVG_DIMS = {
    "fig1_architecture_pascan_v2": (980, 340),
    "fig2_roi_and_ablation": (980, 295),
    "fig3_visibility_selective": (980, 285),
    "fig4_explainability_faithfulness": (980, 272),
}


def main():
    tmp_dir = Path(tempfile.mkdtemp(prefix="els_pdf_"))
    try:
        # 1. Rasterize each SVG to crisp 2x HiDPI PNG for Overleaf LaTeX compatibility
        for stem, (w, h) in SVG_DIMS.items():
            svg_path = FIG_DIR / f"{stem}.svg"
            png_path = FIG_DIR / f"{stem}.png"
            cmd = [
                str(CHROME),
                "--headless=new",
                "--disable-gpu",
                "--no-sandbox",
                "--force-device-scale-factor=2",
                f"--window-size={w},{h}",
                f"--user-data-dir={tmp_dir / stem}",
                f"--screenshot={png_path}",
                svg_path.as_uri(),
            ]
            subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=30)
            print(f"Rasterized PNG: {png_path} ({png_path.stat().st_size:,} bytes)")

        # 2. Compile Elsevier two-column PDF
        html_path = PAPERS_DIR / "paper_pascan_elsevier_print.html"
        pdf_path = PAPERS_DIR / "paper_pascan_elsevier.pdf"
        cmd_pdf = [
            str(CHROME),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--user-data-dir={tmp_dir / 'pdf'}",
            f"--print-to-pdf={pdf_path}",
            html_path.as_uri(),
        ]
        subprocess.run(cmd_pdf, check=True, capture_output=True, text=True, timeout=30)
        print(f"Compiled Elsevier PDF: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
