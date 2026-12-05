"""
Rasterizes Paper 2 & Paper 3 SVG architecture diagrams to 2x HiDPI PNGs
and compiles all 3 official publisher LaTeX packages using native MiKTeX
`pdflatex` + `bibtex`:
  1. docs/papers/submissions/paper1_elsevier_ivc/paper1_elsevier_ivc.pdf
  2. docs/papers/submissions/paper2_tmlr_vlm/paper2_tmlr_vlm.pdf
  3. docs/papers/submissions/paper3_springer_mva/paper3_springer_mva.pdf
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT_DIR / "docs" / "figures" / "paper"
SUBMISSIONS_DIR = ROOT_DIR / "docs" / "papers" / "submissions"
CHROME = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")

NEW_SVGS = [
    ("fig_p2_cascade_architecture", (980, 315), SUBMISSIONS_DIR / "paper2_tmlr_vlm" / "figures"),
    ("fig_p3_synctwin_system", (980, 305), SUBMISSIONS_DIR / "paper3_springer_mva" / "figures"),
]


def rasterize_new_svgs():
    tmp_dir = Path(tempfile.mkdtemp(prefix="sub_svg_"))
    try:
        for stem, (w, h), dst_fig_dir in NEW_SVGS:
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
            dst_fig_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(png_path, dst_fig_dir / png_path.name)
            print(f"Rasterized & copied: {dst_fig_dir / png_path.name} ({png_path.stat().st_size:,} bytes)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_step(cmd: list[str], cwd: Path, label: str, allow_fail: bool = False):
    res = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=240)
    if res.returncode != 0 and not allow_fail:
        print(f"[ERROR] {label} failed (code {res.returncode})", flush=True)
        tail = "\n".join((res.stdout + "\n" + res.stderr).splitlines()[-40:])
        print(tail, flush=True)
        raise RuntimeError(f"{label} failed")
    return res


def compile_latex_pkg(pkg_dir: Path, tex_stem: str, build_ins: str | None = None):
    print(f"\n=== Compiling {pkg_dir.name}/{tex_stem}.tex ===", flush=True)
    pdflatex_flags = ["pdflatex", "--enable-installer", "-interaction=nonstopmode"]
    if build_ins and (pkg_dir / build_ins).exists() and not (pkg_dir / "elsarticle.cls").exists():
        run_step(pdflatex_flags + [build_ins], pkg_dir, f"unpack {build_ins}")

    # Pass 1: pdflatex
    run_step(pdflatex_flags + [f"{tex_stem}.tex"], pkg_dir, f"{tex_stem} pass 1", allow_fail=True)
    # Pass 2: bibtex
    run_step(["bibtex", tex_stem], pkg_dir, f"{tex_stem} bibtex", allow_fail=True)
    # Pass 3 & 4: pdflatex twice to resolve cross-refs & citations
    run_step(pdflatex_flags + [f"{tex_stem}.tex"], pkg_dir, f"{tex_stem} pass 2", allow_fail=True)
    res = run_step(pdflatex_flags + [f"{tex_stem}.tex"], pkg_dir, f"{tex_stem} pass 3", allow_fail=True)

    pdf_path = pkg_dir / f"{tex_stem}.pdf"
    if not pdf_path.exists() or pdf_path.stat().st_size < 10_000:
        tail = "\n".join((res.stdout + "\n" + res.stderr).splitlines()[-50:])
        print(tail)
        raise RuntimeError(f"PDF not produced cleanly: {pdf_path}")

    log_txt = (pkg_dir / f"{tex_stem}.log").read_text(encoding="utf-8", errors="ignore")
    undef_refs = [ln for ln in log_txt.splitlines() if "Warning: Reference" in ln or "Warning: Citation" in ln]
    print(f"SUCCESS: {pdf_path} ({pdf_path.stat().st_size:,} bytes) | LaTeX exit={res.returncode} | undef_warnings={len(undef_refs)}")
    for w in undef_refs[:10]:
        print("  WARN:", w)


def main():
    rasterize_new_svgs()
    compile_latex_pkg(SUBMISSIONS_DIR / "paper1_elsevier_ivc", "paper1_elsevier_ivc", build_ins="elsarticle.ins")
    compile_latex_pkg(SUBMISSIONS_DIR / "paper2_tmlr_vlm", "paper2_tmlr_vlm")
    compile_latex_pkg(SUBMISSIONS_DIR / "paper3_springer_mva", "paper3_springer_mva")
    print("\nALL 3 OFFICIAL PUBLISHER PDFS COMPILED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
