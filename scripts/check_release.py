#!/usr/bin/env python3
"""Repository integrity checks: figure XML validation, file size margin, checksums, and secret scan."""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_BYTES = 95 * 1024 * 1024  # Margin below GitHub's 100 MB file limit
BAD_PATTERNS = [
    (re.compile(r"/usr/local/miniconda3"), "hardcoded local conda path"),
    (re.compile(r"/root/\.boltz"), "hardcoded /root cache path"),
    (re.compile(r"ghp_[A-Za-z0-9]{20,}"), "GitHub personal access token"),
    (re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), "GitHub fine-grained token"),
    (re.compile(r"hf_[A-Za-z0-9]{20,}"), "Hugging Face token"),
    (re.compile(r"AIza[0-9A-Za-z\-_]{30,}"), "API key"),
    (re.compile(r"BEGIN (RSA|OPENSSH|EC|DSA) PRIVATE KEY"), "private SSH key"),
]
TEXT_EXTS = {".py", ".sh", ".md", ".yml", ".yaml", ".toml", ".txt", ".cff", ".csv", ".json"}


SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache"}


def _is_ignored_path(p: Path) -> bool:
    return any(part in SKIP_DIRS or part.startswith((".venv", "venv")) for part in p.parts)


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify repository hygiene, SVG validity, size limits, and checksums.")
    ap.add_argument("--allow-missing-checkpoints", action="store_true")
    args = ap.parse_args()
    errors: list[str] = []

    # 1. Check no unexpected raster images under results/figures
    rasters = [
        p for p in ROOT.rglob("*")
        if p.is_file() and not _is_ignored_path(p.relative_to(ROOT)) and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    ]
    if rasters:
        errors.append(f"Found {len(rasters)} raster image(s): {[str(x.relative_to(ROOT)) for x in rasters[:5]]}")

    # 2. Validate all 12 benchmark SVG figures
    svgs = sorted((ROOT / "results/figures").glob("fig*.svg"))
    if len(svgs) != 12:
        errors.append(f"Expected 12 SVG figures in results/figures/, found {len(svgs)}")
    for s in svgs:
        try:
            ET.fromstring(s.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Invalid SVG XML {s.name}: {exc}")

    # 3. Check file size margin (< 95 MB)
    for p in ROOT.rglob("*"):
        if p.is_file() and not _is_ignored_path(p.relative_to(ROOT)):
            sz = p.stat().st_size
            if sz >= MAX_BYTES:
                errors.append(f"File exceeds 95 MB limit: {p.relative_to(ROOT)} ({sz / 1e6:.1f} MB)")

    # 4. Scan text files for hardcoded local paths or credentials
    skip_names = {"check_release.py", ".gitignore"}
    for p in ROOT.rglob("*"):
        if not p.is_file() or _is_ignored_path(p.relative_to(ROOT)) or p.name in skip_names:
            continue
        if p.suffix.lower() not in TEXT_EXTS or p.name.startswith("freeze_"):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat, desc in BAD_PATTERNS:
            if pat.search(txt):
                errors.append(f"Forbidden pattern ({desc}) in {p.relative_to(ROOT)}")

    # 5. Verify checkpoint manifest & SHA-256 sums strictly
    sums_f = ROOT / "checkpoints/SHA256SUMS.txt"
    if not sums_f.exists():
        errors.append("Missing checkpoints/SHA256SUMS.txt manifest.")
    else:
        expected_map: dict[str, str] = {}
        for ln_no, raw_ln in enumerate(sums_f.read_text(encoding="utf-8").splitlines(), start=1):
            ln = raw_ln.strip()
            if not ln:
                continue
            parts = ln.split()
            if len(parts) != 2:
                errors.append(f"Malformed SHA256SUMS.txt line {ln_no}: {raw_ln!r}")
                continue
            expect, fname = parts
            if fname in expected_map:
                errors.append(f"Duplicate entry in SHA256SUMS.txt: {fname}")
                continue
            expected_map[fname] = expect

        if not expected_map:
            errors.append("checkpoints/SHA256SUMS.txt contains no checkpoint entries.")
        else:
            ckpt_dir = ROOT / "checkpoints"
            present_pts = {p.name for p in ckpt_dir.glob("*.pt")}
            unlisted = sorted(present_pts - set(expected_map.keys()))
            if unlisted:
                errors.append(f"Unlisted .pt checkpoint file(s) in checkpoints/: {unlisted}")

            missing = sorted(f for f in expected_map if not (ckpt_dir / f).exists())
            present_listed = sorted(f for f in expected_map if (ckpt_dir / f).exists())

            if not present_listed:
                if not args.allow_missing_checkpoints:
                    errors.append(
                        f"Missing all {len(expected_map)} listed .pt checkpoints in checkpoints/ "
                        "(pass --allow-missing-checkpoints for a lightweight checkout)."
                    )
            elif missing:
                errors.append(
                    f"Incomplete checkpoint set in checkpoints/: {len(present_listed)}/{len(expected_map)} "
                    f"present, missing {len(missing)} file(s): {missing[:5]}"
                )

            for fname in present_listed:
                fp = ckpt_dir / fname
                got = hashlib.sha256(fp.read_bytes()).hexdigest()
                if got != expected_map[fname]:
                    errors.append(f"SHA-256 mismatch for checkpoints/{fname}")

    if errors:
        print("Repository check failed:")
        for e in errors:
            print(f"  [FAIL] {e}")
        return 1
    print(f"Repository check passed (SVGs={len(svgs)}, rasters=0, oversized=0, pattern_hits=0).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
