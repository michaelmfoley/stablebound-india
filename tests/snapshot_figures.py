"""Snapshot everything the notebooks write, to prove a figure refactor moved no pixel and no number.

WHY THIS EXISTS
---------------
`tests/fingerprint.py` guards the pipeline's numbers. Nothing guarded the
figures: a notebook edit that only meant to move a colour into a table can
change a line width, a legend entry or a y-limit, and the PNG that comes out
looks as plausible as the one that went in. This tool hashes every file the
eleven notebooks produce (PNG and PDF figures, the CSV/JSON/TeX sidecars, the
text output of the executed notebooks) so that "cosmetic refactor" becomes a
checkable claim: run it before, run it after, and every hash must match.

TWO CAPTURES MAKE A BASELINE
----------------------------
Some outputs are legitimately not byte-stable between two identical runs
(a timestamp, an unordered set). The first `--capture` records the hashes; a
second `--capture` after a second untouched `make notebooks` marks every entry
that differs as VOLATILE and excludes it from later checks. Everything else is
then held to byte identity. PDFs are hashed with their /CreationDate and
/ModDate removed, and executed notebooks are reduced to their text output
(stream text, text/plain results, tracebacks), so images and widget ids do not
count twice.

USAGE
-----
    make notebooks && python tests/snapshot_figures.py --capture     # baseline, run 1
    make notebooks && python tests/snapshot_figures.py --capture     # run 2: finds the volatile files
    ... edit a notebook, regenerate it ...
    python tests/snapshot_figures.py --check [--only fig06]          # exit 1 on any change

On a changed PNG the check reports the image sizes, the bounding box of the
differing pixels and the share of pixels that differ, and writes a difference
image next to the baseline copy, so a legend-only change can be told from a
moved line at a glance.

The baseline lives under out/_figure_baseline/ (gitignored with the rest of
out/): it is a working tool for one refactor, not a committed record.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "out"
BASE_DIR = OUT / "_figure_baseline"
BASELINE = BASE_DIR / "snapshot.json"
FILES_DIR = BASE_DIR / "files"      # copies of the baseline images, for pixel diffs
DIFF_DIR = BASE_DIR / "diffs"

#: Directories the notebooks write into (recursively hashed).
ROOTS = [OUT / "figures", OUT / "analysis"]   # every figure and analysis script's own folder (2026-12-16)
#: Single files outside those directories that a notebook writes (none since 2026-12-16, when
#: breakpoint_attribution stopped writing event_attribution_area.csv into out/06_stabilized/).
EXTRA_FILES = []
EXECUTED = OUT / "executed"
HASHED_SUFFIXES = {".png", ".pdf", ".csv", ".json", ".tex", ".graphml", ".txt", ".md"}
#: Path parts that are never hashed: archived inputs, this tool's own files.
SKIP_PARTS = {"_archive", "_figure_baseline"}
#: `make figures-check` writes the contact sheet; it is not a notebook output.
SKIP_PREFIXES = ("_contact_sheet",)
PDF_VOLATILE = re.compile(rb"/(CreationDate|ModDate) \(D:[^)]*\)")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_digest(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix == ".pdf":
        data = PDF_VOLATILE.sub(b"", data)
    return _sha(data)


def notebook_text(path: Path) -> str:
    """The text a notebook printed, in cell order; images and rich HTML left out."""
    nb = json.loads(path.read_text())
    parts = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        for out in cell.get("outputs", []):
            kind = out.get("output_type")
            if kind == "stream":
                parts.append("".join(out.get("text", [])))
            elif kind in ("execute_result", "display_data"):
                data = out.get("data", {})
                if "text/plain" in data:
                    parts.append("".join(data["text/plain"]))
            elif kind == "error":
                parts.append("\n".join(out.get("traceback", [])))
    text = "\n".join(parts)
    # The parameters cell prints the notebook's lines table (pc.lines_table); it is
    # expected to appear during the migration and is not evidence of a change.
    # Line endings are kept so an untouched notebook hashes exactly as before.
    kept, skipping = [], False
    for line in text.splitlines(keepends=True):
        if line.startswith("Lines in this notebook --"):
            skipping = True
            continue
        if skipping and line.startswith("  "):
            continue
        if skipping and line.strip() == "":            # the blank the table's stream leaves behind
            skipping = False
            continue
        skipping = False
        kept.append(line)
    return "".join(kept)


def notebook_images(path: Path) -> str:
    """One hash over every inline PNG a notebook displayed, in cell order (the
    screen-only diagnostics have no saved file to compare)."""
    nb = json.loads(path.read_text())
    digest = hashlib.sha256()
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        for out in cell.get("outputs", []):
            png = out.get("data", {}).get("image/png")
            if png:
                digest.update("".join(png).encode())
    return digest.hexdigest()


def _norm_text(text: str) -> str:
    """Text as compared: no blank lines, no trailing spaces. The kernel splits a
    cell's stream into chunks at arbitrary points, which shows up as blank lines."""
    return "\n".join(l.rstrip() for l in text.splitlines() if l.strip())


def collect() -> dict[str, str]:
    entries = {}
    for root in ROOTS:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix not in HASHED_SUFFIXES:
                continue
            if SKIP_PARTS & set(path.parts) or path.name.startswith(SKIP_PREFIXES):
                continue
            entries[str(path.relative_to(REPO))] = file_digest(path)
    for path in EXTRA_FILES:
        if path.exists():
            entries[str(path.relative_to(REPO))] = file_digest(path)
    for path in sorted(EXECUTED.glob("*.ipynb")):
        entries[str(path.relative_to(REPO)) + "#text"] = _sha(notebook_text(path).encode())
        entries[str(path.relative_to(REPO)) + "#images"] = notebook_images(path)
    return entries


def _text_copy_path(key: str) -> Path:
    return FILES_DIR / (key.replace("#text", ".txt"))


def _copy_images(entries: dict[str, str], volatile: set[str]) -> None:
    """Keep the baseline images (for pixel diffs) and notebook texts (for line diffs)."""
    for key in entries:
        if key in volatile:
            continue
        if key.endswith((".png", ".pdf")):
            dst = FILES_DIR / key
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(REPO / key, dst)
        elif key.endswith("#text"):
            dst = _text_copy_path(key)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(notebook_text(REPO / key[: -len("#text")]))


def capture_images() -> int:
    """Add (or refine) only the '#images' entries of an existing baseline."""
    base = json.loads(BASELINE.read_text())
    new = {k: v for k, v in collect().items() if k.endswith("#images")}
    volatile = set(base.get("volatile", []))
    changed = sorted(k for k, v in new.items() if k in base["entries"] and base["entries"][k] != v)
    volatile |= set(changed)
    base["entries"].update(new); base["volatile"] = sorted(volatile)
    BASELINE.write_text(json.dumps(base, indent=2, sort_keys=True) + "\n")
    print(f"images: {len(new)} entries recorded; {len(changed)} differed from the previous capture "
          f"and are VOLATILE: {changed or 'none'}")
    return 0


def reset() -> int:
    """Re-record the baseline from the current outputs after a deliberate change (keeps volatile)."""
    base = json.loads(BASELINE.read_text())
    new = collect()
    volatile = set(base.get("volatile", []))
    _copy_images(new, volatile)
    BASELINE.write_text(json.dumps({"runs": base.get("runs", 1), "entries": new, "volatile": sorted(volatile)},
                                   indent=2, sort_keys=True) + "\n")
    print(f"baseline reset from the current outputs: {len(new)} entries, {len(volatile)} volatile kept")
    return 0


def capture() -> int:
    new = collect()
    if BASELINE.exists():
        old = json.loads(BASELINE.read_text())
        volatile = set(old.get("volatile", []))
        changed = sorted(k for k in new if k in old["entries"] and old["entries"][k] != new[k])
        missing = sorted(k for k in old["entries"] if k not in new)
        volatile |= set(changed) | set(missing)
        runs = old.get("runs", 1) + 1
        print(f"capture {runs}: {len(new)} entries; {len(changed)} differ between two untouched runs "
              f"and are now VOLATILE (excluded from --check):")
        for key in changed:
            print("   ", key)
        for key in missing:
            print("    (missing this run)", key)
    else:
        volatile, runs = set(), 1
        print(f"capture 1: {len(new)} entries recorded. Run `make notebooks` again and capture "
              f"a second time to find the volatile ones.")
    _copy_images(new, volatile)
    BASELINE.parent.mkdir(parents=True, exist_ok=True)
    BASELINE.write_text(json.dumps({"runs": runs, "entries": new, "volatile": sorted(volatile)},
                                   indent=2, sort_keys=True) + "\n")
    print(f"baseline: {BASELINE}")
    return 0


def _png_diff(key: str) -> str:
    """Describe how two PNGs differ; write the difference image. Empty string if PIL is missing."""
    try:
        from PIL import Image, ImageChops
    except ImportError:
        return ""
    a = Image.open(FILES_DIR / key).convert("RGB")
    b = Image.open(REPO / key).convert("RGB")
    if a.size != b.size:
        return f"size {a.size} -> {b.size}"
    diff = ImageChops.difference(a, b)
    bbox = diff.getbbox()
    if bbox is None:
        return "identical pixels (metadata only)"
    mask = diff.convert("L").point(lambda v: 255 if v else 0)
    frac = sum(1 for v in mask.getdata() if v) / (a.size[0] * a.size[1])
    out = DIFF_DIR / key
    out.parent.mkdir(parents=True, exist_ok=True)
    ImageChops.invert(mask).save(out)
    return f"{frac:.2%} of pixels differ, bbox {bbox} of {a.size}; diff image {out.relative_to(REPO)}"


def _text_diff(key: str, max_lines: int = 12) -> str:
    """Added/removed lines of a notebook's text output against the baseline copy."""
    import difflib
    old = _text_copy_path(key)
    if not old.exists():
        return "no baseline text copy"
    a = _norm_text(old.read_text()).splitlines()
    b = _norm_text(notebook_text(REPO / key[: -len("#text")])).splitlines()
    delta = [l for l in difflib.unified_diff(a, b, lineterm="", n=0)
             if (l.startswith(("+", "-")) and not l.startswith(("+++", "---")))]
    shown = "\n        ".join(delta[:max_lines])
    more = f"\n        ... {len(delta) - max_lines} more" if len(delta) > max_lines else ""
    return f"{len(delta)} line(s) differ:\n        {shown}{more}"


def check(only: str | None) -> int:
    if not BASELINE.exists():
        print(f"no baseline at {BASELINE}; run --capture first", file=sys.stderr)
        return 2
    base = json.loads(BASELINE.read_text())
    old, volatile = base["entries"], set(base.get("volatile", []))
    new = collect()
    keys = sorted(set(old) | set(new))
    if only:
        keys = [k for k in keys if only.lower() in k.lower()]
    changed, missing, added, skipped = [], [], [], 0
    for key in keys:
        if key in volatile:
            skipped += 1
        elif key not in new:
            missing.append(key)
        elif key not in old:
            added.append(key)
        elif key.endswith("#text"):
            copy = _text_copy_path(key)
            if copy.exists() and _norm_text(copy.read_text()) != _norm_text(notebook_text(REPO / key[:-5])):
                changed.append(key)
            elif not copy.exists() and old[key] != new[key]:
                changed.append(key)
        elif old[key] != new[key]:
            changed.append(key)
    for key in changed:
        if key.endswith(".png"):
            detail = _png_diff(key)
        elif key.endswith("#text"):
            detail = _text_diff(key)
        else:
            detail = ""
        print(f"CHANGED  {key}" + (f"   [{detail}]" if detail else ""))
    for key in missing:
        print(f"MISSING  {key}")
    for key in added:
        print(f"ADDED    {key}   (not in the baseline; informational)")
    n_checked = len(keys) - skipped
    verdict = "OK" if not (changed or missing) else "FAIL"
    print(f"{verdict}: {n_checked} entries checked, {len(changed)} changed, {len(missing)} missing, "
          f"{len(added)} added, {skipped} volatile skipped"
          + (f" (filter: {only!r})" if only else ""))
    return 0 if verdict == "OK" else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--capture", action="store_true", help="record (or refine) the baseline")
    mode.add_argument("--check", action="store_true", help="compare the current outputs with it")
    mode.add_argument("--reset", action="store_true",
                      help="after a DELIBERATE change: re-record every entry from the current outputs, keeping the volatile list")
    mode.add_argument("--capture-images", action="store_true",
                      help="add or refine only the inline-image hashes of the executed notebooks")
    parser.add_argument("--only", help="check only entries whose path contains this text (case-insensitive)")
    args = parser.parse_args(argv)
    if args.capture_images:
        return capture_images()
    if args.reset:
        return reset()
    return capture() if args.capture else check(args.only)


if __name__ == "__main__":
    sys.exit(main())
