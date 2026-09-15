"""Breakpoint sensitivity: BEAST's native missing-value handling, and a sweep of MCMC seeds.

WHY
---
The paper's breakpoint numbers (the 504-pair attribution 2x2 and the enrichment ratio of
fig08) rest on one BEAST configuration: series interpolated onto a regular annual grid,
one MCMC seed. A co-author asked (comment 5a of 2026-09-10) for two checks that the
pseudocode promised but the pipeline never ran: the same analysis with BEAST's own
missing-value handling instead of interpolation, and the spread of the counts across
seeds. This runner produces both without touching anything the paper ships.

HOW
---
`analysis/breakpoint_attribution.py` runs BEAST when its posterior cache is absent and
takes the seed and the missing-value mode from the environment (SBI_MCMC_SEED,
SBI_BEAST_MISSING), stamping them in `_provenance.json`; `figures/fig08_breakpoint_enrichment.py`
reads the same cache (SBI_POSTERIORS). For each variant this runner points SBI_POSTERIORS
at a fresh folder under OUT, executes both notebooks the way the Makefile does, and copies
the derived numbers into the variant folder. Both notebooks also write to fixed places
(`out/09_breakpoint_attribution/`, `out/figures/fig08_breakpoint_enrichment/`, the paper
figure copy), so after the variants a final run against the shipped cache restores every
one of those files; their hashes are checked before and after, and the runner fails if
any differs. `missing="native"` needs stablebound newer than 0.1.5, so the package
checkout's `src/` is put on PYTHONPATH for the notebook subprocesses (--package-src).

OUTPUT   out/09_breakpoint_sensitivity/<variant>/{posteriors/, numbers.json, attribution_2x2.csv,
         fig08_enrichment_numbers.json}, summary.csv, summary.json (read by pipeline/07_paper_stats.py)

    python analysis/breakpoint_sensitivity.py                  # native at seed 1, seeds 2-5 interpolated
    python analysis/breakpoint_sensitivity.py --seeds 2 3      # a shorter sweep
    python analysis/breakpoint_sensitivity.py --no-native      # seeds only

About six minutes of BEAST per variant. Do not run while `make notebooks` is running: both
execute the same notebooks and write the same fixed files.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline"))
from _paths import path_for, record, resolve_root  # noqa: E402

ATTRIBUTION_NB = REPO / "analysis" / "breakpoint_attribution.py"
FIG08_NB = REPO / "figures" / "fig08_breakpoint_enrichment.py"
ATTRIBUTION_OUT = REPO / "out" / "09_breakpoint_attribution"
FIG08_OUT = REPO / "out" / "figures" / "fig08_breakpoint_enrichment"
PAPER_FIGURE = REPO / "out" / "figures" / "breakpoint_enrichment_sensitivity"
MANIFEST = REPO / "out" / "manifest.json"

#: The shipped files the notebooks overwrite; restored by the final run and hash-checked.
SHIPPED = [ATTRIBUTION_OUT / "numbers.json", ATTRIBUTION_OUT / "attribution_2x2.csv",
           FIG08_OUT / "fig08_enrichment_numbers.json", FIG08_OUT / "breakpoint_enrichment_sensitivity.png",
           PAPER_FIGURE.with_suffix(".png")]
#: Row order in this one is not stable between identical runs (the figure snapshot tool marks it
#: VOLATILE), so it is compared as sorted content rather than bytes.
SORTED_COMPARE = [ATTRIBUTION_OUT / "event_attribution_top.csv"]
#: What each variant keeps.
KEEP = ["numbers.json", "attribution_2x2.csv", "fig08_enrichment_numbers.json"]


def sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def sorted_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    return hashlib.sha256("\n".join(sorted(path.read_text().splitlines())).encode()).hexdigest()


def fingerprints() -> dict:
    return {**{p: sha256(p) for p in SHIPPED}, **{p: sorted_sha256(p) for p in SORTED_COMPARE}}


def package_supports_native(package_src: Path) -> bool:
    """Whether the stablebound on `package_src` has the `missing` keyword."""
    code = ("import inspect, stablebound.breakpoint as b; "
            "print('missing' in inspect.signature(b.analyze_breakpoints).parameters)")
    env = {**os.environ, "PYTHONPATH": str(package_src)}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    return out.stdout.strip() == "True"


def execute(notebook: Path, env: dict, executed_dir: Path) -> None:
    """Run one jupytext-paired notebook the way `make notebooks` does, into `executed_dir`."""
    ipynb = notebook.with_suffix(".ipynb")
    subprocess.run([sys.executable, "-m", "jupytext", "--to", "ipynb", str(notebook)], check=True,
                   cwd=REPO, env=env, capture_output=True)
    subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute",
                    "--ExecutePreprocessor.timeout=3600", "--output-dir", str(executed_dir), str(ipynb)],
                   check=True, cwd=REPO, env={**env, "MPLBACKEND": "Agg"}, capture_output=True, text=True)


def run_variant(name: str, seed: int, missing: str, out: Path, env_base: dict) -> dict:
    folder = out / name
    posteriors = folder / "posteriors"
    executed = folder / "executed"
    for sub in (posteriors, executed):
        sub.mkdir(parents=True, exist_ok=True)
    env = {**env_base, "SBI_POSTERIORS": str(posteriors), "SBI_MCMC_SEED": str(seed),
           "SBI_BEAST_MISSING": missing}
    print(f"[{name}] BEAST run: seed {seed}, missing={missing} ...", flush=True)
    execute(ATTRIBUTION_NB, env, executed)
    execute(FIG08_NB, env, executed)
    shutil.copyfile(ATTRIBUTION_OUT / "numbers.json", folder / "numbers.json")
    shutil.copyfile(ATTRIBUTION_OUT / "attribution_2x2.csv", folder / "attribution_2x2.csv")
    shutil.copyfile(FIG08_OUT / "fig08_enrichment_numbers.json", folder / "fig08_enrichment_numbers.json")
    return summarise(name, seed, missing, folder)


def summarise(name: str, seed: int, missing: str, folder: Path) -> dict:
    numbers = json.loads((folder / "numbers.json").read_text())
    enrichment = json.loads((folder / "fig08_enrichment_numbers.json").read_text())
    stamp = numbers.get("posteriors_mcmc_seed"), numbers.get("posteriors_missing_mode") or "interpolate"
    if stamp != (seed, missing):
        raise SystemExit(f"[{name}] the posteriors' stamp {stamp} is not the variant ({seed}, {missing})")
    return {
        "variant": name, "mcmc_seed": seed, "missing": missing,
        "n_event_crop_pairs": numbers["n_event_crop_pairs"],
        "naive_flagged": numbers["naive_flagged"],
        "still_flagged_under_stable": numbers["still_flagged_under_stable"],
        "fixed_by_stable": numbers["fixed_by_stable"],
        "new_under_stable": numbers.get("new_under_stable"),
        "pct_fixed": numbers["pct_fixed"],
        "p_naive_flagged_pct": numbers["p_naive_flagged_pct"],
        "p_stable_flagged_pct": numbers["p_stable_flagged_pct"],
        "enrichment_naive_at_0_9": enrichment["naive_enrichment_at_0_9"],
        "enrichment_stable_at_0_9": enrichment["stable_enrichment_at_0_9"],
        "enrichment_naive_ci_at_0_9": enrichment["naive_ci_at_0_9"],
        "enrichment_stable_ci_at_0_9": enrichment["stable_ci_at_0_9"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="*", default=[2, 3, 4, 5],
                        help="MCMC seeds to sweep with the shipped (interpolated) handling")
    parser.add_argument("--no-native", action="store_true", help="skip the native missing-value variant")
    parser.add_argument("--native-seed", type=int, default=1, help="seed of the native variant (the shipped seed)")
    parser.add_argument("--out", default="out/09_breakpoint_sensitivity")
    parser.add_argument("--package-src", default=str(REPO.parent / "stablebound" / "src"),
                        help="stablebound checkout's src/, for the `missing` keyword")
    parser.add_argument("--manifest", default=str(MANIFEST))
    parser.add_argument("--summarise-only", action="store_true",
                        help="rebuild summary.csv/json from the variant folders already under --out, no BEAST")
    args = parser.parse_args()

    out = (REPO / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    root, layout = resolve_root(os.environ.get("SBI_DATA_ROOT"))
    shipped_posteriors = Path(os.environ.get("SBI_POSTERIORS", path_for("beast_posteriors", root, layout)))
    package_src = Path(args.package_src).resolve()
    env_base = dict(os.environ)
    if not args.no_native:
        if not package_supports_native(package_src):
            raise SystemExit(f"stablebound on {package_src} has no `missing` keyword; pass --package-src "
                             "pointing at a checkout with it, or --no-native")
        env_base["PYTHONPATH"] = str(package_src) + os.pathsep + env_base.get("PYTHONPATH", "")

    # The notebooks' code may have changed since the shipped outputs were written (they now
    # record the missing-value mode), so refresh them once from the shipped cache, no BEAST,
    # before taking the hashes the restore run must reproduce.
    canonical_env = {**env_base, "SBI_POSTERIORS": str(shipped_posteriors)}
    for key in ("SBI_MCMC_SEED", "SBI_BEAST_MISSING"):
        canonical_env.pop(key, None)
    print("refreshing the shipped outputs from the shipped cache ...", flush=True)
    execute(ATTRIBUTION_NB, canonical_env, out / "canonical_executed")
    execute(FIG08_NB, canonical_env, out / "canonical_executed")
    before = fingerprints()
    missing_shipped = [p for p, h in before.items() if h is None]
    if missing_shipped:
        raise SystemExit(f"shipped outputs missing, run the two notebooks first: {missing_shipped}")

    if args.summarise_only:
        rows = []
        for folder in sorted(out.iterdir()):
            if (folder / "numbers.json").exists():
                numbers = json.loads((folder / "numbers.json").read_text())
                rows.append(summarise(folder.name, int(numbers["posteriors_mcmc_seed"]),
                                      numbers.get("posteriors_missing_mode") or "interpolate", folder))
        rows.sort(key=lambda r: (r["variant"] != "shipped", r["missing"] != "native", r["mcmc_seed"]))
        return write_summary(rows, out, Path(args.manifest))

    # The shipped configuration, read rather than re-run.
    stamp = json.loads((shipped_posteriors / "_provenance.json").read_text())
    shipped_folder = out / "shipped"
    shipped_folder.mkdir(exist_ok=True)
    for src in (ATTRIBUTION_OUT / "numbers.json", ATTRIBUTION_OUT / "attribution_2x2.csv",
                FIG08_OUT / "fig08_enrichment_numbers.json"):
        shutil.copyfile(src, shipped_folder / src.name)
    rows = [summarise("shipped", int(stamp["mcmc_seed"]), stamp.get("missing", "interpolate"), shipped_folder)]

    if not args.no_native:
        rows.append(run_variant(f"native_seed{args.native_seed}", args.native_seed, "native", out, env_base))
    for seed in args.seeds:
        rows.append(run_variant(f"interpolate_seed{seed}", seed, "interpolate", out, env_base))

    # Restore every shipped file by running against the shipped cache (no BEAST: the CSVs exist).
    print("restoring the shipped outputs ...", flush=True)
    execute(ATTRIBUTION_NB, canonical_env, out / "restore_executed")
    execute(FIG08_NB, canonical_env, out / "restore_executed")
    after = fingerprints()
    changed = [str(p.relative_to(REPO)) for p in before if before[p] != after[p]]
    if changed:
        raise SystemExit(f"shipped outputs differ after the restore run: {changed}")
    print("shipped outputs byte-identical before and after")

    return write_summary(rows, out, Path(args.manifest))


def write_summary(rows: list, out: Path, manifest: Path) -> int:
    """summary.csv and summary.json from the variant rows. The seed range is taken over
    every interpolated run including the shipped one; `n_seeds_swept` counts the seeds
    run in addition to it."""
    table = pd.DataFrame(rows)
    table.to_csv(out / "summary.csv", index=False)
    seeds = table[(table["missing"] == "interpolate")]
    swept = seeds[seeds["variant"] != "shipped"]
    native = table[table["missing"] == "native"]
    summary = {
        "shipped": rows[0],
        "native": native.iloc[0].to_dict() if len(native) else None,
        "seeds_swept": sorted(int(s) for s in swept["mcmc_seed"]),
        "n_seeds_swept": int(len(swept)),
        "pct_fixed_seed_min": float(seeds["pct_fixed"].min()),
        "pct_fixed_seed_max": float(seeds["pct_fixed"].max()),
        "naive_flagged_seed_min": int(seeds["naive_flagged"].min()),
        "naive_flagged_seed_max": int(seeds["naive_flagged"].max()),
        "still_flagged_seed_min": int(seeds["still_flagged_under_stable"].min()),
        "still_flagged_seed_max": int(seeds["still_flagged_under_stable"].max()),
        "enrichment_naive_seed_min": float(seeds["enrichment_naive_at_0_9"].min()),
        "enrichment_naive_seed_max": float(seeds["enrichment_naive_at_0_9"].max()),
        "enrichment_stable_seed_min": float(seeds["enrichment_stable_at_0_9"].min()),
        "enrichment_stable_seed_max": float(seeds["enrichment_stable_at_0_9"].max()),
        "variants": rows,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    for path in (out / "summary.csv", out / "summary.json"):
        record(path, manifest, stage="breakpoint_sensitivity")
    print(table[["variant", "naive_flagged", "still_flagged_under_stable", "pct_fixed", "p_naive_flagged_pct",
                 "p_stable_flagged_pct", "enrichment_naive_at_0_9", "enrichment_stable_at_0_9"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
