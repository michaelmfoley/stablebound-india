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
at a fresh folder under OUT, runs both notebooks' .py files as scripts (as `make paper` does), and copies
the derived numbers into the variant folder. Both notebooks also write to fixed places
(`out/09_breakpoint_attribution/`, `out/figures/fig08_breakpoint_enrichment/`, the paper
figure copy), so after the variants a final run against the shipped cache restores every
one of those files; their hashes are checked before and after, and the runner fails if
any differs. `missing="native"` needs stablebound 0.2.0 or later, installed in the
environment that runs this script; the notebooks run with the same interpreter, so they use the
same install. Nothing outside this repository is put on PYTHONPATH.

PRODUCTION
----------
The same analysis can score production instead of planted area. The `production` variant sets
SBI_BEAST_VARIABLE=production (seed 1, interpolated gaps, as shipped). The attribution notebook
still ranks each district's top-3 crops on area, so the production run scores the same
(event, crop) pairs as the shipped area run; this runner stops if the pair counts differ.
Production is kept out of the seed ranges and reported under its own `production` key.

OUTPUT   out/09_breakpoint_sensitivity/<variant>/{posteriors/, numbers.json, attribution_2x2.csv,
         fig08_enrichment_numbers.json}, summary.csv, summary.json (read by pipeline/07_paper_stats.py).
         summary.json is rebuilt from every variant folder on disk, so a run of one variant keeps
         the results of the others.

    python analysis/breakpoint_sensitivity.py                  # native at seed 1, seeds 2-5, production
    python analysis/breakpoint_sensitivity.py --seeds 2 3      # a shorter sweep
    python analysis/breakpoint_sensitivity.py --no-native      # seeds and production only
    python analysis/breakpoint_sensitivity.py --seeds --no-native   # production only
    python analysis/breakpoint_sensitivity.py --no-production  # area variants only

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


def package_supports_native() -> bool:
    """Whether the installed stablebound's analyze_breakpoints takes the `missing` keyword.

    The notebooks run with this script's interpreter (sys.executable) and environment, so the
    stablebound this script imports is the one they import.
    """
    import stablebound.breakpoint as breakpoint_module
    return "missing" in inspect.signature(breakpoint_module.analyze_breakpoints).parameters


def execute(notebook: Path, env: dict, executed_dir: Path) -> None:
    """Run one notebook's .py as a script, the way `make paper` does; its printed output goes to
    `executed_dir/<name>.log`.

    Until 2026-12-16 this ran `jupytext --to ipynb` and nbconvert, which overwrote the untracked
    .ipynb twin without first checking it for edits made in Jupyter. The script and the notebook
    run the same cells; the .py is the tracked source.
    """
    executed_dir.mkdir(parents=True, exist_ok=True)
    log = executed_dir / f"{notebook.stem}.log"
    with open(log, "w") as handle:
        result = subprocess.run([sys.executable, str(notebook)], cwd=REPO,
                                env={**env, "MPLBACKEND": "Agg"}, stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise SystemExit(f"{notebook.name} failed (exit {result.returncode}); see {log}")


def run_variant(name: str, seed: int, missing: str, out: Path, env_base: dict,
                variable: str = "area") -> dict:
    """Run the attribution notebook and fig08 for one variant and keep its numbers.

    The variant's settings reach the notebooks through the environment: its own posterior
    folder (SBI_POSTERIORS, so the shipped cache is never written), the MCMC seed, the
    missing-value mode and the variable BEAST scores. The notebooks also write to fixed
    places under out/; the numbers are copied from there into the variant's folder, and the
    restore run at the end of main() puts the shipped files back.
    """
    folder = out / name
    posteriors = folder / "posteriors"
    executed = folder / "executed"
    for sub in (posteriors, executed):
        sub.mkdir(parents=True, exist_ok=True)
    env = {**env_base, "SBI_POSTERIORS": str(posteriors), "SBI_MCMC_SEED": str(seed),
           "SBI_BEAST_MISSING": missing, "SBI_BEAST_VARIABLE": variable}
    print(f"[{name}] BEAST run: seed {seed}, missing={missing}, variable={variable} ...", flush=True)
    execute(ATTRIBUTION_NB, env, executed)
    execute(FIG08_NB, env, executed)
    shutil.copyfile(ATTRIBUTION_OUT / "numbers.json", folder / "numbers.json")
    shutil.copyfile(ATTRIBUTION_OUT / "attribution_2x2.csv", folder / "attribution_2x2.csv")
    shutil.copyfile(FIG08_OUT / "fig08_enrichment_numbers.json", folder / "fig08_enrichment_numbers.json")
    return summarise(name, seed, missing, folder, variable)


def summarise(name: str, seed: int, missing: str, folder: Path, variable: str = "area") -> dict:
    """One summary row from a variant folder's numbers, after checking they are that variant's.

    The attribution notebook stamps its numbers with the seed, missing-value mode and (for a
    non-area run) the variable of the posteriors it read. A mismatch means the folder holds
    another run's results, so the runner stops rather than report them under this name.
    """
    numbers = json.loads((folder / "numbers.json").read_text())
    enrichment = json.loads((folder / "fig08_enrichment_numbers.json").read_text())
    stamp = (numbers.get("posteriors_mcmc_seed"), numbers.get("posteriors_missing_mode") or "interpolate",
             numbers.get("variable", "area"))
    if stamp != (seed, missing, variable):
        raise SystemExit(f"[{name}] the posteriors' stamp {stamp} is not the variant ({seed}, {missing}, {variable})")
    return {
        "variant": name, "mcmc_seed": seed, "missing": missing, "variable": variable,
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
    parser.add_argument("--no-production", action="store_true",
                        help="skip the production variant (production scored instead of planted area)")
    parser.add_argument("--native-seed", type=int, default=1, help="seed of the native variant (the shipped seed)")
    parser.add_argument("--out", default="out/09_breakpoint_sensitivity")
    parser.add_argument("--manifest", default=str(MANIFEST))
    parser.add_argument("--summarise-only", action="store_true",
                        help="rebuild summary.csv/json from the variant folders already under --out, no BEAST")
    args = parser.parse_args()

    out = (REPO / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    root, layout = resolve_root(os.environ.get("SBI_DATA_ROOT"))
    shipped_posteriors = Path(os.environ.get("SBI_POSTERIORS", path_for("beast_posteriors", root, layout)))
    env_base = dict(os.environ)
    # The native variant needs the `missing` keyword, added in stablebound 0.2.0.
    if not args.no_native and not package_supports_native():
        raise SystemExit("the installed stablebound has no `missing` keyword: install stablebound 0.2.0 "
                         "or later (environment.yml pins it), or pass --no-native")

    # The notebooks' code may have changed since the shipped outputs were written (they now
    # record the missing-value mode), so refresh them once from the shipped cache (BEAST only if its stamp no longer matches the inputs),
    # before taking the hashes the restore run must reproduce.
    canonical_env = {**env_base, "SBI_POSTERIORS": str(shipped_posteriors)}
    for key in ("SBI_MCMC_SEED", "SBI_BEAST_MISSING", "SBI_BEAST_VARIABLE"):
        canonical_env.pop(key, None)
    print("refreshing the shipped outputs from the shipped cache ...", flush=True)
    execute(ATTRIBUTION_NB, canonical_env, out / "canonical_executed")
    execute(FIG08_NB, canonical_env, out / "canonical_executed")
    before = fingerprints()
    missing_shipped = [p for p, h in before.items() if h is None]
    if missing_shipped:
        raise SystemExit(f"shipped outputs missing, run the two notebooks first: {missing_shipped}")

    if args.summarise_only:
        return write_summary(collect_rows(out), out, Path(args.manifest))

    # The shipped configuration, read rather than re-run.
    stamp = json.loads((shipped_posteriors / "_provenance.json").read_text())
    shipped_folder = out / "shipped"
    shipped_folder.mkdir(exist_ok=True)
    for src in (ATTRIBUTION_OUT / "numbers.json", ATTRIBUTION_OUT / "attribution_2x2.csv",
                FIG08_OUT / "fig08_enrichment_numbers.json"):
        shutil.copyfile(src, shipped_folder / src.name)
    shipped_row = summarise("shipped", int(stamp["mcmc_seed"]), stamp.get("missing", "interpolate"), shipped_folder)

    if not args.no_native:
        run_variant(f"native_seed{args.native_seed}", args.native_seed, "native", out, env_base)
    for seed in args.seeds:
        run_variant(f"interpolate_seed{seed}", seed, "interpolate", out, env_base)
    if not args.no_production:
        production_row = run_variant("production", 1, "interpolate", out, env_base, variable="production")
        # Production must be scored on the shipped area run's (event, crop) pairs, or the two
        # are not comparable. DES reports area and production together, so the counts should
        # match exactly.
        if production_row["n_event_crop_pairs"] != shipped_row["n_event_crop_pairs"]:
            raise SystemExit(f"production scored {production_row['n_event_crop_pairs']} (event, crop) pairs, "
                             f"area {shipped_row['n_event_crop_pairs']}: not the same pairs")

    # Restore every shipped file by running against the shipped cache (no BEAST: the cache's stamp matches).
    print("restoring the shipped outputs ...", flush=True)
    execute(ATTRIBUTION_NB, canonical_env, out / "restore_executed")
    execute(FIG08_NB, canonical_env, out / "restore_executed")
    after = fingerprints()
    changed = [str(p.relative_to(REPO)) for p in before if before[p] != after[p]]
    if changed:
        raise SystemExit(f"shipped outputs differ after the restore run: {changed}")
    print("shipped outputs byte-identical before and after")

    return write_summary(collect_rows(out), out, Path(args.manifest))


def collect_rows(out: Path) -> list:
    """One summary row per variant folder under `out`, in a fixed order.

    Each folder's own numbers say which seed, missing-value mode and variable produced them,
    and `summarise` checks that stamp. Reading every folder, not only the variants run just
    now, means a run of one variant keeps the others in summary.json. Order: shipped, native,
    the swept seeds, then production.
    """
    rows = []
    for folder in sorted(out.iterdir()):
        if (folder / "numbers.json").exists():
            numbers = json.loads((folder / "numbers.json").read_text())
            rows.append(summarise(folder.name, int(numbers["posteriors_mcmc_seed"]),
                                  numbers.get("posteriors_missing_mode") or "interpolate", folder,
                                  numbers.get("variable", "area")))
    rows.sort(key=lambda r: (r["variant"] != "shipped", r["variable"] != "area",
                             r["missing"] != "native", r["mcmc_seed"]))
    return rows


def write_summary(rows: list, out: Path, manifest: Path) -> int:
    """summary.csv and summary.json from the variant rows. The seed range is taken over
    every interpolated area run including the shipped one; `n_seeds_swept` counts the seeds
    run in addition to it. The production run is reported under its own key and kept out
    of the seed ranges, because it scores a different variable."""
    table = pd.DataFrame(rows)
    table.to_csv(out / "summary.csv", index=False)
    area = table[table["variable"] == "area"]
    seeds = area[area["missing"] == "interpolate"]
    swept = seeds[seeds["variant"] != "shipped"]
    native = area[area["missing"] == "native"]
    production = table[table["variable"] == "production"]
    summary = {
        "shipped": rows[0],
        "native": native.iloc[0].to_dict() if len(native) else None,
        "production": production.iloc[0].to_dict() if len(production) else None,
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
