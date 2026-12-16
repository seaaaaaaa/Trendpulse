"""Command line: `uv run trendpulse <command>`."""

from __future__ import annotations

import logging
import sys

import typer

from trendpulse import paths
from trendpulse.config import scope

app = typer.Typer(no_args_is_help=True, add_completion=False)


def _logging(name: str) -> None:
    log_dir = paths.DATA / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_dir / f"{name}.log")],
    )


@app.command("show-config")
def show_config() -> None:
    """Print the validated scope."""
    s = scope()
    typer.echo(s.model_dump_json(indent=2))
    months = s.period.months()
    typer.echo(f"\n{len(months)} months: {months[0]} .. {months[-1]}; modelled domains: {s.model_domains}")


@app.command()
def dumps(limit: int = typer.Option(None, help="Only process this many months (newest first).")) -> None:
    """Download + archive monthly pageview dumps (resumable; newest month first)."""
    from trendpulse.ingest.dumps import run_all

    _logging("dumps")
    run_all(limit=limit)


@app.command("dumps-status")
def dumps_status() -> None:
    """How many months are archived, and disk use."""
    import shutil

    from trendpulse.ingest.dumps import is_done

    months = scope().period.months()
    done = [m for m in months if is_done(*m)]
    typer.echo(f"archived {len(done)}/{len(months)} months")
    if paths.DUMP_ARCHIVE.exists():
        size = sum(f.stat().st_size for f in paths.DUMP_ARCHIVE.rglob("*.parquet"))
        typer.echo(f"archive size: {size / 1e9:.2f} GB")
    typer.echo(f"free disk: {shutil.disk_usage(paths.DATA.parent).free / 1e9:.0f} GB")


@app.command()
def wikidata() -> None:
    """Fetch film/TV/song/game sitelinks and film/TV metadata from Wikidata (cached per query)."""
    from trendpulse.ingest.wikidata import build

    _logging("wikidata")
    ent, meta = build()
    typer.echo(ent.group_by("lang", "domain").len().sort("lang", "domain"))
    typer.echo(f"metadata rows: {meta.height}")


@app.command()
def edits() -> None:
    """Download + filter edit-history dumps for our articles (resumable; run after `dumps`)."""
    from trendpulse.ingest.edits import run_all

    _logging("edits")
    run_all()


@app.command()
def pageviews(rebuild: bool = typer.Option(False, help="Rebuild months already built.")) -> None:
    """Decode archived months into the daily pageviews table for Wikidata-labelled articles."""
    from trendpulse.ingest.pageviews import build_all

    _logging("pageviews")
    build_all(rebuild=rebuild)


@app.command()
def toplists() -> None:
    """Daily top-1,000 articles per language from the dump archive (exact, no API)."""
    from trendpulse.ingest.toplists import build_all

    _logging("toplists")
    build_all()


@app.command()
def labels() -> None:
    """Eligibility, trend episodes and rise/fall targets (DEFINITIONS.md) -> data/gold."""
    from trendpulse.labels.build import build_all

    _logging("labels")
    build_all()


@app.command()
def features() -> None:
    """Model tables (rise/fall snapshots, trend rows) with leak-free features -> data/gold/features."""
    from trendpulse.features.build import build_all

    _logging("features")
    build_all()


@app.command()
def rebuild() -> None:
    """Full rebuild after new data: pageviews -> top lists -> labels -> features -> DuckDB views."""
    from trendpulse.db import create_views
    from trendpulse.features.build import build_all as build_features
    from trendpulse.ingest.pageviews import build_all as build_pageviews
    from trendpulse.ingest.toplists import build_all as build_toplists
    from trendpulse.labels.build import build_all as build_labels

    _logging("rebuild")
    build_pageviews(rebuild=True)
    build_toplists()
    build_labels()
    build_features()
    typer.echo(f"views: {create_views()}")


@app.command("checkpoint1-tables")
def checkpoint1_tables() -> None:
    """Checkpoint 1 tables -> reports/checkpoint1/tables/*.csv (coverage, thresholds, labels)."""
    from trendpulse.analysis import checkpoint1, quality, thresholds

    _logging("checkpoint1")
    out = checkpoint1.OUT / "tables"
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "coverage": quality.coverage(),
        "traffic_scale": thresholds.traffic_scale(),
        "quantile_matched_trend": thresholds.quantile_matched_trend(),
        "sensitivity": thresholds.sensitivity(),
        **checkpoint1.make(),
    }
    for name, df in tables.items():
        df.write_csv(out / f"{name}.csv")
        typer.echo(f"{name}: {df.height} rows")


@app.command("backtest-baselines")
def backtest_baselines(n_boot: int = typer.Option(1000, help="Bootstrap resamples for the 95% intervals.")) -> None:
    """Checkpoint 2: baseline backtest (test years 2022-2026) -> reports/checkpoint2/tables/*.csv."""
    from trendpulse.analysis import checkpoint2

    _logging("backtest")
    for name, df in checkpoint2.run_all(n_boot).items():
        typer.echo(f"{name}: {df.height} rows")


@app.command("backtest-lgbm")
def backtest_lgbm(n_boot: int = typer.Option(1000, help="Bootstrap resamples for the 95% intervals.")) -> None:
    """Checkpoint 3: LightGBM rise/fall + fad vs lasting backtest, SHAP, calibration -> reports/checkpoint3/tables."""
    from trendpulse.analysis import checkpoint3

    _logging("backtest_lgbm")
    for name, df in checkpoint3.run_all(n_boot).items():
        typer.echo(f"{name}: {df.height} rows")


@app.command("domain-split")
def domain_split(
    n_boot: int = typer.Option(1000, help="Bootstrap resamples for the 95% intervals."),
    retrain: bool = typer.Option(
        True, help="Retrain both variants (~25 min); --no-retrain re-scores saved predictions."
    ),
) -> None:
    """Shared vs separate film / TV models, the blend, use cases and the agreement badge (D29, D30)."""
    from trendpulse.analysis import domain_split as ds

    _logging("domain_split")
    for name, df in ds.run_all(n_boot, retrain).items():
        typer.echo(f"{name}: {df.height} rows")


@app.command("improve")
def improve(
    step: str = typer.Argument("all", help="features | screen | backtest | evaluate | all | screen2 | backtest2"),
    n_boot: int = typer.Option(1000, help="Bootstrap resamples for the 95% intervals."),
) -> None:
    """Model-improvement experiment (D31): new features, tuning, then one honest backtest."""
    from trendpulse.analysis import improve as im
    from trendpulse.features import extra

    _logging("improve")
    if step in ("features", "all"):
        extra.build()
    if step in ("screen", "all"):
        typer.echo(im.screen())
    if step in ("backtest", "all"):
        typer.echo(im.backtest(n_boot)["improve_adopt"])
    if step == "evaluate":
        typer.echo(im.evaluate_all(n_boot)["improve_adopt"])
    if step == "screen2":
        typer.echo(im.screen2())
    if step == "backtest2":
        typer.echo(im.backtest2(n_boot))


@app.command("ablation")
def ablation(
    tasks: str = typer.Option("rise_7,rise_30,lasting", help="Models to test, comma-separated."),
) -> None:
    """Feature report: retrain each model without each feature group, scored on the 2021 validation window."""
    from trendpulse.analysis import ablation as ab

    _logging("ablation")
    df = ab.run(tuple(t.strip() for t in tasks.split(",")))
    typer.echo(df.select("task", "candidate", "n_dropped", "trees", "retry", "change_mean"))
    typer.echo(f"written to {ab.OUT}")


@app.command("train-final")
def train_final() -> None:
    """Checkpoint 4: fit the final models (setup in use, all labelled rows) to data/models/."""
    from trendpulse.live import final_models

    _logging("final_models")
    typer.echo(final_models.train())


@app.command("weekly")
def weekly(
    skip_data: bool = typer.Option(False, help="Use the data already downloaded (no network)."),
) -> None:
    """Checkpoint 4: the weekly job. New data -> live features -> predictions -> track record -> data/live/out."""
    import os

    from trendpulse.live import weekly as wk

    if os.environ.get("TRENDPULSE_GOLD") != str(wk.LIVE_GOLD):
        # live labels and features go to their own gold folder; paths.GOLD is read at import time
        env = {**os.environ, "TRENDPULSE_GOLD": str(wk.LIVE_GOLD)}
        os.execve(sys.executable, [sys.executable, "-m", "trendpulse.cli", *sys.argv[1:]], env)
    _logging("weekly")
    status = wk.run(skip_data=skip_data)
    typer.echo({k: v for k, v in status.items() if k != "models"})


@app.command("state")
def state_cmd(
    action: str = typer.Argument(..., help="pack | unpack | summary"),
    which: str = typer.Argument("delta", help="pack: base or delta. unpack: the folder with the tar parts."),
    out: str = typer.Argument("state-out", help="pack: output folder."),
) -> None:
    """Checkpoint 4: pack / unpack the data the weekly GitHub job carries between runs."""
    from pathlib import Path

    from trendpulse.live import state

    if action == "pack":
        for p in state.pack(which, Path(out)):
            typer.echo(f"{p} {p.stat().st_size / 1e6:.0f} MB")
    elif action == "unpack":
        typer.echo(f"{state.unpack(Path(which))} files extracted")
    else:
        typer.echo(state.summary())


@app.command("checkpoint3-findings")
def checkpoint3_findings() -> None:
    """Checkpoint 3: survival, lead-lag, sequel DiD, and all figures (run after backtest-lgbm)."""
    from trendpulse.analysis import figures3, findings, survival

    _logging("checkpoint3_findings")
    for name, df in {**survival.run_all(), **findings.run_all()}.items():
        typer.echo(f"{name}: {df.height} rows")
    figures3.draw_all()


@app.command()
def db() -> None:
    """(Re)create the DuckDB views over the Parquet files."""
    from trendpulse.db import create_views

    typer.echo(f"views: {create_views()}")


if __name__ == "__main__":
    app()
