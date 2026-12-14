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


@app.command()
def db() -> None:
    """(Re)create the DuckDB views over the Parquet files."""
    from trendpulse.db import create_views

    typer.echo(f"views: {create_views()}")


if __name__ == "__main__":
    app()
