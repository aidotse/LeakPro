"""Command line interface.

    leakpro-ehr run       [--config config/attack.yaml] [--output-dir output] [--source postgres]
    leakpro-ehr check                      # env report + lineage-leak self test
    leakpro-ehr env [--json]               # interpreter / deps / embedding model
    leakpro-ehr show-config
    leakpro-ehr init-db [--drop]           # create the required PostgreSQL schema
    leakpro-ehr load-db [--data-dir DIR]   # load the JSON sample into the database

Equivalently: python -m leakpro.ehr_engine <command>.

Database commands need a reachable PostgreSQL (default: local Docker container leakpro-pg,
URL overridable via LEAKPRO_DATABASE_URL).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .report import write_reports
from .runner import load_config, resolve_data_dir, run


def _add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        default=None,
        help="YAML config (default: none -> built-in defaults)",
    )
    parser.add_argument("--data-dir", default=None, help="override data directory")
    parser.add_argument("--output-dir", default=None, help="override output directory")
    parser.add_argument(
        "--threat-model",
        choices=("tm1", "tm2", "tm3"),
        default=None,
        help="override threat model",
    )
    parser.add_argument(
        "--permutations", type=int, default=None, help="Monte-Carlo permutations"
    )
    parser.add_argument(
        "--source",
        choices=("postgres",),
        default=None,
        help="attack-side record source; PostgreSQL is required",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="small subset: fewer attacks, small permutation count",
    )


def _build_config(args: argparse.Namespace) -> dict:
    cfg = load_config(args.config)
    for name in ("data_dir", "output_dir", "threat_model", "permutations", "source"):
        value = getattr(args, name, None)
        if value is not None:
            cfg[name] = value
    if getattr(args, "quick", False):
        cfg.update(
            {
                "linkage_backends": ["char", "structural"],
                "section_backends": ["char"],
                "section_max_pairs": 400,
                "clinician_backends": ["word"],
                "inference_secrets": ["top_heading"],
                "inference_attacks": 40,
                "singling_out_cols": [1],
                "singling_out_attacks": 30,
                "permutations": 100,
            }
        )
    return cfg


def cmd_run(args: argparse.Namespace) -> int:
    """run: execute the audit described by the config."""
    cfg = _build_config(args)
    try:
        data_dir = resolve_data_dir(cfg)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr) # noqa: T201
        return 2
    if not data_dir.is_dir():
        print(f"error: data dir not found: {data_dir}", file=sys.stderr)   # noqa: T201
        return 2
    cfg["data_dir"] = str(data_dir)

    results = run(cfg, progress=lambda msg: print(f"  {msg}", flush=True)) # noqa: T201
    paths = write_reports(results, cfg["output_dir"])

    from .report import format_console  # noqa: PLC0415

    print(format_console(results))   # noqa: T201
    print(f"wrote {paths['json']}")  # noqa: T201
    print(f"wrote {paths['html']}")  # noqa: T201
    print(f"wrote {paths['text']}")  # noqa: T201
    return 0


def cmd_check(_args: argparse.Namespace) -> int:
    """check: run the lineage-wall test suite."""
    import pytest  # noqa: PLC0415

    from .environment import environment_report, format_report  # noqa: PLC0415

    print(format_report(environment_report())) # noqa: T201
    print() # noqa: T201
    tests = Path(__file__).resolve().parent.parent / "tests" / "ehr_attacks"
    return pytest.main(["-q", str(tests / "test_no_lineage_leak.py")])


def cmd_env(args: argparse.Namespace) -> int:
    """env: print the environment report; exit nonzero when unhealthy."""
    from .environment import environment_report, format_report  # noqa: PLC0415

    report = environment_report(args.data_dir)
    print(format_report(report)) # noqa: T201
    if args.json:
        print() # noqa: T201
        print(json.dumps(report, indent=2, default=str)) # noqa: T201
    return 0 if report["ok"] else 1


def cmd_show_config(args: argparse.Namespace) -> int:
    """show-config: load and validate the config file, then exit."""
    cfg = load_config(args.config)
    print(json.dumps(cfg, indent=2, default=str)) # noqa: T201
    return 0


def _db_unavailable(exc: BaseException) -> int:
    """Print a connection/import diagnostic for the database commands."""
    print(f"error: database unavailable: {exc}", file=sys.stderr) # noqa: T201
    print( # noqa: T201
        "hint: install the project dependencies (`pip install -e .`) and start the "
        "container (`docker start leakpro-pg`); URL override: LEAKPRO_DATABASE_URL",
        file=sys.stderr,
    )
    return 2


def cmd_init_db(args: argparse.Namespace) -> int:
    """init-db: create the canonical schema in the database."""
    try:
        from .data.db import get_url, init_schema  # noqa: PLC0415
    except ImportError as exc:
        return _db_unavailable(exc)
    try:
        tables = init_schema(drop_first=args.drop)
    except BaseException as exc: # noqa: BLE001 -- surface driver errors uniformly
        return _db_unavailable(exc)
    print(f"schema ready at {get_url()}") # noqa: T201
    for name in tables:
        print(f"  {name}") # noqa: T201
    return 0


def cmd_load_db(args: argparse.Namespace) -> int:
    """load-db: read the JSON sample and replace the database contents."""
    data_dir = resolve_data_dir({"data_dir": args.data_dir})
    if not data_dir.is_dir():
        print(f"error: data dir not found: {data_dir}", file=sys.stderr) # noqa: T201
        return 2
    try:
        from .data.db import init_schema, table_counts, write_sample  # noqa: PLC0415
        from .data.loader import counts, load_sample  # noqa: PLC0415
    except ImportError as exc:
        return _db_unavailable(exc)
    sample = load_sample(data_dir)
    try:
        init_schema()
        written = write_sample(sample)
    except BaseException as exc: # noqa: BLE001 -- surface driver errors uniformly
        return _db_unavailable(exc)
    for kind, census in counts(sample).items():
        print(f"{kind}: {census['records']} records / {census['notes']} notes / {census['sections']} sections") # noqa: T201
    for table, n_rows in table_counts().items():
        print(f"  {table}: {n_rows} rows (wrote {written[table]})") # noqa: T201
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser (leakpro-ehr entry point)."""
    parser = argparse.ArgumentParser(
        prog="leakpro-ehr",
        description="Privacy attacks against a synthetic EHR cohort.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="execute configured attacks")
    _add_config_args(run_p)
    run_p.set_defaults(func=cmd_run)

    check_p = sub.add_parser("check", help="run the lineage-leak self test")
    check_p.set_defaults(func=cmd_check)

    env_p = sub.add_parser(
        "env", help="report interpreter, dependencies and embedding availability"
    )
    env_p.add_argument("--data-dir", default=None, help="sample to probe")
    env_p.add_argument(
        "--json", action="store_true", help="also print the machine-readable report"
    )
    env_p.set_defaults(func=cmd_env)

    show_p = sub.add_parser("show-config", help="print the effective config")
    show_p.add_argument("--config", default=None)
    show_p.set_defaults(func=cmd_show_config)

    init_p = sub.add_parser("init-db", help="create the canonical PostgreSQL schema")
    init_p.add_argument("--drop", action="store_true", help="drop existing tables first")
    init_p.set_defaults(func=cmd_init_db)

    load_p = sub.add_parser("load-db", help="load the JSON sample into the database")
    load_p.add_argument("--data-dir", default=None, help="sample directory (default: resolved data_dir)")
    load_p.set_defaults(func=cmd_load_db)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse argv and dispatch to the chosen subcommand."""
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
