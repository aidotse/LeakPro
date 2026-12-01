"""Run with python -m leakpro.ehr_engine <command> (or leakpro-ehr)."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
