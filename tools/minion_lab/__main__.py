"""Entrypoint so `python -m tools.minion_lab` runs the CLI."""
from tools.minion_lab import cli

if __name__ == "__main__":
    raise SystemExit(cli())
