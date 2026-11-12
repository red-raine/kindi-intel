import sys
from tools.prepost.run import run_cli

if __name__ == "__main__":
    raise SystemExit(run_cli(sys.argv[1:]))
