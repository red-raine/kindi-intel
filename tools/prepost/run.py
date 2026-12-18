import sys

from tools.prepost.helpers import run_arm
from tools.prepost.run_impl import (
    summarize,
    compare_runs,
    selftest,
    run_cli,
)


def main(argv=None):
    return run_cli(argv or sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
