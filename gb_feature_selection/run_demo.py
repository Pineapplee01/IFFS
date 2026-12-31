"""Backward-compatible synthetic demo. See python -m gbfs --help for other tasks."""
import sys
from gbfs.cli import main
from gbfs.simulation import FIELDS, fixture

if __name__ == "__main__":
    main(["demo", *sys.argv[1:]])
