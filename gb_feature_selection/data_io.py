"""Compatibility entry point for existing dataset preparation commands."""
from gbfs.data_io import (
    Bundle, DATA_VERSION, DENY, MISSING, ROLES, demo, file_hash, load_bundle,
    main, prepare, transform_unlabeled_csv,
)

if __name__ == "__main__":
    main()
