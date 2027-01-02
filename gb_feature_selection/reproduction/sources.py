"""Restore the exact source layout used by a published experiment, outside the checkout."""
from hashlib import sha256
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "reproduction" / "frozen"
STUDIES = {
    "p2": ("p2_20270101_015029", "analysis_code_and_protocol"),
    "c1": ("c1_20270101_165113", "code_and_protocol_sha256"),
    "g1": ("g1_20270101_173036", "source"),
}


def restore_sources(study, destination):
    archive, section = STUDIES[study]
    manifest = ROOT / "verified" / archive / "manifest.json"
    records = json.loads(manifest.read_text(encoding="utf-8"))
    destination.mkdir(exist_ok=False)
    for name, expected in records[section].items():
        target = (destination / name).resolve()
        if not target.is_relative_to(destination.resolve()):
            raise ValueError(name)
        source = verified_source(study, name, expected)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return records


def verified_source(study, name, expected):
    """Resolve an original path only when the bytes match the recorded digest."""
    current = ROOT / name
    frozen = FROZEN / name
    if frozen.suffix == ".py":
        frozen = frozen.with_suffix(".py.src")
    if name == "scripts/run_a100.sh":
        frozen = ROOT / {"p2": "scripts/archived/p2/run_a100.sh",
                         "c1": "reproduction/c1/run_a100.sh",
                         "g1": "scripts/g1_run_a100.sh"}[study]
    for source in (current, frozen):
        if not source.resolve().is_relative_to(ROOT):
            raise ValueError(name)
        if source.is_file() and sha256(source.read_bytes()).hexdigest() == expected:
            return source
    raise ValueError(f"Source mismatch for {study}: {name}")
