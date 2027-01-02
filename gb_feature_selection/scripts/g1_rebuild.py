"""Check the published G1 files, replaying with hash-verified original sources."""
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from reproduction.sources import ROOT, restore_sources


def main():
    if not __debug__:
        sys.exit("assertions required")
    with TemporaryDirectory() as tmp:
        stage = Path(tmp) / "gb_feature_selection"
        manifest = restore_sources("g1", stage)
        archive = Path("verified/g1_20270101_173036")
        shutil.copytree(ROOT / archive, stage / archive)
        if "--all" in sys.argv or "--replay" in sys.argv:
            for section in ("prior", "derived"):
                for name in manifest[section]:
                    target = (stage / name).resolve()
                    if not target.is_relative_to(stage.resolve()):
                        raise ValueError(name)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(ROOT / name, target)
        subprocess.run([sys.executable, "-B", "-m", "scripts.g1_rebuild", *sys.argv[1:]],
                       cwd=stage, check=True)


if __name__ == "__main__":
    main()
