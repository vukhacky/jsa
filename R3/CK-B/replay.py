"""Replay the release verifiers in an isolated copy and retain their fresh logs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import shutil
import subprocess
import sys

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("replay-results"))
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="ck_interval_") as scratch:
        tree = Path(scratch)
        shutil.copytree(source / "certificates", tree / "certificates")
        for name in ("BASELINE_MANIFEST.sha256", "requirements-core.txt", "check_certificate_structure.py"):
            shutil.copy2(source / name, tree / name)
        (tree / "audits").mkdir()
        for name in ("g5_run.log", "g7_run.log"):
            shutil.copy2(source / "audits" / name, tree / "audits" / name)
        scripts = [
            ("check_certificate_structure.py", "structure.log"),
            ("certificates/block_audit/verify_g5_compact_independent.py", "g5.log"),
            ("certificates/block_audit/verify_g7_independent.py", "g7.log"),
        ]
        for path, log in scripts:
            with (output / log).open("w") as stream:
                subprocess.run([sys.executable, "-u", str(tree / path)], cwd=tree,
                               stdout=stream, stderr=subprocess.STDOUT, check=True)
            print(f"Passed {path}. Results in {output / log}", flush=True)
if __name__ == "__main__":
    main()
