"""Create a clean fa1531f benchmark tree. Never edit a user's checkout."""
import argparse
from pathlib import Path
import subprocess

BASE = "fa1531f46c27f85ece2b2785e25f43a91f1160d4"


def prepare(repo: Path, dest: Path, extend: bool):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args])
    paths = git("ls-tree", "-r", "--name-only", BASE, "--", "engine", "csrc", "start.py")
    dest.mkdir(exist_ok=False, parents=True)
    changes = {"csrc/attn_indexed.asc": 4, "engine/ops_attn.py": 1}
    for name in paths.decode().splitlines():
        content = git("show", f"{BASE}:{name}")
        if extend and name in changes:
            if content.count(b"66048") != changes.pop(name):
                raise ValueError(f"unexpected stride in {name}")
            content = content.replace(b"66048", b"66560")
        target = dest / name
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(content)
    if extend and changes:
        raise ValueError("incomplete control tree")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("repo", type=Path, help="TPOT41 checkout with fa1531f in its history")
    cli.add_argument("dest", type=Path, help="new directory")
    cli.add_argument("--extend", action="store_true", help="allow 512K user tokens plus system and output")
    args = cli.parse_args()
    prepare(args.repo, args.dest, args.extend)
