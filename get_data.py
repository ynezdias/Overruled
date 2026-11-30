"""
Get the big data files from the GitHub Release `data-v1` and unzip them into
data_pipeline/data/. The website doesn't need them. Tool D, the vote models and
the search scores do. Works on Mac, Windows and Linux.

    Mac/Linux:  python3 get_data.py
    Windows:    py get_data.py

Files you already have are skipped. While the repo is private, this needs the
GitHub CLI (https://cli.github.com), logged in with `gh auth login`. Or download
the .csv.gz files from the Release page into data_pipeline/data/ and run this
again to unzip them.
"""
import gzip
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

REPO, TAG = "ynezdias/Overruled", "data-v1"
DATA = Path(__file__).resolve().parent / "data_pipeline" / "data"
FILES = ["opinions_split.csv", "opinions_older_split.csv", "citations_all.csv", "citations_older.csv", "utterances.csv"]


def download(name: str) -> bool:
    if shutil.which("gh"):
        r = subprocess.run(["gh", "release", "download", TAG, "-R", REPO, "-p", name, "-D", str(DATA), "--clobber"],
                           capture_output=True, text=True)
        if r.returncode == 0:
            return True
    tmp = DATA / (name + ".part")
    try:                                        # works without gh once the repo is public
        with urllib.request.urlopen(f"https://github.com/{REPO}/releases/download/{TAG}/{name}", timeout=60) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(tmp, DATA / name)
        return True
    except OSError:
        tmp.unlink(missing_ok=True)
        return False


def main() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    failed = []
    for csv in FILES:
        out, gz = DATA / csv, DATA / (csv + ".gz")
        if out.exists():
            print(f"already here: {csv}")
            continue
        if not gz.exists():
            print(f"downloading:  {gz.name}", flush=True)
            if not download(gz.name):
                failed.append(gz.name)
                continue
        tmp = DATA / (csv + ".part")
        try:
            with gzip.open(gz, "rb") as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst)
        except (OSError, EOFError):
            tmp.unlink(missing_ok=True)
            print(f"damaged:      {gz.name}. Delete it and run this again.")
            failed.append(gz.name)
            continue
        os.replace(tmp, out)                    # never leaves a half-written CSV behind
        print(f"ready:        {csv}")
    if failed:
        print(f"\nNot ready: {', '.join(failed)}\n"
              "Log in with `gh auth login` and run this again, or download the files from\n"
              f"https://github.com/{REPO}/releases/tag/{TAG} into {DATA}\nand run this again.")
        return 1
    print("\nAll the big data files are ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
