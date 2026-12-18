"""Download the data set from Kaggle into data/raw/.

If the download fails, download the zip from
https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes
and unzip the CSV files into data/raw/.
"""
import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from config import BRAND_FILES, RAW_DIR

URL = ("https://www.kaggle.com/api/v1/datasets/download/"
       "adityadesai13/used-car-dataset-ford-and-mercedes")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", type=Path, default=RAW_DIR)
    target = parser.parse_args().target

    if all((target / f"{name}.csv").exists() for name in BRAND_FILES):
        print(f"{target} already contains the nine brand files - nothing to do.")
        return

    zip_path = target.parent / "download" / "used-car-dataset.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if not zip_path.exists():
        print(f"Downloading {URL}")
        request = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=120) as response:
            zip_path.write_bytes(response.read())

    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            name = Path(info.filename).name
            if name.endswith(".csv") and name == info.filename:
                (target / name).write_bytes(archive.read(info))
    print("Files in", target, ":", ", ".join(sorted(p.name for p in target.glob("*.csv"))))


if __name__ == "__main__":
    main()
