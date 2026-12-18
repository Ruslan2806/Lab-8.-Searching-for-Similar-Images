"""Download and extract the Pascal VOC 2007 train/validation images."""
from pathlib import Path
import tarfile
import urllib.request

URL = "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/VOCtrainval_06-Nov-2007.tar"
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "images"
ARCHIVE = ROOT / "data" / "VOCtrainval_06-Nov-2007.tar"


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        print("Downloading Pascal VOC 2007 train/validation archive (~439 MB)...")
        urllib.request.urlretrieve(URL, ARCHIVE)
    print("Extracting JPEGImages...")
    with tarfile.open(ARCHIVE) as archive:
        members = [m for m in archive.getmembers() if "/JPEGImages/" in m.name and m.isfile()]
        for member in members:
            member.name = Path(member.name).name
            archive.extract(member, DEST, filter="data")
    print(f"Extracted {len(members)} images to {DEST}")


if __name__ == "__main__":
    main()
