from pathlib import Path
import random
import tarfile

DOWNLOAD_PAGE = "https://data.caltech.edu/records/nyy15-4j048"
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
ARCHIVE = DATA_DIR / "256_ObjectCategories.tar"
DEST = DATA_DIR / "train_caltech256"
SAMPLE_SIZE = 200
SEED = 42

VOC_TO_CALTECH = {
    "person": ["people"],
    "bird": ["cormorant", "duck", "goose", "hummingbird", "ibis-101", "ostrich", "owl", "penguin", "swan"],
    "dog": ["dog", "greyhound"],
    "horse": ["horse"],
    "aeroplane": ["airplanes-101"],
    "bicycle": ["mountain-bike", "touring-bike"],
    "boat": ["canoe", "kayak", "ketch-101", "speed-boat"],
    "bus": ["school-bus"],
    "car": ["car-side-101", "car-tire"],
    "motorbike": ["motorbikes-101"],
    "bottle": ["wine-bottle"],
    "diningtable": ["picnic-table"],
    "pottedplant": ["bonsai-101", "fern", "palm-tree", "sunflower-101", "cactus"],
    "tvmonitor": ["computer-monitor", "video-projector"],
}


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        raise SystemExit(
            "Архив не найден. Скачайте 256_ObjectCategories.tar через браузер со страницы "
            f"{DOWNLOAD_PAGE}, сохраните его по пути {ARCHIVE}, затем запустите скрипт повторно."
        )

    try:
        with tarfile.open(ARCHIVE, "r:*") as archive:
            by_category = {}
            for member in archive.getmembers():
                path = Path(member.name)
                if (member.isfile() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
                        and len(path.parts) >= 3):
                    folder = path.parts[-2]
                    category = folder.split(".", 1)[1] if "." in folder and folder.split(".", 1)[0].isdigit() else folder
                    by_category.setdefault(category, []).append(member)

            available = {
                voc_class: [name for name in class_names if name in by_category]
                for voc_class, class_names in VOC_TO_CALTECH.items()
            }
            available = {name: categories for name, categories in available.items() if categories}
            if not available:
                raise RuntimeError("Не найдены папки классов Caltech-256, соответствующие Pascal VOC.")

            rng = random.Random(SEED)
            class_names = sorted(available)
            base, extra = divmod(SAMPLE_SIZE, len(class_names))
            selected = []
            for position, voc_class in enumerate(class_names):
                quota = base + (position < extra)
                candidates = [member for category in available[voc_class] for member in by_category[category]]
                if len(candidates) < quota:
                    raise RuntimeError(f"Для класса {voc_class} доступно {len(candidates)} изображений, нужно {quota}.")
                selected.extend((voc_class, member) for member in rng.sample(candidates, quota))

            if DEST.exists():
                for file in DEST.rglob("*"):
                    if file.is_file():
                        file.unlink()
            DEST.mkdir(parents=True, exist_ok=True)
            for voc_class, member in selected:
                caltech_class = Path(member.name).parent.name
                target_dir = DEST / voc_class / caltech_class
                target_dir.mkdir(parents=True, exist_ok=True)
                target = target_dir / Path(member.name).name
                with archive.extractfile(member) as source, target.open("wb") as output:
                    output.write(source.read())
    except Exception:
        raise
    ARCHIVE.unlink(missing_ok=True)

    print(f"Extracted {len(selected)} images from {len(available)} VOC-related classes to {DEST}")


if __name__ == "__main__":
    main()
