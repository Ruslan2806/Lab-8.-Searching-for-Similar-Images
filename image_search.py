from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def list_images(root: str | Path) -> list[Path]:
    root = Path(root)
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def dataset_signature(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        stat = path.stat()
        digest.update(f"{path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def _read_rgb(path: str | Path) -> np.ndarray | None:
    # imdecode handles Unicode paths on Windows as well as ordinary paths.
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image is not None else None


def extract_descriptors(image: np.ndarray, max_features: int = 1200) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    sift = cv2.SIFT_create(nfeatures=max_features)
    _, descriptors = sift.detectAndCompute(gray, None)
    if descriptors is None:
        return np.empty((0, 128), dtype=np.float32)
    return descriptors.astype(np.float32, copy=False)


def train_vocabulary(paths: list[Path], clusters: int, max_descriptors: int,
                     seed: int = 42, progress=None) -> MiniBatchKMeans:
    rng = np.random.default_rng(seed)
    reservoir = np.empty((0, 128), dtype=np.float32)
    for i, path in enumerate(paths):
        image = _read_rgb(path)
        if image is not None:
            desc = extract_descriptors(image)
            if len(desc):
                reservoir = np.concatenate((reservoir, desc))
                if len(reservoir) > max_descriptors * 1.25:
                    chosen = rng.choice(len(reservoir), max_descriptors, replace=False)
                    reservoir = reservoir[chosen]
        if progress:
            progress((i + 1) / max(1, len(paths)) * 0.65, f"Обучение словаря: {i + 1}/{len(paths)}")
    if len(reservoir) < clusters:
        raise ValueError(f"Недостаточно ключевых точек ({len(reservoir)}) для {clusters} кластеров. Добавьте изображения или уменьшите словарь.")
    if len(reservoir) > max_descriptors:
        reservoir = reservoir[rng.choice(len(reservoir), max_descriptors, replace=False)]
    model = MiniBatchKMeans(n_clusters=clusters, random_state=seed, batch_size=min(4096, max(256, clusters * 3)),
                            n_init=3, reassignment_ratio=0.01)
    model.fit(reservoir)
    return model


def encode_image(image: np.ndarray, model: MiniBatchKMeans) -> np.ndarray:
    descriptors = extract_descriptors(image)
    vector = np.zeros(model.n_clusters, dtype=np.float32)
    if len(descriptors):
        labels = model.predict(descriptors)
        vector = np.bincount(labels, minlength=model.n_clusters).astype(np.float32)
        vector /= max(float(vector.sum()), 1.0)
    return vector


def build_index(paths: list[Path], model: MiniBatchKMeans, progress=None) -> pd.DataFrame:
    rows = []
    for i, path in enumerate(paths):
        image = _read_rgb(path)
        if image is None:
            continue
        rows.append({"id": len(rows), "path": str(path.resolve()), "vector": encode_image(image, model).tolist()})
        if progress:
            progress(0.65 + (i + 1) / max(1, len(paths)) * 0.35, f"Индексирование: {i + 1}/{len(paths)}")
    return pd.DataFrame(rows, columns=["id", "path", "vector"])


def save_artifacts(model, index: pd.DataFrame, artifact_dir: str | Path, signature: str) -> None:
    import joblib
    folder = Path(artifact_dir)
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / "vocabulary.joblib")
    index.to_json(folder / "index.json", orient="records", force_ascii=False)
    (folder / "metadata.json").write_text(json.dumps({"signature": signature}, ensure_ascii=False), encoding="utf-8")


def load_artifacts(artifact_dir: str | Path, signature: str):
    import joblib
    folder = Path(artifact_dir)
    metadata_file = folder / "metadata.json"
    if not metadata_file.exists():
        return None
    try:
        if json.loads(metadata_file.read_text(encoding="utf-8")).get("signature") != signature:
            return None
        model = joblib.load(folder / "vocabulary.joblib")
        index = pd.read_json(folder / "index.json", orient="records")
        return model, index
    except (OSError, ValueError, KeyError, EOFError):
        return None


def search(query: np.ndarray, index: pd.DataFrame, k: int) -> pd.DataFrame:
    if index.empty:
        return index.assign(distance=pd.Series(dtype=float))
    vectors = np.asarray(index["vector"].tolist(), dtype=np.float32)
    count = min(max(1, int(k)), len(index))
    try:
        import faiss  # type: ignore
        # Cosine distance = 1 - inner product for L2-normalized vectors.
        db = vectors.copy()
        q = np.asarray(query, dtype=np.float32).reshape(1, -1).copy()
        faiss.normalize_L2(db)
        faiss.normalize_L2(q)
        faiss_index = faiss.IndexFlatIP(db.shape[1])
        faiss_index.add(db)
        similarities, ids = faiss_index.search(q, count)
        result = index.iloc[ids[0]].copy()
        result["distance"] = 1.0 - similarities[0]
        return result.sort_values("distance")
    except ImportError:
        nn = NearestNeighbors(n_neighbors=count, metric="cosine", algorithm="brute", n_jobs=-1)
        nn.fit(vectors)
        distances, ids = nn.kneighbors(np.asarray(query, dtype=np.float32).reshape(1, -1))
        result = index.iloc[ids[0]].copy()
        result["distance"] = distances[0]
        return result.sort_values("distance")
