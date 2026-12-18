from pathlib import Path
import hashlib

import numpy as np
import streamlit as st
from PIL import Image, ImageOps

from image_search import (build_index, dataset_signature, encode_image, list_images,
                          load_artifacts, save_artifacts, search, train_vocabulary)

ROOT = Path(__file__).parent
IMAGE_DIR = ROOT / "data" / "images"
TRAIN_IMAGE_DIR = ROOT / "data" / "train_caltech256"
ARTIFACT_DIR = ROOT / "artifacts"

st.set_page_config(page_title="Поиск похожих изображений", page_icon="🔎", layout="wide")
st.title("Поиск похожих изображений")
st.write("Загрузите изображение")

with st.sidebar:
    st.header("База изображений")
    st.caption(f"Каталог: `{IMAGE_DIR.relative_to(ROOT)}/`")
    st.caption(f"Обучение словаря: `{TRAIN_IMAGE_DIR.relative_to(ROOT)}/` (Caltech-256, классы VOC)")
    clusters = st.select_slider("Размер визуального словаря", options=[64, 128, 256, 512, 1024], value=256)
    max_desc = st.select_slider("Дескрипторов для обучения", options=[20000, 50000, 100000, 200000], value=50000)
    k = st.slider("Количество результатов", min_value=1, max_value=20, value=6)
    force_rebuild = st.button("Построить индекс заново", type="primary")

paths = list_images(IMAGE_DIR)
train_paths = list_images(TRAIN_IMAGE_DIR)
if not paths:
    st.warning(f"Каталог `{IMAGE_DIR.relative_to(ROOT)}` пуст. Добавьте изображения в `data/images/`, затем перестройте индекс.")
    st.stop()
if not train_paths:
    st.error(f"Не найдены обучающие изображения в `{TRAIN_IMAGE_DIR.relative_to(ROOT)}/`. Сначала выполните `python scripts/download_caltech256.py`.")
    st.stop()

signature = hashlib.sha256(
    f"{dataset_signature(paths)}:{dataset_signature(train_paths)}:{clusters}:{max_desc}:caltech256-v1".encode()
).hexdigest()
cached = None if force_rebuild else load_artifacts(ARTIFACT_DIR, signature)
if cached:
    model, index = cached
    st.sidebar.success(f"Индекс готов: {len(index)} изображений")
else:
    st.info(f"Для обучения словаря: **{len(train_paths)}** изображений Caltech-256 по доступным классам VOC. В базе поиска: **{len(paths)}** изображений Pascal VOC.")
    if st.button("Построить индекс", type="primary", key="build") or force_rebuild:
        bar = st.progress(0.0, text="Подготовка...")
        try:
            model = train_vocabulary(train_paths, clusters, max_desc,
                                     progress=lambda value, message: bar.progress(value, text=message))
            index = build_index(paths, model,
                                progress=lambda value, message: bar.progress(value, text=message))
            if index.empty:
                raise ValueError("Не удалось прочитать изображения из набора.")
            save_artifacts(model, index, ARTIFACT_DIR, signature)
            st.success(f"Индекс построен: {len(index)} изображений.")
            st.rerun()
        except Exception as exc:
            st.error(str(exc))
            st.stop()
    st.stop()

uploaded = st.file_uploader("Выберите изображение", type=["png", "jpg", "jpeg", "webp", "tiff", "bmp"])
if uploaded:
    try:
        query_image = ImageOps.exif_transpose(Image.open(uploaded)).convert("RGB")
        left, right = st.columns([1, 2])
        with left:
            st.subheader("Запрос")
            st.image(query_image, use_container_width=True)
        query = encode_image(np.asarray(query_image), model)
        if not query.any():
            st.warning("На изображении не обнаружены SIFT ключевые точки. Попробуйте изображение с большей детализацией.")
        else:
            results = search(query, index, k)
            with right:
                st.subheader("Похожие изображения")
                columns = st.columns(3)
                for position, (_, row) in enumerate(results.iterrows()):
                    with columns[position % 3]:
                        try:
                            st.image(row["path"], use_container_width=True)
                            st.caption(f"#{int(row['id'])} · расстояние {row['distance']:.3f}")
                            st.caption(str(Path(row["path"]).relative_to(ROOT)))
                        except (OSError, ValueError):
                            st.warning(f"Не удалось загрузить: {row['path']}")
    except Exception as exc:
        st.error(f"Не удалось обработать изображение: {exc}")
