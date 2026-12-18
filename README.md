# Поиск похожих изображений

Приложение обучает визуальный словарь на выборке из 200 изображений Caltech-256, а отдельную базу поиска строит по Pascal VOC. 

## Запуск

```bash
python -m venv .venv
source .venv/bin/activate  
pip install -r requirements.txt
python scripts/download_caltech256.py
python scripts/download_voc.py
streamlit run app.py
```