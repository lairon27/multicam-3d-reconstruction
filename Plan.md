# Multi-Camera 3D Reconstruction Pipeline

## Мета проекту

Побудувати end-to-end pipeline для 3D реконструкції позицій людей з кількох синхронізованих камер.
Показати розуміння геометричного Computer Vision: калібрація камер, 2D детекція, тріангуляція, 3D візуалізація.

---

## Датасет

**EPFL Multi-Camera Pedestrian Video** (Laboratory, 4 people sequence)

### Що скачати

| Файл | Посилання |
|------|-----------|
| Camera 0 | https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/4p-c0.avi |
| Camera 1 | https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/4p-c1.avi |
| Camera 2 | https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/4p-c2.avi |
| Camera 3 | https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/4p-c3.avi |
| Калібрація | https://www.epfl.ch/labs/cvlab/wp-content/uploads/2018/08/calibration-4p.txt |
| Ground Truth | https://www.epfl.ch/labs/cvlab/wp-content/uploads/2018/08/gt_lab_6p.txt |
| Анотації (BB) | https://bitbucket.org/merayxu/multiview-object-tracking-dataset/src/master/EPFL/ |

### Підготовка відео

```bash
# Перекодувати якщо OpenCV не відкриває (Laboratory зазвичай ОК без цього)
ffmpeg -i 4p-c0.avi -c:v libx264 4p-c0.mp4
```

---

## Структура репозиторію

```
multicam-3d-reconstruction/
├── README.md
├── requirements.txt
├── .gitignore
├── configs/
│   └── calibration_4p.txt
├── data/
│   └── README.md                # інструкції де скачати відео (самі .avi НЕ комітити)
├── src/
│   ├── __init__.py
│   ├── calibration/
│   │   ├── __init__.py
│   │   ├── parse_epfl.py        # парсер калібраційного файлу EPFL
│   │   └── fisheye.py           # undistortion (якщо буде потрібно)
│   ├── detection/
│   │   ├── __init__.py
│   │   └── keypoints.py         # 2D детекція людей (YOLOv8 / MediaPipe)
│   ├── triangulation/
│   │   ├── __init__.py
│   │   ├── dlt.py               # Direct Linear Transform
│   │   └── midpoint.py          # midpoint triangulation
│   ├── reconstruction/
│   │   ├── __init__.py
│   │   └── pipeline.py          # end-to-end: відео → 2D → 3D
│   └── visualization/
│       ├── __init__.py
│       ├── plot_3d.py           # matplotlib / open3d 3D візуалізація
│       └── reprojection.py      # проекція 3D → 2D для валідації
├── notebooks/
│   └── demo.ipynb               # інтерактивна демка
├── scripts/
│   ├── reconstruct.py           # CLI точка входу
│   └── visualize.py
├── tests/
│   ├── test_dlt.py
│   └── test_calibration.py
└── assets/
    ├── pipeline_diagram.png
    └── demo.gif
```

---

## План роботи по етапах

### Етап 1 — Підготовка (1 день)

- [ ] Створити репо на GitHub
- [ ] Скачати відео (4 файли .avi) + калібрацію
- [ ] Перевірити що OpenCV читає кадри: `cv2.VideoCapture("4p-c0.avi")`
- [ ] Якщо не читає — перекодувати через FFmpeg
- [ ] Написати `.gitignore` (виключити .avi, .mp4, __pycache__, .venv)
- [ ] Написати `requirements.txt`

### Етап 2 — Калібрація та парсинг (1 день)

- [ ] Написати `parse_epfl.py` — парсер калібраційного файлу
- [ ] Розібратися з форматом: homography ground plane, head plane, degenerate cases
- [ ] Написати тест: завантажити калібрацію, перевірити розміри матриць
- [ ] Реалізувати проекцію точки з top-view координат в image координати через homography

### Етап 3 — 2D детекція (2-3 дні)

- [ ] Обрати детектор: YOLOv8 (ultralytics) для bounding box або MediaPipe для pose keypoints
- [ ] Прогнати детектор на кадрах з усіх 4 камер
- [ ] Зберегти детекції в структурований формат (JSON або CSV)
- [ ] Візуально перевірити: намалювати bounding boxes / keypoints на кадрах
- [ ] Порівняти з ground truth анотаціями з Bitbucket

### Етап 4 — Тріангуляція (2-3 дні)

- [ ] Реалізувати DLT (Direct Linear Transform) тріангуляцію
- [ ] На вхід: 2D точки з 2+ камер + калібраційні матриці
- [ ] На вихід: 3D координати
- [ ] Реалізувати midpoint метод як альтернативу
- [ ] Додати RANSAC для фільтрації outliers
- [ ] Написати тести: синтетичні 3D точки → проекція → тріангуляція → порівняння

### Етап 5 — Pipeline (1-2 дні)

- [ ] З'єднати все в `pipeline.py`: відео → детекція → matching між камерами → тріангуляція
- [ ] Matching: зіставити детекції однієї людини між різними камерами (по epipolar constraint або по temporal sync + position)
- [ ] Прогнати на повній послідовності

### Етап 6 — Візуалізація (1-2 дні)

- [ ] 3D plot позицій людей (matplotlib 3D scatter або Open3D)
- [ ] Reprojection overlay: спроектувати 3D результат назад на 2D і накласти на оригінальні кадри
- [ ] Порахувати reprojection error
- [ ] Зробити GIF/відео для README

### Етап 7 — Оформлення (1 день)

- [ ] README з діаграмою pipeline, результатами, GIF
- [ ] Docstrings в усіх модулях
- [ ] Інструкції як запустити (Quick Start)
- [ ] Метрики: mean reprojection error, порівняння з GT
- [ ] Ліцензія (MIT)

---

## Технології

| Що | Чим |
|----|-----|
| Мова | Python 3.10+ |
| CV | OpenCV, ultralytics (YOLOv8) або MediaPipe |
| Лінійна алгебра | NumPy, SciPy |
| Візуалізація | matplotlib, Open3D (опціонально) |
| Демо | Jupyter Notebook або Streamlit |
| Тести | pytest |

---

## Що це покаже роботодавцю

1. **Геометричне CV** — не просто "натренував YOLO", а розуміння калібрації, проекцій, тріангуляції
2. **Інженерний підхід** — модульна структура, тести, CLI, документація
3. **Релевантність** — multi-camera + 3D reconstruction це прямо те що потрібно для motion capture ролей
4. **End-to-end мислення** — від сирих відео до 3D результату з валідацією

---

## Додатково (якщо буде час)

- [ ] Додати другу сцену (Terrace або Basketball) і показати що pipeline генералізується
- [ ] Tracking: з'єднати 3D позиції між кадрами (простий Hungarian algorithm)
- [ ] Порівняти DLT vs midpoint vs OpenCV `triangulatePoints`
- [ ] Streamlit демо з завантаженням власного відео
- [ ] Docker контейнер для відтворюваності 