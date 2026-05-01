# cv-2gis-buildings

CV-инструмент для распознавания зданий на тайлах **2GIS map z=18** через Computer Vision.
Принимает грубо нарисованную зону, возвращает векторные полигоны building-объектов и их кластеры.

## Что делает

1. Скачивает 2GIS map z=18 тайлы для bbox зоны.
2. Сегментирует домики по цветовой HSV-маске (бежевые + чисто-белые) с исключением серого асфальта.
3. Вычитает OSM highway/path/footway/track (через Overpass API) — буфер 10м.
4. Watershed split через `distance_transform` для разделения слипшихся домов.
5. Фильтры контуров: площадь 25–8000 px², aspect-ratio ≤ 4:1, solidity ≥ 0.55.
6. Пост-фильтр: центроид ≥ 5м от OSM-highway.
7. DBSCAN-кластеризация центроидов + `concave_hull` outline.

## Точность (на тестовой зоне Олха–Б.Луг, ~12 км²)

| версия | buildings | комментарий |
|--------|----------:|-------------|
| v1 | 607 | RGB-эвристика |
| v2 | 1379 | + HSV + OSM-roads + DBSCAN |
| v3 | 1345 | + 5×5 OPEN + post-filter highway |
| v4 | 1391 | + path/footway + 7×7 OPEN + solidity |
| **v5** | **1457** | + watershed split, без MORPH_CLOSE |

Остаточные ошибки на v5 — 3-5% (длинные ряды гаражей + одиночные «дома» в открытом поле). Приемлемо для агрегатной модели.

## Установка

```bash
pip install -r requirements.txt
```

Зависимости: opencv-python, geopandas, shapely>=2.0, scikit-learn, requests, pyproj, pillow, numpy, pandas, matplotlib.

## Использование

### 1. Подготовить shapefile с зонами
В QGIS грубо обведите интересующую территорию (полигон). Сохраните как `.shp` или `.gpkg` в любом CRS — скрипт сам перепроецирует в EPSG:4326.

### 2. Запустить распознавание

```bash
python process_zone.py --zones zones.shp --out out/
```

Опции:
- `--zoom 18` — уровень детализации тайлов (default 18, не меняй без необходимости)
- `--tile-cache ~/.cache/cv-2gis-buildings/tiles_z18` — кеш тайлов между прогонами
- `--api-key` или env `GIS2_API_KEY` — 2GIS Places API key (для будущего verify-pass)
- `--proxy` или env `CV_PROXY` — прокси для Overpass (напр., `http://127.0.0.1:10809`)

### 3. Сделать визуальный overlay

```bash
python render_overlay.py \
    --results out/zone_results.gpkg \
    --pano out/zone_0_2gis_z18.png \
    --zones zones.shp \
    --out out/zone_0_overlay.png
```

## Выходные файлы

```
out/
  zone_results.gpkg
    layer cv_buildings   — Polygon, EPSG:3395, атрибуты zone, px_area, approx_m2
    layer dbscan_clusters — Polygon, EPSG:3395, атрибуты cluster_id, n_buildings
  zone_0_2gis_z18.png   — собранная панорама из тайлов
  zone_0_overlay.png    — overlay с разметкой (после render_overlay.py)
```

## Контекст

Инструмент создан для проекта **транспортной модели Иркутской агломерации** для дозаполнения отсутствующих контуров застройки в сёлах и пригородах (где WU-канон содержит только заглушки-полигоны без детализации). После CV-прохода по такой зоне получаем реальные building-полигоны для последующего SQ-распределения.

## Ограничения

- Тайл-провайдер 2GIS — ограничения по rate-limit и территории (РФ + СНГ). Зоны вне покрытия дадут пустые тайлы.
- Точность ~95% на индивидуальной застройке (СНТ, частный сектор). На индустриальных зонах хуже из-за больших монотонных текстур.
- Линии гаражей / навесы / ряды складских боксов могут давать линейные false-positive — фильтруются по aspect-ratio + solidity, но не на 100%.
- Workflow требует проверки overlay глазами на каждой новой зоне.

## Roadmap

- [ ] U-Net семантическая сегментация на 200+ размеченных тайлах (вытянуть точность до 98%)
- [ ] Verify-pass через 2GIS Places API (точечная проверка центроидов CV-полигонов)
- [ ] Параллелизация по зонам (multiprocessing)
- [ ] CLI-флаг `--multi-zoom` для генерации overlay на 16/17/18

## Лицензия

MIT.
