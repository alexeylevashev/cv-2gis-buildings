"""CV-pipeline для распознавания зданий на тайлах 2GIS map z=18.

Использование:
    python process_zone.py --zones zones.shp --out out_dir/
    python process_zone.py --zones zone.gpkg --out out/ --zoom 18

Параметры:
    --zones      shapefile/gpkg с полигонами зон (любой CRS)
    --out        директория для результатов
    --zoom       уровень тайлов 2GIS (по умолчанию 18)
    --tile-cache директория кеша тайлов (переиспользуется между прогонами)
    --api-key    2GIS API key (или переменная окружения GIS2_API_KEY)
    --proxy      HTTP/HTTPS прокси (или переменная окружения CV_PROXY)
    --no-2gis-check  пропустить sample-проверку через 2GIS Places API

Алгоритм (v5):
  1. Скачать тайлы 2GIS map z=18 для bbox каждой зоны
  2. HSV-маска зданий (cream + white) минус road_gray
  3. OSM-вычитание дорог (highway, path, footway, track, ...) — буфер 10м
  4. MORPH_OPEN 7×7 (без CLOSE — соседние не слипаются)
  5. Watershed split через distance_transform — разделение слипшихся объектов
  6. findContours + фильтры: area 25-8000 px², aspect-ratio ≤ 4:1, solidity ≥ 0.55
  7. Пост-фильтр: центроид ≥ 5 м от OSM-highway
  8. DBSCAN clusters + concave_hull для outline

Выход (в --out):
  zone_results.gpkg
    layer cv_buildings: Polygon-ы зданий (EPSG:3395)
    layer dbscan_clusters: alpha-shape по кластерам зданий
  zone_<id>_2gis_z<zoom>.png — панорама собранных тайлов
"""
import argparse, os, sys, io, math, time, json, subprocess
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import numpy as np
import pandas as pd
import geopandas as gpd
import requests
from shapely.geometry import Point, Polygon, MultiPoint, LineString, MultiLineString
from shapely.ops import unary_union
from shapely import concave_hull
from sklearn.cluster import DBSCAN
from PIL import Image
import cv2
from pyproj import Transformer

DEFAULT_TILE_CACHE = os.path.expanduser("~/.cache/cv-2gis-buildings/tiles_z18")
DEFAULT_API_KEY = "8d014ac1-d4c1-47cb-98d4-ec0c96dcc9c4"  # demo key (1000 req/month)
HEADERS = {"User-Agent": "cv-2gis-buildings/1.0"}


def lonlat_to_tile(lon, lat, z):
    n = 2 ** z
    x = (lon + 180) / 360 * n
    lat_rad = math.radians(lat)
    y = (1 - math.log(math.tan(lat_rad) + 1 / math.cos(lat_rad)) / math.pi) / 2 * n
    return x, y


def tile_to_lonlat(x, y, z):
    n = 2 ** z
    lon = x / n * 360 - 180
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return lon, lat


def fetch_tile(x, y, z, out_file):
    if os.path.exists(out_file) and os.path.getsize(out_file) > 500:
        return True
    url = f"https://tile2.maps.2gis.com/tiles?x={x}&y={y}&z={z}&v=1.5"
    proc = subprocess.run(
        ["curl.exe", "-sS", "-o", out_file,
         "-H", "User-Agent: Mozilla/5.0",
         "-H", "Referer: https://2gis.ru/",
         url],
        capture_output=True, timeout=20,
    )
    return proc.returncode == 0 and os.path.exists(out_file) and os.path.getsize(out_file) > 500


def fetch_osm_highways(minx, miny, maxx, maxy, proxies):
    """OSM highways через Overpass для bbox. Returns Shapely MultiLineString or None."""
    ovp = f"""
    [out:json][timeout:90];
    way["highway"~"motorway|trunk|primary|secondary|tertiary|residential|unclassified|service|track|path|footway|cycleway|pedestrian|living_street"]
        ({miny},{minx},{maxy},{maxx});
    out geom;
    """
    mirrors = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
    ]
    for url in mirrors:
        try:
            r = requests.post(url, data={"data": ovp}, headers=HEADERS,
                              proxies=proxies, timeout=120)
            if r.status_code == 200:
                data = r.json()
                lines = []
                for el in data.get("elements", []):
                    if el.get("type") == "way" and el.get("geometry"):
                        coords = [(p["lon"], p["lat"]) for p in el["geometry"]]
                        if len(coords) >= 2:
                            lines.append(LineString(coords))
                return MultiLineString(lines) if lines else None
        except Exception as e:
            print(f"  Overpass {url}: {e}", flush=True)
    return None


def process_zone(zone_geom, zi, args):
    """Обрабатывает одну зону. Возвращает (buildings, clusters)."""
    minx, miny, maxx, maxy = zone_geom.bounds
    print(f"  bbox lon={minx:.4f}..{maxx:.4f} lat={miny:.4f}..{maxy:.4f}", flush=True)

    # Tile bounds
    x1, y2 = lonlat_to_tile(minx, miny, args.zoom)
    x2, y1 = lonlat_to_tile(maxx, maxy, args.zoom)
    x_min, x_max = int(math.floor(x1)), int(math.ceil(x2))
    y_min, y_max = int(math.floor(y1)), int(math.ceil(y2))
    n_tiles = (x_max - x_min + 1) * (y_max - y_min + 1)
    print(f"  tiles {x_min}-{x_max} × {y_min}-{y_max} = {n_tiles}", flush=True)
    if n_tiles > 5000:
        print(f"  too many tiles ({n_tiles}), increase --max-tiles", flush=True)
        return [], []

    # Fetch
    ok = 0
    for x in range(x_min, x_max + 1):
        for y in range(y_min, y_max + 1):
            tf = os.path.join(args.tile_cache, f"{args.zoom}_{x}_{y}.png")
            if fetch_tile(x, y, args.zoom, tf):
                ok += 1
            time.sleep(0.02)
    print(f"  fetched {ok}/{n_tiles} tiles", flush=True)

    # Compose panorama
    W = (x_max - x_min + 1) * 256
    H = (y_max - y_min + 1) * 256
    pano = Image.new("RGB", (W, H), (220, 240, 200))
    for x in range(x_min, x_max + 1):
        for y in range(y_min, y_max + 1):
            tf = os.path.join(args.tile_cache, f"{args.zoom}_{x}_{y}.png")
            if not os.path.exists(tf): continue
            try:
                t_img = Image.open(tf).convert("RGB")
                pano.paste(t_img, ((x - x_min) * 256, (y - y_min) * 256))
            except Exception:
                pass
    pano_path = os.path.join(args.out, f"zone_{zi}_2gis_z{args.zoom}.png")
    pano.save(pano_path)
    print(f"  saved {pano_path} ({W}×{H})", flush=True)

    # CV pipeline
    arr = np.array(pano)

    # 1. HSV mask
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
    Hh, Ss, Vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    cream = ((Hh >= 10) & (Hh <= 30) & (Ss >= 25) & (Ss <= 200) & (Vv >= 195))
    white = (Ss < 25) & (Vv > 240)
    road_gray = (Ss < 18) & (Vv >= 180) & (Vv <= 240)
    bld_mask = (cream | white) & ~road_gray
    bld_mask_int = bld_mask.astype(np.uint8) * 255

    # 2. OSM road subtraction
    pad = 0.005
    proxies = {"http": args.proxy, "https": args.proxy} if args.proxy else None
    highways = fetch_osm_highways(minx - pad, miny - pad, maxx + pad, maxy + pad, proxies)
    if highways is not None:
        road_mask = np.zeros(bld_mask_int.shape, dtype=np.uint8)
        for line in (highways.geoms if hasattr(highways, "geoms") else [highways]):
            pts = []
            for lon, lat in line.coords:
                gx, gy = lonlat_to_tile(lon, lat, args.zoom)
                px = (gx - x_min) * 256
                py = (gy - y_min) * 256
                pts.append([int(px), int(py)])
            if len(pts) >= 2:
                pts_arr = np.array(pts, dtype=np.int32).reshape(-1, 1, 2)
                cv2.polylines(road_mask, [pts_arr], False, 255, thickness=10)
        bld_mask_int = cv2.bitwise_and(bld_mask_int, cv2.bitwise_not(road_mask))
        print(f"  OSM highways: {len(list(highways.geoms) if hasattr(highways, 'geoms') else [highways])} lines", flush=True)

    # 3. Morphology — only OPEN (no CLOSE to keep buildings separate)
    k7 = np.ones((7, 7), np.uint8)
    bld_mask_int = cv2.morphologyEx(bld_mask_int, cv2.MORPH_OPEN, k7, iterations=1)

    # 4. Watershed split
    dt = cv2.distanceTransform(bld_mask_int, cv2.DIST_L2, 5)
    if dt.max() > 0:
        _, sure_fg = cv2.threshold(dt, 0.5 * dt.max(), 255, 0)
        sure_fg = sure_fg.astype(np.uint8)
        sure_bg = cv2.dilate(bld_mask_int, np.ones((3,3), np.uint8), iterations=3)
        unknown = cv2.subtract(sure_bg, sure_fg)
        n_markers, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        color3 = cv2.cvtColor(bld_mask_int, cv2.COLOR_GRAY2BGR)
        markers = cv2.watershed(color3, markers)
        bld_mask_split = bld_mask_int.copy()
        bld_mask_split[markers == -1] = 0
        bld_mask_int = bld_mask_split

    # 5. findContours + filters
    contours, _ = cv2.findContours(bld_mask_int, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"  CV contours: {len(contours)}", flush=True)

    def px_to_lonlat(px, py):
        gx = x_min + px / 256
        gy = y_min + py / 256
        return tile_to_lonlat(gx, gy, args.zoom)

    bld_polys = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 25 or area > 8000:
            continue
        x_, y_, w_, h_ = cv2.boundingRect(c)
        if w_ > 0 and h_ > 0 and max(w_, h_) / min(w_, h_) > 4.0:
            continue
        hull = cv2.convexHull(c)
        ha = cv2.contourArea(hull)
        if ha > 0 and (area / ha) < 0.55:
            continue
        eps = 0.02 * cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, eps, True)
        if len(approx) < 3:
            continue
        pts = [px_to_lonlat(float(p[0][0]), float(p[0][1])) for p in approx]
        try:
            poly = Polygon(pts)
        except Exception:
            continue
        if not poly.is_valid or poly.is_empty:
            continue
        bld_polys.append((poly, float(area)))

    # 6. Post-filter: distance to OSM highway
    if highways is not None and bld_polys:
        t_to_3395 = Transformer.from_crs(4326, 3395, always_xy=True)
        hw_lines_3395 = []
        for line in (highways.geoms if hasattr(highways, "geoms") else [highways]):
            xs, ys = zip(*[t_to_3395.transform(lon, lat) for lon, lat in line.coords])
            hw_lines_3395.append(LineString(zip(xs, ys)))
        hw_buf = MultiLineString(hw_lines_3395).buffer(5.0)
        bld_polys = [
            (p, a) for (p, a) in bld_polys
            if not hw_buf.contains(Point(*t_to_3395.transform(p.centroid.x, p.centroid.y)))
        ]

    # Filter inside zone
    bld_inside = [(p, a) for (p, a) in bld_polys if zone_geom.intersects(p)]
    print(f"  inside zone: {len(bld_inside)}", flush=True)

    # 7. DBSCAN
    clusters = []
    if len(bld_inside) >= 3:
        cents_lonlat = [(p.centroid.x, p.centroid.y) for (p, _) in bld_inside]
        t_to_3395 = Transformer.from_crs(4326, 3395, always_xy=True)
        cents_3395 = np.array([t_to_3395.transform(lon, lat) for lon, lat in cents_lonlat])
        db = DBSCAN(eps=80, min_samples=3).fit(cents_3395)
        labels = db.labels_
        for cl_id in range(max(labels) + 1) if max(labels) >= 0 else []:
            mask = labels == cl_id
            cents = MultiPoint([Point(cents_lonlat[i]) for i in range(len(cents_lonlat)) if mask[i]])
            if len(cents.geoms) < 3:
                continue
            try:
                hull = concave_hull(cents, ratio=0.3)
                if hull.is_empty or hull.geom_type not in ("Polygon", "MultiPolygon"):
                    hull = cents.convex_hull
            except Exception:
                hull = cents.convex_hull
            clusters.append({"cluster_id": int(cl_id), "n_buildings": int(mask.sum()),
                             "geometry": hull.buffer(0.0003)})

    # Build output records
    buildings = [{
        "zone": f"zone_{zi}",
        "px_area": a,
        "approx_m2": a * 0.6 * 0.6 * math.cos(math.radians((miny+maxy)/2)),
        "geometry": p,
    } for (p, a) in bld_inside]

    return buildings, clusters


def main():
    p = argparse.ArgumentParser(description="CV pipeline for 2GIS tile building extraction.")
    p.add_argument("--zones", required=True, help="Shapefile/GPKG with zone polygons")
    p.add_argument("--out", required=True, help="Output directory")
    p.add_argument("--zoom", type=int, default=18, help="2GIS tile zoom level (default 18)")
    p.add_argument("--tile-cache", default=DEFAULT_TILE_CACHE, help="Tile cache directory")
    p.add_argument("--api-key", default=os.environ.get("GIS2_API_KEY", DEFAULT_API_KEY))
    p.add_argument("--proxy", default=os.environ.get("CV_PROXY"))
    args = p.parse_args()

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.tile_cache, exist_ok=True)

    print(f"[cv-2gis] zones={args.zones} out={args.out} zoom={args.zoom}", flush=True)
    print(f"          tile-cache={args.tile_cache}", flush=True)
    if args.proxy:
        print(f"          proxy={args.proxy}", flush=True)

    zones = gpd.read_file(args.zones).to_crs("EPSG:4326")
    print(f"  {len(zones)} zones loaded", flush=True)

    all_buildings, all_clusters = [], []
    t = time.time()
    for zi, zone in zones.iterrows():
        print(f"\n[{time.time()-t:.0f}s] zone_{zi}", flush=True)
        b, c = process_zone(zone.geometry, zi, args)
        all_buildings.extend(b)
        all_clusters.extend(c)

    print(f"\n[{time.time()-t:.0f}s] saving ...", flush=True)
    out_gpkg = os.path.join(args.out, "zone_results.gpkg")
    if os.path.exists(out_gpkg):
        os.remove(out_gpkg)
    if all_buildings:
        gpd.GeoDataFrame(all_buildings, crs=4326).to_crs(3395).to_file(
            out_gpkg, driver="GPKG", layer="cv_buildings")
    if all_clusters:
        gpd.GeoDataFrame(all_clusters, crs=4326).to_crs(3395).to_file(
            out_gpkg, driver="GPKG", layer="dbscan_clusters")

    print(f"[done] {len(all_buildings)} buildings, {len(all_clusters)} clusters → {out_gpkg}", flush=True)


if __name__ == "__main__":
    main()
