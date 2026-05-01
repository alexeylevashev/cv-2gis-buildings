"""Render PNG overlay from CV results: panorama + red building polygons + green DBSCAN clusters.

Usage:
    python render_overlay.py --results out/zone_results.gpkg --pano out/zone_0_2gis_z18.png \
        --zones zones.shp --out out/zone_0_overlay.png
"""
import argparse, os, sys, io, math
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
Image.MAX_IMAGE_PIXELS = None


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True, help="zone_results.gpkg")
    p.add_argument("--pano", required=True, help="panorama PNG")
    p.add_argument("--zones", required=True, help="zones shapefile (used for bbox)")
    p.add_argument("--out", required=True, help="output PNG")
    p.add_argument("--zoom", type=int, default=18)
    p.add_argument("--zone-index", type=int, default=0, help="zone index to render")
    args = p.parse_args()

    zones = gpd.read_file(args.zones).to_crs("EPSG:4326")
    zone = zones.iloc[args.zone_index]
    minx, miny, maxx, maxy = zone.geometry.bounds
    x1, y2 = lonlat_to_tile(minx, miny, args.zoom)
    x2, y1 = lonlat_to_tile(maxx, maxy, args.zoom)
    x_min, x_max = int(math.floor(x1)), int(math.ceil(x2))
    y_min, y_max = int(math.floor(y1)), int(math.ceil(y2))
    lon_w, lat_n = tile_to_lonlat(x_min, y_min, args.zoom)
    lon_e, lat_s = tile_to_lonlat(x_max + 1, y_max + 1, args.zoom)

    img = Image.open(args.pano)
    fig, ax = plt.subplots(figsize=(16, 16))
    ax.imshow(img, extent=[lon_w, lon_e, lat_s, lat_n], aspect='auto')

    bld = gpd.read_file(args.results, layer="cv_buildings").to_crs("EPSG:4326")
    bld.boundary.plot(ax=ax, color='red', linewidth=0.6, label=f"CV buildings: {len(bld)}")

    try:
        cl = gpd.read_file(args.results, layer="dbscan_clusters").to_crs("EPSG:4326")
        cl.plot(ax=ax, facecolor=(0, 1, 0, 0.25), edgecolor='green', linewidth=2,
                label=f"DBSCAN: {len(cl)}")
    except Exception:
        cl = []

    gpd.GeoSeries([zone.geometry], crs="EPSG:4326").boundary.plot(
        ax=ax, color='lime', linewidth=2.5, linestyle='--', label="zone")

    ax.set_xlim(lon_w, lon_e); ax.set_ylim(lat_s, lat_n)
    ax.set_title(f"CV overlay — zone {args.zone_index} — {len(bld)} buildings, "
                 f"{len(cl)} clusters", fontsize=12)
    ax.legend(loc="upper right", fontsize=10)
    plt.tight_layout()
    plt.savefig(args.out, dpi=110, bbox_inches='tight')
    plt.close()
    print(f"saved → {args.out}", flush=True)


if __name__ == "__main__":
    main()
