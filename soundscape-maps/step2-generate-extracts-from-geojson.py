#!/usr/bin/env python3
"""
geojson_extract_pmtiles_region_with_sizes.py

For each polygonal feature in a GeoJSON, call:
  pmtiles extract <input.pmtiles> <outdir/<name>.pmtiles> --region=<feature.geojson>

Then write a new GeoJSON that mirrors the input, but adds a property to each
feature indicating the size of the generated extract.

Notes:
  - Only Polygon/MultiPolygon geometries are extracted with --region.
    Non-polygon features are preserved in the output GeoJSON; their size is set to 0 or null.
  - Each extract also carries its own manifest entry in its metadata, as "soundscape:extract".
    Running this again on extracts from before that adds it without cutting them again.
  - Requires a *clustered* source PMTiles for efficient extract.

Usage:
  python geojson_extract_pmtiles_region_with_sizes.py \
    --input-tiles world.pmtiles \
    --geojson areas.geojson \
    --outdir extracts \
    --output-geojson areas_with_sizes.geojson \
    --size-format bytes \
    --prefix area_ \
    --min-zoom 0 --max-zoom 14
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

POLY_TYPES = {"Polygon", "MultiPolygon"}

# The metadata key for an extract's own manifest entry. The app reads it: see OfflineMapManager.
EXTRACT_KEY = "soundscape:extract"

def slugify(value: str, max_len: int = 80) -> str:
    v = value.strip().lower()
    v = re.sub(r"[^\w\-\.]+", "-", v)
    v = re.sub(r"-{2,}", "-", v).strip("-")
    return v[:max_len] or "feature"

def ensure_pmtiles_available() -> None:
    try:
        subprocess.run(["./pmtiles", "--help"], capture_output=True, text=True, check=False)
    except FileNotFoundError:
        sys.stderr.write("ERROR: 'pmtiles' CLI not found in PATH.\n")
        sys.exit(1)

def feature_to_region_geojson(feat: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    geom = feat.get("geometry")
    if not geom:
        return None
    if geom.get("type") in POLY_TYPES:
        return {"type": "Feature", "properties": feat.get("properties", {}), "geometry": geom}
    return None

def extract_name(feat: Dict[str, Any], idx: int) -> str:
    """What to call a feature's extract: "Portland-US", or just the name for a country."""
    props = feat.get("properties")
    name = props.get("name") if isinstance(props, dict) else None
    if name is None:
        return str(feat.get("id", f"feature_{idx+1}"))
    country = props.get("iso_a2")
    if props.get("feature_type") == "country" or country is None:
        return str(name)
    return f"{name}-{country}"

def position_tag(feat: Dict[str, Any]) -> str:
    """The middle of a feature's area to the nearest degree, e.g. "44n-70w"."""
    points = []
    def collect(coordinates):
        if isinstance(coordinates[0], (int, float)):
            points.append(coordinates)
        else:
            for c in coordinates:
                collect(c)
    collect(feat["geometry"]["coordinates"])
    lon, lat = (round((min(p[i] for p in points) + max(p[i] for p in points)) / 2) for i in (0, 1))
    return f"{abs(lat)}{'n' if lat >= 0 else 's'}-{abs(lon)}{'e' if lon >= 0 else 'w'}"

def extract_filenames(features: List[Dict[str, Any]], prefix: str, suffix: str) -> List[str]:
    """
    A different filename for every feature. Places can share a name: there's a Portland in Oregon
    and in Maine. The first keeps the plain name, so that it still matches the copies people have
    already downloaded, and the others have their position added. A position, unlike a number,
    stays with the place if the order of the features changes.
    """
    filenames: List[str] = []
    used = set()
    for idx, feat in enumerate(features):
        name = extract_name(feat, idx)
        filename = slugify(prefix + name + suffix)
        if filename in used and feature_to_region_geojson(feat) is not None:
            filename = slugify(f"{prefix}{name}-{position_tag(feat)}{suffix}")
        if filename in used:
            sys.stderr.write(f"ERROR: more than one extract would be called {filename}\n")
            sys.exit(1)
        used.add(filename)
        filenames.append(filename + ".pmtiles")
    return filenames

def read_soundscape_schema(input_tiles: str) -> int:
    """
    The "soundscape:schema" version that OpenMapTilesProfile writes into the metadata of the
    tiles. pmtiles extract copies the metadata into every extract unchanged, and the app compares
    the version in a downloaded extract with this one from the manifest to decide whether the
    extract needs updating. Tiles built before the version existed count as 0.
    """
    result = subprocess.run(["./pmtiles", "show", input_tiles, "--metadata"],
                            capture_output=True, text=True, check=False)
    try:
        return int(json.loads(result.stdout).get("soundscape:schema", 0))
    except (ValueError, TypeError, AttributeError):
        return 0

def read_metadata(path: str) -> Dict[str, Any]:
    result = subprocess.run(["./pmtiles", "show", path, "--metadata"],
                            capture_output=True, text=True, check=True)
    return json.loads(result.stdout)

def embed_manifest_entry(path: str, entry: Dict[str, Any], newly_cut: bool) -> int:
    """
    Store an extract's manifest entry in its own metadata, as "soundscape:extract". People pass
    extracts on to each other through messaging apps, some of which rename the file, and import
    them where the manifest can't be downloaded. This is how the app then knows what the extract
    is: its name, cities, area and filename. The tiles are left as they are.

    Also sets "created" in the entry, for the manifest too: when the extract was cut. An extract
    from an earlier run keeps the time it has, or gets the file's own if it has none.
    """
    try:
        metadata = read_metadata(path)
    except (subprocess.CalledProcessError, ValueError) as e:
        sys.stderr.write(f"ERROR: can't read the metadata of {path}: {e}\n")
        return 1
    created = None
    if not newly_cut:
        created = metadata.get(EXTRACT_KEY, {}).get("properties", {}).get("created")
    if created is None:
        cut_at = datetime.fromtimestamp(os.path.getmtime(path), timezone.utc)
        created = cut_at.strftime("%Y-%m-%dT%H:%M:%SZ")
    entry["properties"]["created"] = created
    if metadata.get(EXTRACT_KEY) == entry:
        return 0
    metadata[EXTRACT_KEY] = entry
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8", delete=False) as tf:
        json.dump(metadata, tf, ensure_ascii=False)
        temp_path = tf.name
    try:
        # pmtiles edit writes to this file, and refuses to start if a killed run left one behind
        if os.path.exists(path + ".tmp"):
            os.unlink(path + ".tmp")
        return subprocess.run(["./pmtiles", "edit", path, f"--metadata={temp_path}"]).returncode
    finally:
        os.unlink(temp_path)

def run_extract_region(
    input_tiles: str,
    out_path: str,
    region_geojson_obj: Dict[str, Any],
    manifest_entry: Dict[str, Any],
    min_zoom: Optional[int],
    max_zoom: Optional[int],
    extra_args: Optional[List[str]],
) -> int:
    if os.path.isfile(out_path):
        # Already cut by an earlier run, but perhaps before the entry was stored or changed.
        return embed_manifest_entry(out_path, manifest_entry, newly_cut=False)

    # Only given its final name once it is complete, as the next run doesn't cut it again.
    partial_path = out_path.removesuffix(".pmtiles") + ".partial.pmtiles"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".geojson", delete=False) as tf:
        json.dump(region_geojson_obj, tf)
        temp_path = tf.name
    try:
        cmd = ["./pmtiles", "extract", input_tiles, partial_path, f"--region={temp_path}"]
        if min_zoom is not None:
            cmd.append(f"--min-zoom={min_zoom}")
        if max_zoom is not None:
            cmd.append(f"--max-zoom={max_zoom}")
        if extra_args:
            cmd.extend(extra_args)
        code = subprocess.run(cmd).returncode
        if code == 0:
            code = embed_manifest_entry(partial_path, manifest_entry, newly_cut=True)
        if code == 0:
            os.replace(partial_path, out_path)
        return code
    finally:
        for path in (temp_path, partial_path):
            try:
                os.unlink(path)
            except OSError:
                pass

def main():
    ap = argparse.ArgumentParser(description="Extract per-feature PMTiles using --region and write sizes back to a new GeoJSON.")
    ap.add_argument("--input-tiles", default="/mnt/sdb/map-to-serve/world.pmtiles", help="Source .pmtiles file to extract from (must be clustered).")
    ap.add_argument("--geojson", default="world_countries_and_city_groups.geojson", help="GeoJSON FeatureCollection with polygon features.")
    ap.add_argument("--outdir", default="/mnt/sdb/map-to-serve/extracts", help="Directory to write extracts.")
    ap.add_argument("--output-geojson", default="manifest.geojson", help="Path to write augmented GeoJSON.")
    ap.add_argument("--prefix", default="", help="Prefix for output filenames.")
    ap.add_argument("--suffix", default="", help="Suffix (before .pmtiles) for output filenames.")
    ap.add_argument("--min-zoom", type=int, default=None, help="Optional min zoom for extracts.")
    ap.add_argument("--max-zoom", type=int, default=None, help="Optional max zoom for extracts.")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, help="Pass-through args to pmtiles after '--'.")
    args = ap.parse_args()

    ensure_pmtiles_available()

    if not os.path.isfile(args.input_tiles):
        sys.stderr.write(f"ERROR: input tiles not found: {args.input_tiles}\n")
        sys.exit(1)

    with open(args.geojson, "r", encoding="utf-8") as f:
        data = json.load(f)

    if data.get("type") != "FeatureCollection":
        sys.stderr.write("ERROR: GeoJSON must be a FeatureCollection.\n")
        sys.exit(1)

    features = data.get("features", [])
    if not features:
        sys.stderr.write("ERROR: FeatureCollection has no features.\n")
        sys.exit(1)

    os.makedirs(args.outdir, exist_ok=True)

    # Every extract is cut from the same tiles, so they all share its schema version
    schema = read_soundscape_schema(args.input_tiles)
    print(f"Soundscape schema version: {schema}")

    successes = 0
    failures = 0
    skipped = 0

    augmented_features = []
    filenames = extract_filenames(features, args.prefix, args.suffix)

    for idx, feat in enumerate(features):
        filename = filenames[idx]
        out_path = os.path.join(args.outdir, filename)

        # Prepare region GeoJSON if polygonal
        region = feature_to_region_geojson(feat)

        # The manifest entry, on a deep-ish copy
        new_feat = {
            "type": "Feature",
            "geometry": feat.get("geometry"),
            "properties": dict(feat.get("properties", {})),
        }
        if "id" in feat:
            new_feat["id"] = feat["id"]
        new_feat["properties"]["filename"] = filename
        new_feat["properties"]["schema"] = schema

        size_value: Optional[int] = None
        ran = False

        print(f"[{idx+1}/{len(features)}] {filename}")

        if region is None:
            skipped += 1
            print("  - non-polygon geometry: skipping extract")
        else:
            print("  - region extract planned")
            code = run_extract_region(
                input_tiles=args.input_tiles,
                out_path=out_path,
                region_geojson_obj=region,
                manifest_entry=new_feat,
                min_zoom=args.min_zoom,
                max_zoom=args.max_zoom,
                extra_args=(args.extra or []),
            )
            ran = True
            if code == 0 and os.path.isfile(out_path):
                successes += 1
                size_value = os.path.getsize(out_path)
                print(f"  - wrote {out_path} ({size_value} bytes)")
            else:
                failures += 1
                print(f"  - ERROR: pmtiles exited with code {code}")

        # The extract's own copy of the entry was written before its size was known
        new_feat["properties"]["extract-size"] = int(size_value)

        augmented_features.append(new_feat)

    # Write augmented GeoJSON
    augmented = {"type": "FeatureCollection", "features": augmented_features}
    with open(args.output_geojson, "w", encoding="utf-8") as f:
        json.dump(augmented, f, ensure_ascii=False)

    print(f"\nDone. Success: {successes} | Failures: {failures} | Skipped (non-polygons): {skipped}")
    print(f"Wrote augmented GeoJSON -> {args.output_geojson}")

if __name__ == "__main__":
    main()
