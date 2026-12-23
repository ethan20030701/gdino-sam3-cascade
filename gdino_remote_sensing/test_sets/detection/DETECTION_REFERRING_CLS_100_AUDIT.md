# Detection Referring Class 100 — Audit

Generated: 2026-08-02
Source file: `splits/referring_val_expand_raw.json`

## Source File

| Property | Value |
|----------|-------|
| Path | `splits/referring_val_expand_raw.json` |
| SHA256 | `9add0db6b63e086ab4e479714ee2522cb8d302dd6b61817df96be6f0d5ca96ec` |
| Format | JSON array |
| Total records | 8099 |
| Unique images | 4659 |

## Source Field Structure

| Field | Type | Example |
|-------|------|---------|
| `image_id` | string | `"P1508_0031.png"` |
| `question` | string | Referring expression text |
| `ground_truth` | string | Encoded bbox string |
| `dataset` | string | `"RSBench"` |
| `question_id` | integer | `4648` |
| `type` | string | `"ref"` |
| `unique` | boolean | `true`/`false` |
| `obj_corner` | list[float] × 8 | 4 normalized corner points (x1,y1,x2,y2,x3,y3,x4,y4) |
| `obj_cls` | string | Object class label |
| `obj_ids` | list[int] | `[0]` |
| `size_group` | string | `""` |

## Bbox Format

- **Source**: `obj_corner` — 8 normalized floating-point values representing 4 (x,y) corner point pairs.
  Values may slightly exceed [0,1] (observed range: -0.7 to 1.74).
- **Converted**: `source_bbox_xyxy` — absolute pixel coordinates [x1, y1, x2, y2] at 512×512 resolution.
  Computed as min/max over the 4 corner x/y values, multiplied by 512, then clamped to [0, 512].
- All images are 512×512 pixels.

## Source File: All Classes and Frequencies

| Class | Records | Unique Images |
|-------|---------|---------------|
| airplane | 736 | 477 |
| airport | 97 | 97 |
| baseball-diamond | 366 | 295 |
| basketball-court | 178 | 134 |
| bridge | 428 | 353 |
| chimney | 88 | 80 |
| container-crane | 6 | 3 |
| dam | 73 | 72 |
| expressway-service-area | 119 | 102 |
| expressway-toll-station | 90 | 90 |
| golffield | 58 | 57 |
| ground-track-field | 216 | 205 |
| harbor | 541 | 348 |
| helicopter | 30 | 21 |
| overpass | 205 | 179 |
| roundabout | 97 | 88 |
| ship | 822 | 580 |
| soccer-ball-field | 69 | 66 |
| stadium | 125 | 125 |
| storage-tank | 403 | 248 |
| swimming-pool | 132 | 91 |
| tennis-court | 576 | 331 |
| trainstation | 110 | 109 |
| vehicle | 2280 | 1317 |
| windmill | 254 | 166 |

## Selected 100: Class Distribution

| Class (raw) | Class (normalized) | Samples | sample_id prefix |
|-------------|--------------------|---------|------------------|
| airplane | airplane | 4 | `detref_airplane_XXXX` |
| airport | airport | 4 | `detref_airport_XXXX` |
| baseball-diamond | baseball diamond | 4 | `detref_baseball_diamond_XXXX` |
| basketball-court | basketball court | 4 | `detref_basketball_court_XXXX` |
| bridge | bridge | 4 | `detref_bridge_XXXX` |
| chimney | chimney | 4 | `detref_chimney_XXXX` |
| container-crane | container crane | 3 | `detref_container_crane_XXXX` |
| dam | dam | 4 | `detref_dam_XXXX` |
| expressway-service-area | expressway service area | 4 | `detref_expressway_service_area_XXXX` |
| expressway-toll-station | expressway toll station | 4 | `detref_expressway_toll_station_XXXX` |
| golffield | golffield | 4 | `detref_golffield_XXXX` |
| ground-track-field | ground track field | 4 | `detref_ground_track_field_XXXX` |
| harbor | harbor | 4 | `detref_harbor_XXXX` |
| helicopter | helicopter | 5 | `detref_helicopter_XXXX` |
| overpass | overpass | 4 | `detref_overpass_XXXX` |
| roundabout | roundabout | 4 | `detref_roundabout_XXXX` |
| ship | ship | 4 | `detref_ship_XXXX` |
| soccer-ball-field | soccer ball field | 4 | `detref_soccer_ball_field_XXXX` |
| stadium | stadium | 4 | `detref_stadium_XXXX` |
| storage-tank | storage tank | 4 | `detref_storage_tank_XXXX` |
| swimming-pool | swimming pool | 4 | `detref_swimming_pool_XXXX` |
| tennis-court | tennis court | 4 | `detref_tennis_court_XXXX` |
| trainstation | trainstation | 4 | `detref_trainstation_XXXX` |
| vehicle | vehicle | 4 | `detref_vehicle_XXXX` |
| windmill | windmill | 4 | `detref_windmill_XXXX` |

## Summary

| Metric | Value |
|--------|-------|
| Selected records | 100 |
| Unique images | 100 |
| Duplicate images | 0 |
| Duplicate sample_ids | 0 |
| Classes covered | 25 / 25 |
| All classes covered | ✅ Yes |
| Missing images | 0 |
| Empty obj_cls | 0 |
| Invalid bbox | 0 |
| Multi-class prompts | 0 |
| Negative samples | 0 |
| Contains test_holdout | ❌ No |
| Source split | val_expand only |
| Output SHA256 | `b3155be0f88c22900c7020b3c3fefea15f090f0b06320151c58a86438f0a045e` |
| Source SHA256 | `9add0db6b63e086ab4e479714ee2522cb8d302dd6b61817df96be6f0d5ca96ec` |

## Static Checks

All 14 checks passed ✅.

## Declarations

1. **NOT using `referring_test_holdout_raw.json`**. All 100 samples come exclusively from `splits/referring_val_expand_raw.json`.
2. **Referring annotations represent only the referred object**, not a complete detection annotation. Each sample has exactly one referred object instance. Other instances of the same class may exist in the image but are not annotated.
3. **`annotation_completeness: "partial"`** — the bbox covers the single referred instance, not all instances of that class in the image.
4. **No negative samples** — every image contains at least the referred object per the source annotation.
5. **Selection is deterministic** — classes sorted by available image count (rarest first), images sorted by filename, round-robin across classes by rarest-first order.
6. **No modifications to model, weights, config, thresholds, or inference logic.**

## Visualization Naming

Sample IDs follow the pattern `detref_<class_slug>_<NNNN>`, for example:
- `detref_airplane_0001` → `detref_airplane_0001_det_vis.png`
- `detref_ship_0001` → `detref_ship_0001_det_vis.png`
- `detref_storage_tank_0001` → `detref_storage_tank_0001_det_vis.png`
- `detref_helicopter_0005` → `detref_helicopter_0005_det_vis.png`