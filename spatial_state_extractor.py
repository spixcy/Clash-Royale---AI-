import argparse
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "output"
DETECTIONS_PATH = OUTPUT_DIR / "detections.jsonl"
CALIBRATION_PATH = OUTPUT_DIR / "arena_calibration.json"
STATES_PATH = OUTPUT_DIR / "spatial_states.jsonl"
LATEST_PATH = OUTPUT_DIR / "live_spatial_state.json"
OVERLAY_PATH = OUTPUT_DIR / "arena_debug_overlay.jpg"
OVERLAY_IMAGE_PATH = OUTPUT_DIR / "live_latest.jpg"
OVERLAY_IMAGE_COMPATIBLE = True

MAX_TRACK_AGE_SECONDS = 1.5
MAX_TRACK_DISTANCE = 0.12
ARENA_EDGE_TOLERANCE = 0.05


def solve_linear_system(matrix, values):
    """Solve Ax=b using Gauss-Jordan elimination (8x8 for the homography)."""
    n = len(values)
    augmented = [list(matrix[i]) + [values[i]] for i in range(n)]

    for col in range(n):
        pivot = max(range(col, n), key=lambda row: abs(augmented[row][col]))
        if abs(augmented[pivot][col]) < 1e-12:
            raise ValueError("Calibration corners do not define a usable perspective transform.")
        augmented[col], augmented[pivot] = augmented[pivot], augmented[col]

        divisor = augmented[col][col]
        for j in range(col, n + 1):
            augmented[col][j] /= divisor

        for row in range(n):
            if row == col:
                continue
            factor = augmented[row][col]
            for j in range(col, n + 1):
                augmented[row][j] -= factor * augmented[col][j]

    return [augmented[i][n] for i in range(n)]


def build_image_to_arena_transform(corners):
    """
    Build a projective transform from image pixels to arena coordinates:
    top-left=(0,0), top-right=(1,0), bottom-right=(1,1), bottom-left=(0,1).
    """
    targets = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    matrix, values = [], []

    for (x, y), (u, v) in zip(corners, targets):
        matrix.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        values.append(u)
        matrix.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        values.append(v)

    return solve_linear_system(matrix, values)


def transform_point(transform, x, y):
    a, b, c, d, e, f, g, h = transform
    denominator = g * x + h * y + 1.0
    if abs(denominator) < 1e-12:
        return None
    u = (a * x + b * y + c) / denominator
    v = (d * x + e * y + f) / denominator
    return u, v


def point_in_polygon(x, y, polygon):
    inside = False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        crosses = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi
        )
        if crosses:
            inside = not inside
        j = i
    return inside


def parse_timestamp(value, fallback_index):
    if value:
        try:
            return datetime.fromisoformat(value).timestamp()
        except (TypeError, ValueError, OSError):
            pass
    return float(fallback_index)


def load_calibration():
    if not CALIBRATION_PATH.exists():
        raise SystemExit(f"Missing calibration file: {CALIBRATION_PATH}")

    data = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
    width = int(data["image_width"])
    height = int(data["image_height"])
    coords = data["coordinates"]

    names = [
        "arena_top_left",
        "arena_top_right",
        "arena_bottom_right",
        "arena_bottom_left",
    ]
    corners = [(float(coords[n]["x"]), float(coords[n]["y"])) for n in names]
    bridges = [
        (float(coords["left_bridge_center"]["x"]), float(coords["left_bridge_center"]["y"])),
        (float(coords["right_bridge_center"]["x"]), float(coords["right_bridge_center"]["y"])),
    ]
    return data, width, height, corners, bridges


def create_overlay(width, height, corners, bridges, river_y):
    if not OVERLAY_IMAGE_COMPATIBLE:
        return False

    try:
        image = Image.open(OVERLAY_IMAGE_PATH).convert("RGB")
    except Exception as exc:
        print(f"Overlay not created: could not open {OVERLAY_IMAGE_PATH}: {exc}")
        return False

    sx = image.width / width
    sy = image.height / height
    if abs((image.width / image.height) / (width / height) - 1.0) > 0.04:
        print("Overlay not created: live_latest.jpg has a different aspect ratio from calibration.")
        return False

    draw = ImageDraw.Draw(image)
    polygon = [(round(x * sx), round(y * sy)) for x, y in corners]
    draw.line(polygon + [polygon[0]], fill=(50, 220, 90), width=4)

    labels = ["TL", "TR", "BR", "BL"]
    for (x, y), label in zip(corners, labels):
        px, py = round(x * sx), round(y * sy)
        draw.ellipse((px - 7, py - 7, px + 7, py + 7), fill=(255, 70, 70), outline="white", width=2)
        draw.text((px + 8, py - 18), label, fill="white", stroke_width=2, stroke_fill="black")

    for (x, y), label in zip(bridges, ["LEFT BRIDGE", "RIGHT BRIDGE"]):
        px, py = round(x * sx), round(y * sy)
        draw.ellipse((px - 8, py - 8, px + 8, py + 8), fill=(255, 210, 40), outline="black", width=2)
        draw.text((px + 9, py + 5), label, fill="yellow", stroke_width=2, stroke_fill="black")

    ry = round(river_y * sy)
    draw.line((round(corners[0][0] * sx), ry, round(corners[1][0] * sx), ry),
              fill=(60, 190, 255), width=2)
    image.save(OVERLAY_PATH, quality=92)
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Convert Roboflow detections into calibrated Clash Royale arena positions."
    )
    parser.add_argument("--confidence", type=float, default=0.25,
                        help="Minimum detection confidence (default: 0.25).")
    parser.add_argument("--input", type=Path, default=DETECTIONS_PATH,
                        help="Detection JSONL to replay (default: output/detections.jsonl).")
    parser.add_argument("--aspect-tolerance", type=float, default=0.04,
                        help="Maximum relative aspect-ratio difference (default: 0.04 = 4%%).")
    args = parser.parse_args()

    if not args.input.exists():
        raise SystemExit(f"Missing detection log: {args.input}")

    calibration, cal_w, cal_h, corners, bridges = load_calibration()
    transform = build_image_to_arena_transform(corners)
    polygon = corners

    # The bridge y-coordinates estimate the river line. Their x-coordinates
    # are only used for the diagnostic overlay; lanes come from arena u.
    river_y = (bridges[0][1] + bridges[1][1]) / 2.0
    image_center_x = (corners[0][0] + corners[1][0]) / 2.0
    river_uv = transform_point(transform, image_center_x, river_y)
    if river_uv is None:
        raise SystemExit("Could not derive river position from calibration.")
    river_v = river_uv[1]

    bridge_checks = [
        point_in_polygon(bridges[0][0], bridges[0][1], polygon),
        point_in_polygon(bridges[1][0], bridges[1][1], polygon),
    ]

    rows = args.input.read_text(encoding="utf-8").splitlines()
    if not rows:
        raise SystemExit("detections.jsonl is empty.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    tracks = []
    next_track_id = 1
    latest_state = None

    with STATES_PATH.open("w", encoding="utf-8") as output_file:
        for row_index, raw in enumerate(rows, start=1):
            if not raw.strip():
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError:
                stats["invalid_json_records"] += 1
                continue

            stats["records_seen"] += 1
            width = int(record.get("image_width") or 0)
            height = int(record.get("image_height") or 0)
            if width <= 0 or height <= 0:
                stats["missing_dimensions"] += 1
                continue

            ratio = width / height
            calibration_ratio = cal_w / cal_h
            ratio_error = abs(ratio / calibration_ratio - 1.0)
            if ratio_error > args.aspect_tolerance:
                stats["skipped_aspect_mismatch"] += 1
                continue

            scale_x = cal_w / width
            scale_y = cal_h / height
            now = parse_timestamp(record.get("timestamp"), row_index)

            # Expire old tracks. A negative time jump resets tracking safely.
            if tracks and now < max(t["last_time"] for t in tracks):
                tracks.clear()
            tracks = [
                t for t in tracks
                if 0 <= now - t["last_time"] <= MAX_TRACK_AGE_SECONDS
            ]

            spatial_troops = []
            used_track_ids = set()
            predictions = record.get("predictions") or []

            for prediction in predictions:
                confidence = float(prediction.get("confidence") or 0.0)
                if confidence < args.confidence:
                    stats["below_confidence"] += 1
                    continue

                try:
                    box_x = float(prediction["x"])
                    box_y = float(prediction["y"])
                    box_w = float(prediction["width"])
                    box_h = float(prediction["height"])
                except (KeyError, TypeError, ValueError):
                    stats["invalid_predictions"] += 1
                    continue

                # Roboflow x/y are box centers. The troop's ground position
                # is approximated by the bottom-center of its bounding box.
                base_x = box_x * scale_x
                base_y = (box_y + box_h / 2.0) * scale_y
                mapped = transform_point(transform, base_x, base_y)
                if mapped is None:
                    stats["invalid_predictions"] += 1
                    continue

                raw_u, raw_v = mapped
                in_arena = (
                    -ARENA_EDGE_TOLERANCE <= raw_u <= 1.0 + ARENA_EDGE_TOLERANCE
                    and -ARENA_EDGE_TOLERANCE <= raw_v <= 1.0 + ARENA_EDGE_TOLERANCE
                )
                if not in_arena:
                    stats["outside_arena"] += 1

                # Detector boxes can extend a few pixels beyond the arena edge.
                # Keep a raw coordinate for diagnosis, but clamp near-edge points
                # so they can still be tracked rather than discarded.
                u = min(1.0, max(0.0, raw_u))
                v = min(1.0, max(0.0, raw_v))
                boundary_clamped = (abs(u - raw_u) > 1e-9 or abs(v - raw_v) > 1e-9)

                if u < 0.46:
                    lane = "left"
                elif u > 0.54:
                    lane = "right"
                else:
                    lane = "center"

                if not in_arena:
                    side = "outside_arena"
                elif abs(v - river_v) <= 0.045:
                    side = "river"
                elif v < river_v:
                    side = "enemy"
                else:
                    side = "friendly"

                class_name = str(prediction.get("class", "unknown"))
                assigned_track = None

                if in_arena:
                    best_track = None
                    best_distance = MAX_TRACK_DISTANCE
                    for track in tracks:
                        if track["class"] != class_name or track["track_id"] in used_track_ids:
                            continue
                        distance = math.hypot(u - track["u"], v - track["v"])
                        if distance < best_distance:
                            best_distance = distance
                            best_track = track

                    if best_track is None:
                        assigned_track = next_track_id
                        next_track_id += 1
                        tracks.append({
                            "track_id": assigned_track,
                            "class": class_name,
                            "u": u,
                            "v": v,
                            "last_time": now,
                        })
                    else:
                        assigned_track = best_track["track_id"]
                        best_track["u"] = u
                        best_track["v"] = v
                        best_track["last_time"] = now
                    used_track_ids.add(assigned_track)

                spatial_troops.append({
                    "track_id": assigned_track,
                    "class": class_name,
                    "class_id": prediction.get("class_id"),
                    "confidence": round(confidence, 4),
                    "detection_id": prediction.get("detection_id"),
                    "bbox_original": {
                        "x": box_x,
                        "y": box_y,
                        "width": box_w,
                        "height": box_h,
                    },
                    "ground_position_calibrated_px": {
                        "x": round(base_x, 2),
                        "y": round(base_y, 2),
                    },
                    "arena_position": {
                        "x": round(u, 4),
                        "y": round(v, 4),
                    },
                    "arena_position_raw": {
                        "x": round(raw_u, 4),
                        "y": round(raw_v, 4),
                    },
                    "boundary_clamped": boundary_clamped,
                    "lane": lane,
                    "side": side,
                    "distance_to_river": round(abs(v - river_v), 4),
                    "in_arena": in_arena,
                })

            stats["processed_records"] += 1
            stats["accepted_detections"] += len(spatial_troops)
            if spatial_troops:
                stats["frames_with_troops"] += 1

            state = {
                "timestamp": record.get("timestamp"),
                "frame_number": record.get("frame_number"),
                "source_image_size": {"width": width, "height": height},
                "calibration_size": {"width": cal_w, "height": cal_h},
                "river_position_normalized": round(river_v, 4),
                "troop_count": len(spatial_troops),
                "troops": spatial_troops,
            }
            output_file.write(json.dumps(state, separators=(",", ":")) + "\n")
            latest_state = state

    if latest_state is not None:
        LATEST_PATH.write_text(json.dumps(latest_state, indent=2), encoding="utf-8")

    global OVERLAY_IMAGE_PATH, OVERLAY_IMAGE_COMPATIBLE
    OVERLAY_IMAGE_PATH = OUTPUT_DIR / "live_latest.jpg"
    OVERLAY_IMAGE_COMPATIBLE = True
    overlay_created = create_overlay(cal_w, cal_h, corners, bridges, river_y)

    print("\nSpatial extraction complete")
    print(f"Calibration: {cal_w} x {cal_h}")
    print(f"River line (normalized arena Y): {river_v:.4f}")
    print(f"Records seen: {stats['records_seen']}")
    print(f"Records processed: {stats['processed_records']}")
    print(f"Skipped (different aspect ratio): {stats['skipped_aspect_mismatch']}")
    print(f"Invalid JSON records: {stats['invalid_json_records']}")
    print(f"Detections accepted: {stats['accepted_detections']}")
    print(f"Filtered by confidence (< {args.confidence:.2f}): {stats['below_confidence']}")
    print(f"Detections outside arena (beyond {ARENA_EDGE_TOLERANCE:.0%} edge tolerance): {stats['outside_arena']}")
    print(f"Frames containing accepted troops: {stats['frames_with_troops']}")
    print(f"Tracks created: {next_track_id - 1}")
    print(f"Spatial history: {STATES_PATH}")
    print(f"Latest spatial state: {LATEST_PATH}")
    if overlay_created:
        print(f"Calibration overlay: {OVERLAY_PATH}")

    if not all(bridge_checks):
        print("\nCALIBRATION NOTE:")
        if not bridge_checks[0]:
            print("- left_bridge_center is outside the arena quadrilateral.")
        if not bridge_checks[1]:
            print("- right_bridge_center is outside the arena quadrilateral.")
        print("- For now, the river line uses the average bridge Y coordinate;")
        print("  left/right lanes are derived from the calibrated arena centerline.")
        print("- Inspect arena_debug_overlay.jpg before relying on lane/river labels.")


if __name__ == "__main__":
    main()
