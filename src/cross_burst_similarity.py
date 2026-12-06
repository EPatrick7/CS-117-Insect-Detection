"""Find photos of the same setting that fall in different capture bursts.

A burst is consecutive shots from one camera at most 60 seconds apart. Photos
already in the same burst are not compared. Remaining pairs whose capture times
differ by at most --window seconds are matched with SIFT. A pair is reported
only when those matches fit one homography and warping one photo onto the other
actually lines the pixels up. Inlier count alone is not enough: soybean leaves
repeat, so a homography can lock onto veins of two different plants.

usage:
    python src/cross_burst_similarity.py
    python src/cross_burst_similarity.py --window 900 --min-inliers 15
"""
import argparse
import csv
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from PIL.ExifTags import TAGS

BURST_GAP_SECONDS = 60
REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val", "test", "reserve")


def capture_info(path):
    with Image.open(path) as image:
        exif = image.getexif()
        fields = {TAGS.get(key, key): value for key, value in exif.items()}
        if exif and 0x8769 in exif:
            fields.update({TAGS.get(key, key): value for key, value in exif.get_ifd(0x8769).items()})
    taken = fields.get("DateTimeOriginal") or fields.get("DateTime")
    captured = datetime.strptime(taken, "%Y:%m:%d %H:%M:%S") if taken else None
    camera = str(fields.get("Model") or "").replace("\x00", "").strip()
    return captured, camera


def load_photos(data_dir):
    photos = []
    for split in SPLITS:
        folder = data_dir / split
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            captured, camera = capture_info(path)
            photos.append({
                "stem": path.stem,
                "path": path,
                "split": split,
                "captured": captured,
                "camera": camera,
            })
    return photos


def assign_bursts(photos, gap_seconds):
    """Chain same-camera shots that were taken within gap_seconds of the previous shot."""
    sequenced = sorted(
        (photo for photo in photos if photo["captured"]),
        key=lambda photo: (photo["camera"], photo["captured"], photo["stem"]),
    )
    burst_id = 0
    previous = None
    for photo in sequenced:
        gap = None if previous is None else (photo["captured"] - previous["captured"]).total_seconds()
        if previous is None or photo["camera"] != previous["camera"] or gap > gap_seconds:
            if previous is not None:
                burst_id += 1
        photo["burst"] = burst_id
        previous = photo
    next_id = burst_id + 1 if sequenced else 0
    for photo in photos:
        if "burst" not in photo:
            photo["burst"] = next_id
            next_id += 1
    return next_id


def candidate_pairs(photos, window_seconds):
    """Different bursts, close in time. Undated photos are compared with every other burst."""
    dated = sorted((photo for photo in photos if photo["captured"]), key=lambda photo: photo["captured"])
    pairs = []
    for index, left in enumerate(dated):
        for right in dated[index + 1:]:
            gap = (right["captured"] - left["captured"]).total_seconds()
            if gap > window_seconds:
                break
            if left["burst"] != right["burst"]:
                pairs.append((left, right, gap))
    undated = [photo for photo in photos if photo["captured"] is None]
    for left in undated:
        for right in photos:
            if left is right or left["burst"] == right["burst"]:
                continue
            if right["captured"] is None and left["stem"] > right["stem"]:
                continue
            pairs.append((left, right, None))
    return pairs


def grayscale(path, max_side):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("L")
        width, height = image.size
        scale = max_side / max(width, height)
        if scale < 1:
            image = image.resize((int(width * scale), int(height * scale)), Image.Resampling.BILINEAR)
        return np.asarray(image)


def sift_features(photos, max_side, nfeatures):
    detector = cv2.SIFT_create(nfeatures=nfeatures)
    features = {}
    for index, photo in enumerate(photos, start=1):
        image = grayscale(photo["path"], max_side)
        keypoints, descriptors = detector.detectAndCompute(image, None)
        if descriptors is None or len(keypoints) < 8:
            features[photo["stem"]] = None
        else:
            points = np.float32([keypoint.pt for keypoint in keypoints])
            features[photo["stem"]] = (image, points, descriptors)
        if index % 400 == 0 or index == len(photos):
            print(f"descriptors {index}/{len(photos)}", flush=True)
    return features


def warp_agreement(left_image, right_image, homography):
    """Correlation of the left photo after it is warped onto the right photo."""
    height, width = right_image.shape
    warped = cv2.warpPerspective(left_image, homography, (width, height))
    cover = cv2.warpPerspective(np.full(left_image.shape, 255, np.uint8), homography, (width, height)) > 0
    overlap = float(cover.mean())
    if int(cover.sum()) < 500:
        return 0.0, overlap
    left_values = warped[cover].astype(np.float32)
    right_values = right_image[cover].astype(np.float32)
    left_values -= left_values.mean()
    right_values -= right_values.mean()
    denom = float(np.linalg.norm(left_values) * np.linalg.norm(right_values)) + 1e-8
    return float(left_values @ right_values) / denom, overlap


def homography_inliers(left_features, right_features, matcher):
    if left_features is None or right_features is None:
        return 0, 0, 0.0, 0.0
    left_image, left_points, left_descriptors = left_features
    right_image, right_points, right_descriptors = right_features
    pairs = matcher.knnMatch(left_descriptors, right_descriptors, k=2)
    good = []
    for pair in pairs:
        if len(pair) < 2:
            continue
        best, second = pair
        if best.distance < 0.75 * second.distance:
            good.append(best)
    if len(good) < 8:
        return len(good), 0, 0.0, 0.0
    source = np.float32([left_points[match.queryIdx] for match in good])
    destination = np.float32([right_points[match.trainIdx] for match in good])
    homography, mask = cv2.findHomography(source, destination, cv2.USAC_MAGSAC, 4.0)
    inliers = int(mask.ravel().sum()) if mask is not None else 0
    if homography is None:
        return len(good), inliers, 0.0, 0.0
    agreement, overlap = warp_agreement(left_image, right_image, homography)
    return len(good), inliers, agreement, overlap


def train_holdout_pairs(hits):
    """Pairs with one photo in train and the other in val or test."""
    found = []
    for hit in hits:
        splits = {hit[0]["split"], hit[1]["split"]}
        if "train" in splits and splits & {"val", "test"}:
            found.append(hit)
    return found


def write_log(path, photos, n_bursts, undated, pairs, hits, args):
    removable = train_holdout_pairs(hits)
    lines = [
        "Cross-burst similarity",
        datetime.now().strftime("%Y-%m-%d %H:%M"),
        "",
        f"Photos: {len(photos)} across train, val, test, and reserve.",
        f"Bursts: {n_bursts}. Photos without a timestamp: {undated}.",
        "A burst is consecutive shots from one camera at most "
        f"{args.burst_gap:g} seconds apart. Same-burst pairs were not compared.",
        f"Other pairs taken within {args.window:g} seconds were matched with SIFT and a homography.",
        f"Candidates compared: {len(pairs)}.",
        "A pair is kept when the warp of one photo onto the other lines up: "
        f"at least {args.min_inliers} inliers, agreement >= {args.min_agreement:g}, "
        f"overlap >= {args.min_overlap:g}.",
        "",
        f"Lookalike pairs: {len(hits)}.",
        f"Training photos that match a val or test photo: {len(removable)}.",
        "",
    ]
    if removable:
        lines.append("These training photos share a scene with val or test:")
        for left, right, gap, _good, _inliers, agreement, _overlap in removable:
            gap_text = "undated" if gap is None else f"{gap:.0f}s apart"
            lines.append(
                f"  {left['stem']} ({left['split']}) ~ {right['stem']} ({right['split']})  "
                f"agreement {agreement:.3f}  {gap_text}"
            )
    else:
        lines.append("No training photo matches a validation or test photo.")
        lines.append("Nothing was removed from the training set.")
    lines.append("")
    lines.append(f"Pair table: {args.out}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def known_links(path):
    if not path.is_file():
        return set()
    links = set()
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            links.add(tuple(sorted((row["photo_a"], row["photo_b"]))))
    return links


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data/INSECT12C")
    parser.add_argument("--links", type=Path, default=REPO_ROOT / "data/INSECT12C/visual_group_links.csv")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results/cross_burst_matches.csv")
    parser.add_argument("--window", type=float, default=600, help="max seconds between captures to compare")
    parser.add_argument("--burst-gap", type=float, default=BURST_GAP_SECONDS)
    parser.add_argument("--min-inliers", type=int, default=12)
    parser.add_argument("--min-agreement", type=float, default=0.37, help="min correlation after warping one photo onto the other")
    parser.add_argument("--min-overlap", type=float, default=0.20, help="min fraction of the destination covered by the warp")
    parser.add_argument("--max-side", type=int, default=640)
    parser.add_argument("--nfeatures", type=int, default=1200)
    args = parser.parse_args()

    photos = load_photos(args.data)
    n_bursts = assign_bursts(photos, args.burst_gap)
    pairs = candidate_pairs(photos, args.window)
    undated = sum(photo["captured"] is None for photo in photos)
    print(
        f"{len(photos)} photos, {n_bursts} bursts, {undated} without a timestamp, "
        f"{len(pairs)} cross-burst pairs inside {args.window:g}s",
        flush=True,
    )

    features = sift_features(photos, args.max_side, args.nfeatures)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    links = known_links(args.links)
    hits = []
    for index, (left, right, gap) in enumerate(pairs, start=1):
        good, inliers, agreement, overlap = homography_inliers(
            features[left["stem"]], features[right["stem"]], matcher
        )
        aligned = inliers >= args.min_inliers and agreement >= args.min_agreement and overlap >= args.min_overlap
        if aligned:
            hits.append((left, right, gap, good, inliers, agreement, overlap))
        if index % 2000 == 0 or index == len(pairs):
            print(f"compared {index}/{len(pairs)}  hits {len(hits)}", flush=True)

    hits.sort(key=lambda item: (-item[5], -item[4], item[0]["stem"], item[1]["stem"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "photo_a", "split_a", "burst_a", "captured_a", "camera_a",
            "photo_b", "split_b", "burst_b", "captured_b", "camera_b",
            "seconds_apart", "good_matches", "inliers", "inlier_ratio",
            "agreement", "overlap", "same_split", "known_visual_link",
        ])
        for left, right, gap, good, inliers, agreement, overlap in hits:
            key = tuple(sorted((left["stem"], right["stem"])))
            writer.writerow([
                left["stem"], left["split"], left["burst"],
                left["captured"].isoformat(sep=" ") if left["captured"] else "",
                left["camera"],
                right["stem"], right["split"], right["burst"],
                right["captured"].isoformat(sep=" ") if right["captured"] else "",
                right["camera"],
                "" if gap is None else f"{gap:.0f}",
                good, inliers, f"{inliers / good:.3f}" if good else "",
                f"{agreement:.3f}", f"{overlap:.3f}",
                left["split"] == right["split"],
                key in links,
            ])

    cross_split = [hit for hit in hits if hit[0]["split"] != hit[1]["split"]]
    already_known = sum(tuple(sorted((left["stem"], right["stem"]))) in links for left, right, *_ in hits)
    print(
        f"{len(hits)} pairs with at least {args.min_inliers} inliers, "
        f"agreement >= {args.min_agreement:g}, overlap >= {args.min_overlap:g}",
        flush=True,
    )
    print(f"{len(cross_split)} of those sit in different splits", flush=True)
    print(f"{already_known} are already listed in {args.links}", flush=True)
    log_path = write_log(args.out.with_suffix(".log"), photos, n_bursts, undated, pairs, hits, args)
    print(f"wrote {args.out}", flush=True)
    print(f"wrote {log_path}", flush=True)
    for left, right, gap, good, inliers, agreement, overlap in hits[:25]:
        gap_text = "undated" if gap is None else f"{gap:.0f}s"
        relation = "same split" if left["split"] == right["split"] else "DIFFERENT splits"
        print(
            f"  {left['stem']} ({left['split']}) ~ {right['stem']} ({right['split']})  "
            f"agreement {agreement:.2f}  inliers {inliers}/{good}  {gap_text}  {relation}",
            flush=True,
        )


if __name__ == "__main__":
    main()
