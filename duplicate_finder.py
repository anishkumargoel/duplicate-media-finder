#!/usr/bin/env python3
"""
Duplicate Photo & Video Finder (Browser UI)
-------------------------------------------
Run this script to launch a local web interface for detecting and deleting
duplicate photos and videos in this folder (and optional subfolders).

Usage:
    python duplicate_finder.py [--dir PATH] [--port 5050] [--no-browser]
"""

import argparse
import collections
import ctypes
from ctypes import wintypes
import hashlib
import io
import mimetypes
import os
import subprocess
import sys
import threading
import time
import urllib.parse
import webbrowser
from datetime import datetime
from pathlib import Path

from flask import Flask, Response, abort, jsonify, request, send_file

try:
    import cv2
    import numpy as np
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

# Supported media extensions
PHOTO_EXTS = {
    ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp",
    ".tif", ".tiff", ".heic", ".heif", ".avif",
}
VIDEO_EXTS = {
    ".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v",
    ".3gp", ".wmv", ".flv", ".mts", ".m2ts",
}
MEDIA_EXTS = PHOTO_EXTS | VIDEO_EXTS
HEIC_EXTS = {".heic", ".heif"}

app = Flask(__name__)

# Global scan state
STATE_LOCK = threading.Lock()
SCAN_STATE = {
    "status": "idle",          # idle | scanning | done | error
    "folder": "",
    "recursive": True,
    "mode": "exact",           # exact | exact_and_similar
    "similarity_threshold": 6, # Hamming distance (0-16) for 64-bit dHash
    "progress": 0,
    "total": 0,
    "phase": "",
    "error": None,
    "started_at": None,
    "finished_at": None,
    "stats": {
        "total_files": 0,
        "photo_count": 0,
        "video_count": 0,
        "duplicate_groups": 0,
        "duplicate_files": 0,
        "reclaimable_bytes": 0,
    },
    "groups": [],
    "deleted_count": 0,
    "freed_bytes": 0,
}

# In-memory cache for transcoded HEIC previews (path -> jpeg bytes)
PREVIEW_CACHE = {}
PREVIEW_CACHE_MAX = 250


def is_photo(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in PHOTO_EXTS


def is_video(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in VIDEO_EXTS


def sha256_partial(path: str, chunk_size: int = 65536) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        data = f.read(chunk_size)
        h.update(data)
    return h.hexdigest()


def sha256_full(path: str, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def decode_heic_to_jpeg(path: str, max_dim: int = 1000) -> bytes | None:
    """Use ffmpeg to convert a HEIC/HEIF image to JPEG bytes."""
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", path,
        "-frames:v", "1",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-q:v", "5",
        "-",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=15)
        if res.returncode == 0 and res.stdout:
            data = res.stdout
            if max_dim and HAS_CV2:
                arr = np.frombuffer(data, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is not None:
                    h, w = img.shape[:2]
                    if max(h, w) > max_dim:
                        scale = max_dim / float(max(h, w))
                        img = cv2.resize(
                            img,
                            (max(1, int(w * scale)), max(1, int(h * scale))),
                            interpolation=cv2.INTER_AREA,
                        )
                        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                        if ok:
                            return buf.tobytes()
            return data
    except Exception:
        pass
    return None


def compute_dhash_from_bgr(img) -> int | None:
    """Compute a 64-bit difference hash (dHash) from an OpenCV BGR image."""
    if img is None or img.size == 0:
        return None
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return bits


def compute_photo_dhash(path: str) -> int | None:
    if not HAS_CV2:
        return None
    ext = os.path.splitext(path)[1].lower()
    img = None
    if ext in HEIC_EXTS:
        jpg_bytes = decode_heic_to_jpeg(path, max_dim=256)
        if jpg_bytes:
            arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    else:
        try:
            # Handle Unicode paths on Windows safely via np.fromfile
            arr = np.fromfile(path, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception:
            img = None
    return compute_dhash_from_bgr(img)


def compute_video_signature(path: str) -> tuple[float, list[int]] | None:
    """Return (duration_sec, [dhash1, dhash2, dhash3]) for a video."""
    if not HAS_CV2:
        return None
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        duration = (frame_count / fps) if (fps > 0 and frame_count > 0) else 0.0
        hashes = []
        sample_ratios = [0.15, 0.50, 0.85] if frame_count >= 10 else [0.0]
        for ratio in sample_ratios:
            target = int(frame_count * ratio) if frame_count > 0 else 0
            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            ok, frame = cap.read()
            if ok and frame is not None:
                h = compute_dhash_from_bgr(frame)
                if h is not None:
                    hashes.append(h)
        if not hashes:
            return None
        return (duration, hashes)
    finally:
        cap.release()


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def file_metadata(path: str, root: str) -> dict:
    st = os.stat(path)
    rel = os.path.relpath(path, root)
    ext = os.path.splitext(path)[1].lower()
    mtype = "video" if ext in VIDEO_EXTS else "photo"
    return {
        "path": os.path.abspath(path),
        "rel_path": rel.replace("\\", "/"),
        "name": os.path.basename(path),
        "folder": os.path.dirname(rel).replace("\\", "/") or ".",
        "size": st.st_size,
        "mtime": st.st_mtime,
        "mtime_str": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"),
        "ext": ext,
        "type": mtype,
    }


def sort_group_files(files: list[dict]) -> list[dict]:
    """Order files so the best 'original' candidate appears first:
    prefer non-copy names (no '(1)', 'copy'), older mtime, larger size, shorter path.
    """
    def key_fn(f):
        name_l = f["name"].lower()
        looks_like_copy = (
            "(" in name_l and ")" in name_l
            or "copy" in name_l
            or "duplicate" in name_l
        )
        return (
            1 if looks_like_copy else 0,
            -f["size"],
            f["mtime"],
            len(f["rel_path"]),
            f["rel_path"].lower(),
        )
    return sorted(files, key=key_fn)


def run_scan_worker(folder: str, recursive: bool, mode: str, threshold: int):
    try:
        root = os.path.abspath(folder)
        if not os.path.isdir(root):
            raise ValueError(f"Folder does not exist: {root}")

        with STATE_LOCK:
            SCAN_STATE.update({
                "status": "scanning",
                "folder": root,
                "recursive": recursive,
                "mode": mode,
                "similarity_threshold": threshold,
                "progress": 0,
                "total": 0,
                "phase": "Discovering media files...",
                "error": None,
                "started_at": time.time(),
                "finished_at": None,
                "groups": [],
            })

        # 1. Discover media files
        media_files = []
        photo_count = 0
        video_count = 0
        if recursive:
            for dirpath, _, filenames in os.walk(root):
                for fn in filenames:
                    ext = os.path.splitext(fn)[1].lower()
                    if ext in MEDIA_EXTS:
                        full = os.path.join(dirpath, fn)
                        media_files.append(full)
                        if ext in PHOTO_EXTS:
                            photo_count += 1
                        else:
                            video_count += 1
        else:
            for entry in os.scandir(root):
                if entry.is_file():
                    ext = os.path.splitext(entry.name)[1].lower()
                    if ext in MEDIA_EXTS:
                        media_files.append(entry.path)
                        if ext in PHOTO_EXTS:
                            photo_count += 1
                        else:
                            video_count += 1

        total_files = len(media_files)
        with STATE_LOCK:
            SCAN_STATE["total"] = total_files
            SCAN_STATE["phase"] = f"Grouping {total_files} files by size..."

        # 2. Exact duplicates: group by size -> partial hash -> full SHA-256
        by_size = collections.defaultdict(list)
        for idx, p in enumerate(media_files):
            try:
                sz = os.path.getsize(p)
                if sz > 0:
                    by_size[sz].append(p)
            except OSError:
                continue
            if idx % 200 == 0:
                with STATE_LOCK:
                    SCAN_STATE["progress"] = idx

        size_candidates = [paths for paths in by_size.values() if len(paths) > 1]
        cand_total = sum(len(g) for g in size_candidates)

        with STATE_LOCK:
            SCAN_STATE["phase"] = f"Hashing {cand_total} same-size candidates..."
            SCAN_STATE["progress"] = 0
            SCAN_STATE["total"] = max(cand_total, 1)

        by_partial = collections.defaultdict(list)
        done = 0
        for paths in size_candidates:
            for p in paths:
                try:
                    ph = sha256_partial(p)
                    by_partial[(os.path.getsize(p), ph)].append(p)
                except OSError:
                    pass
                done += 1
                if done % 25 == 0:
                    with STATE_LOCK:
                        SCAN_STATE["progress"] = done

        partial_candidates = [paths for paths in by_partial.values() if len(paths) > 1]
        full_total = sum(len(g) for g in partial_candidates)

        with STATE_LOCK:
            SCAN_STATE["phase"] = f"Verifying {full_total} exact duplicate candidates..."
            SCAN_STATE["progress"] = 0
            SCAN_STATE["total"] = max(full_total, 1)

        by_full = collections.defaultdict(list)
        done = 0
        for paths in partial_candidates:
            for p in paths:
                try:
                    fh = sha256_full(p)
                    by_full[fh].append(p)
                except OSError:
                    pass
                done += 1
                if done % 10 == 0:
                    with STATE_LOCK:
                        SCAN_STATE["progress"] = done

        groups = []
        exact_matched_paths = set()
        group_id = 1

        for fh, paths in by_full.items():
            if len(paths) < 2:
                continue
            items = sort_group_files([file_metadata(p, root) for p in paths])
            exact_matched_paths.update(os.path.abspath(p) for p in paths)
            mtype = items[0]["type"]
            reclaim = sum(it["size"] for it in items[1:])
            groups.append({
                "id": f"exact-{group_id}",
                "match_type": "exact",
                "media_type": mtype,
                "reason": "Identical file content (SHA-256)",
                "reclaimable_bytes": reclaim,
                "files": items,
            })
            group_id += 1

        # 3. Optional: visually similar photos & videos
        if mode == "exact_and_similar" and HAS_CV2:
            # Pick one representative per exact group + all unmatched files
            representatives = []
            exact_group_map = {}
            for g in groups:
                rep = g["files"][0]["path"]
                exact_group_map[rep] = g
                representatives.append(rep)
            for p in media_files:
                ap = os.path.abspath(p)
                if ap not in exact_matched_paths:
                    representatives.append(ap)

            photo_reps = [p for p in representatives if is_photo(p)]
            video_reps = [p for p in representatives if is_video(p)]

            with STATE_LOCK:
                SCAN_STATE["phase"] = f"Analyzing visual similarity for {len(photo_reps)} photos..."
                SCAN_STATE["progress"] = 0
                SCAN_STATE["total"] = max(len(photo_reps) + len(video_reps), 1)

            photo_hashes = []
            processed = 0
            for p in photo_reps:
                h = compute_photo_dhash(p)
                if h is not None:
                    photo_hashes.append((p, h))
                processed += 1
                if processed % 15 == 0:
                    with STATE_LOCK:
                        SCAN_STATE["progress"] = processed

            # Cluster visually similar photos using Union-Find
            n_photos = len(photo_hashes)
            parent = list(range(n_photos))

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def union(a, b):
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra

            for i in range(n_photos):
                hi = photo_hashes[i][1]
                for j in range(i + 1, n_photos):
                    if hamming_distance(hi, photo_hashes[j][1]) <= threshold:
                        union(i, j)

            clusters = collections.defaultdict(list)
            for i in range(n_photos):
                clusters[find(i)].append(photo_hashes[i][0])

            sim_id = 1
            for members in clusters.values():
                if len(members) < 2:
                    continue
                # Expand any exact-group representatives
                all_paths = []
                for m in members:
                    if m in exact_group_map:
                        all_paths.extend(f["path"] for f in exact_group_map[m]["files"])
                    else:
                        all_paths.append(m)
                # Deduplicate preserving order
                unique_paths = list(dict.fromkeys(all_paths))
                items = sort_group_files([file_metadata(p, root) for p in unique_paths])
                reclaim = sum(it["size"] for it in items[1:])
                groups.append({
                    "id": f"similar-photo-{sim_id}",
                    "match_type": "similar",
                    "media_type": "photo",
                    "reason": f"Visually similar photos (dHash ≤ {threshold})",
                    "reclaimable_bytes": reclaim,
                    "files": items,
                })
                sim_id += 1

            # Videos visual similarity
            with STATE_LOCK:
                SCAN_STATE["phase"] = f"Analyzing visual similarity for {len(video_reps)} videos..."

            video_sigs = []
            for p in video_reps:
                sig = compute_video_signature(p)
                if sig is not None:
                    video_sigs.append((p, sig[0], sig[1]))
                processed += 1
                if processed % 5 == 0:
                    with STATE_LOCK:
                        SCAN_STATE["progress"] = processed

            n_vids = len(video_sigs)
            vparent = list(range(n_vids))

            def vfind(x):
                while vparent[x] != x:
                    vparent[x] = vparent[vparent[x]]
                    x = vparent[x]
                return x

            for i in range(n_vids):
                _, dur_i, hashes_i = video_sigs[i]
                for j in range(i + 1, n_vids):
                    _, dur_j, hashes_j = video_sigs[j]
                    # Duration within 2 seconds or 10%
                    if abs(dur_i - dur_j) > max(2.0, 0.10 * max(dur_i, dur_j)):
                        continue
                    pairs = min(len(hashes_i), len(hashes_j))
                    if pairs == 0:
                        continue
                    avg_dist = sum(
                        hamming_distance(hashes_i[k], hashes_j[k]) for k in range(pairs)
                    ) / pairs
                    if avg_dist <= threshold:
                        ri, rj = vfind(i), vfind(j)
                        if ri != rj:
                            vparent[rj] = ri

            vclusters = collections.defaultdict(list)
            for i in range(n_vids):
                vclusters[vfind(i)].append(video_sigs[i][0])

            vsim_id = 1
            for members in vclusters.values():
                if len(members) < 2:
                    continue
                all_paths = []
                for m in members:
                    if m in exact_group_map:
                        all_paths.extend(f["path"] for f in exact_group_map[m]["files"])
                    else:
                        all_paths.append(m)
                unique_paths = list(dict.fromkeys(all_paths))
                items = sort_group_files([file_metadata(p, root) for p in unique_paths])
                reclaim = sum(it["size"] for it in items[1:])
                groups.append({
                    "id": f"similar-video-{vsim_id}",
                    "match_type": "similar",
                    "media_type": "video",
                    "reason": f"Visually similar videos (dHash ≤ {threshold})",
                    "reclaimable_bytes": reclaim,
                    "files": items,
                })
                vsim_id += 1

        # Sort groups: exact first, then largest reclaimable space first
        groups.sort(key=lambda g: (0 if g["match_type"] == "exact" else 1, -g["reclaimable_bytes"]))

        dup_files = sum(len(g["files"]) - 1 for g in groups)
        reclaim_total = sum(g["reclaimable_bytes"] for g in groups)

        with STATE_LOCK:
            SCAN_STATE.update({
                "status": "done",
                "phase": "Scan complete",
                "progress": SCAN_STATE["total"],
                "finished_at": time.time(),
                "groups": groups,
                "stats": {
                    "total_files": total_files,
                    "photo_count": photo_count,
                    "video_count": video_count,
                    "duplicate_groups": len(groups),
                    "duplicate_files": dup_files,
                    "reclaimable_bytes": reclaim_total,
                },
            })
    except Exception as exc:
        with STATE_LOCK:
            SCAN_STATE.update({
                "status": "error",
                "phase": "Error",
                "error": str(exc),
                "finished_at": time.time(),
            })


def send_to_recycle_bin_windows(path: str) -> bool:
    """Move a file to the Windows Recycle Bin using Shell32 SHFileOperationW."""
    class SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND),
            ("wFunc", wintypes.UINT),
            ("pFrom", wintypes.LPCWSTR),
            ("pTo", wintypes.LPCWSTR),
            ("fFlags", wintypes.WORD),
            ("fAnyOperationsAborted", wintypes.BOOL),
            ("hNameMappings", wintypes.LPVOID),
            ("lpszProgressTitle", wintypes.LPCWSTR),
        ]

    FO_DELETE = 3
    FOF_SILENT = 0x0004
    FOF_NOCONFIRMATION = 0x0010
    FOF_ALLOWUNDO = 0x0040
    FOF_NOERRORUI = 0x0400

    op = SHFILEOPSTRUCTW()
    op.hwnd = None
    op.wFunc = FO_DELETE
    op.pFrom = os.path.abspath(path) + "\0\0"
    op.pTo = None
    op.fFlags = FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI
    op.fAnyOperationsAborted = False
    op.hNameMappings = None
    op.lpszProgressTitle = None

    res = ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    return res == 0 and not op.fAnyOperationsAborted


def is_path_within_root(target: str, root: str) -> bool:
    try:
        t = os.path.abspath(target)
        r = os.path.abspath(root)
        return os.path.commonpath([t, r]) == r
    except ValueError:
        return False


# ------------------------- Flask Routes ------------------------- #

@app.route("/")
def index():
    return Response(HTML_PAGE, mimetype="text/html")


@app.route("/api/config", methods=["GET"])
def api_config():
    with STATE_LOCK:
        return jsonify({
            "default_folder": app.config["DEFAULT_FOLDER"],
            "has_cv2": HAS_CV2,
            "is_windows": sys.platform == "win32",
            "state": {
                "status": SCAN_STATE["status"],
                "folder": SCAN_STATE["folder"] or app.config["DEFAULT_FOLDER"],
                "recursive": SCAN_STATE["recursive"],
                "mode": SCAN_STATE["mode"],
                "similarity_threshold": SCAN_STATE["similarity_threshold"],
            },
        })


@app.route("/api/scan", methods=["POST"])
def api_scan():
    data = request.get_json(silent=True) or {}
    folder = (data.get("folder") or app.config["DEFAULT_FOLDER"]).strip()
    recursive = bool(data.get("recursive", True))
    mode = data.get("mode", "exact")
    if mode not in ("exact", "exact_and_similar"):
        mode = "exact"
    threshold = int(data.get("similarity_threshold", 6))
    threshold = max(0, min(16, threshold))

    if not os.path.isdir(folder):
        return jsonify({"error": f"Folder not found: {folder}"}), 400

    with STATE_LOCK:
        if SCAN_STATE["status"] == "scanning":
            return jsonify({"error": "A scan is already in progress."}), 409
        SCAN_STATE.update({
            "status": "scanning",
            "folder": os.path.abspath(folder),
            "recursive": recursive,
            "mode": mode,
            "similarity_threshold": threshold,
            "progress": 0,
            "total": 0,
            "phase": "Starting scan...",
            "error": None,
            "started_at": time.time(),
            "finished_at": None,
            "groups": [],
        })

    t = threading.Thread(
        target=run_scan_worker,
        args=(folder, recursive, mode, threshold),
        daemon=True,
    )
    t.start()
    return jsonify({"ok": True})


@app.route("/api/status", methods=["GET"])
def api_status():
    with STATE_LOCK:
        elapsed = None
        if SCAN_STATE["started_at"]:
            end = SCAN_STATE["finished_at"] or time.time()
            elapsed = round(end - SCAN_STATE["started_at"], 2)
        return jsonify({
            "status": SCAN_STATE["status"],
            "folder": SCAN_STATE["folder"],
            "mode": SCAN_STATE["mode"],
            "progress": SCAN_STATE["progress"],
            "total": SCAN_STATE["total"],
            "phase": SCAN_STATE["phase"],
            "error": SCAN_STATE["error"],
            "elapsed": elapsed,
            "stats": SCAN_STATE["stats"],
            "deleted_count": SCAN_STATE["deleted_count"],
            "freed_bytes": SCAN_STATE["freed_bytes"],
            "groups": SCAN_STATE["groups"] if SCAN_STATE["status"] == "done" else [],
        })


@app.route("/api/media", methods=["GET"])
def api_media():
    path = request.args.get("path", "")
    with STATE_LOCK:
        root = SCAN_STATE["folder"] or app.config["DEFAULT_FOLDER"]
    if not path or not is_path_within_root(path, root) or not os.path.isfile(path):
        abort(404)

    ext = os.path.splitext(path)[1].lower()
    if ext in HEIC_EXTS:
        cached = PREVIEW_CACHE.get(path)
        if cached is None:
            cached = decode_heic_to_jpeg(path, max_dim=1200)
            if cached is None:
                abort(415)
            if len(PREVIEW_CACHE) >= PREVIEW_CACHE_MAX:
                PREVIEW_CACHE.pop(next(iter(PREVIEW_CACHE)))
            PREVIEW_CACHE[path] = cached
        return Response(cached, mimetype="image/jpeg")

    mime, _ = mimetypes.guess_type(path)
    return send_file(path, mimetype=mime or "application/octet-stream", conditional=True)


@app.route("/api/delete", methods=["POST"])
def api_delete():
    data = request.get_json(silent=True) or {}
    paths = data.get("paths") or []
    use_trash = bool(data.get("use_trash", True))

    with STATE_LOCK:
        root = SCAN_STATE["folder"] or app.config["DEFAULT_FOLDER"]

    deleted = []
    failed = []
    freed = 0

    for p in paths:
        ap = os.path.abspath(p)
        if not is_path_within_root(ap, root):
            failed.append({"path": p, "error": "Outside scanned folder"})
            continue
        if not os.path.isfile(ap):
            failed.append({"path": p, "error": "File not found"})
            continue
        try:
            sz = os.path.getsize(ap)
            if use_trash and sys.platform == "win32":
                ok = send_to_recycle_bin_windows(ap)
                if not ok:
                    raise RuntimeError("Recycle Bin operation failed")
            else:
                os.remove(ap)
            deleted.append(ap)
            freed += sz
            PREVIEW_CACHE.pop(ap, None)
        except Exception as exc:
            failed.append({"path": p, "error": str(exc)})

    deleted_set = set(deleted)
    with STATE_LOCK:
        new_groups = []
        for g in SCAN_STATE["groups"]:
            remaining = [f for f in g["files"] if f["path"] not in deleted_set]
            if len(remaining) >= 2:
                g["files"] = remaining
                g["reclaimable_bytes"] = sum(it["size"] for it in remaining[1:])
                new_groups.append(g)
        SCAN_STATE["groups"] = new_groups
        SCAN_STATE["deleted_count"] += len(deleted)
        SCAN_STATE["freed_bytes"] += freed
        SCAN_STATE["stats"]["duplicate_groups"] = len(new_groups)
        SCAN_STATE["stats"]["duplicate_files"] = sum(len(g["files"]) - 1 for g in new_groups)
        SCAN_STATE["stats"]["reclaimable_bytes"] = sum(g["reclaimable_bytes"] for g in new_groups)

    return jsonify({
        "deleted": deleted,
        "failed": failed,
        "freed_bytes": freed,
    })


# ------------------------- Embedded Web UI ------------------------- #

HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Duplicate Media Finder</title>
<style>
  :root {
    --bg: #0f172a;
    --surface: #1e293b;
    --surface-2: #273449;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #3b82f6;
    --accent-hover: #2563eb;
    --danger: #ef4444;
    --danger-hover: #dc2626;
    --success: #22c55e;
    --warn: #f59e0b;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    padding-bottom: 90px;
  }
  header {
    background: var(--surface);
    border-bottom: 1px solid var(--border);
    padding: 18px 24px;
    position: sticky;
    top: 0;
    z-index: 20;
  }
  .header-inner {
    max-width: 1360px;
    margin: 0 auto;
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    align-items: center;
    justify-content: space-between;
  }
  h1 {
    margin: 0;
    font-size: 20px;
    font-weight: 700;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .container {
    max-width: 1360px;
    margin: 20px auto;
    padding: 0 24px;
  }
  .panel {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 20px;
  }
  .controls-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    align-items: flex-end;
  }
  .field {
    display: flex;
    flex-direction: column;
    gap: 6px;
  }
  .field.grow { flex: 1; min-width: 260px; }
  label { font-size: 12px; color: var(--muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; }
  input[type="text"], select {
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 9px 12px;
    font-size: 14px;
  }
  .checkbox-row {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 8px 0;
    font-size: 14px;
    color: var(--text);
    cursor: pointer;
    user-select: none;
  }
  button {
    border: none;
    border-radius: 8px;
    padding: 10px 16px;
    font-size: 14px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s, opacity 0.15s;
  }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  .btn-primary { background: var(--accent); color: #fff; }
  .btn-primary:hover:not(:disabled) { background: var(--accent-hover); }
  .btn-danger { background: var(--danger); color: #fff; }
  .btn-danger:hover:not(:disabled) { background: var(--danger-hover); }
  .btn-ghost { background: var(--surface-2); color: var(--text); border: 1px solid var(--border); }
  .btn-ghost:hover:not(:disabled) { background: #334155; }
  .btn-sm { padding: 6px 10px; font-size: 12px; }

  .progress-wrap { margin-top: 14px; display: none; }
  .progress-wrap.active { display: block; }
  .progress-bar-bg {
    height: 10px;
    background: var(--bg);
    border-radius: 999px;
    overflow: hidden;
    margin-top: 6px;
  }
  .progress-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #3b82f6, #22c55e);
    width: 0%;
    transition: width 0.2s;
  }

  .stats-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
    gap: 12px;
    margin-bottom: 18px;
  }
  .stat-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
  }
  .stat-label { font-size: 12px; color: var(--muted); }
  .stat-val { font-size: 22px; font-weight: 700; margin-top: 4px; }

  .toolbar {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 16px;
  }
  .filter-pills { display: flex; gap: 8px; flex-wrap: wrap; }
  .pill {
    padding: 6px 12px;
    border-radius: 999px;
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--muted);
    font-size: 13px;
    cursor: pointer;
  }
  .pill.active { background: var(--accent); color: #fff; border-color: var(--accent); }

  .group-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 12px;
    margin-bottom: 20px;
    overflow: hidden;
  }
  .group-header {
    padding: 12px 16px;
    background: var(--surface-2);
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    justify-content: space-between;
  }
  .badge {
    display: inline-block;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
  }
  .badge-exact { background: rgba(34, 197, 94, 0.18); color: #4ade80; }
  .badge-similar { background: rgba(245, 158, 11, 0.2); color: #fbbf24; }
  .badge-type { background: rgba(59, 130, 246, 0.2); color: #60a5fa; }

  .media-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(260px, 1fr));
    gap: 14px;
    padding: 16px;
  }
  .media-card {
    background: var(--bg);
    border: 2px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    display: flex;
    flex-direction: column;
    transition: border-color 0.15s;
  }
  .media-card.selected { border-color: var(--danger); }
  .media-card.original { border-color: rgba(34, 197, 94, 0.45); }
  .media-thumb {
    width: 100%;
    height: 200px;
    background: #020617;
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    position: relative;
  }
  .media-thumb img {
    width: 100%;
    height: 100%;
    object-fit: contain;
    cursor: zoom-in;
  }
  .media-thumb video {
    width: 100%;
    height: 100%;
    object-fit: contain;
  }
  .tag-original {
    position: absolute;
    top: 8px;
    left: 8px;
    background: rgba(22, 163, 74, 0.9);
    color: #fff;
    font-size: 11px;
    font-weight: 700;
    padding: 2px 7px;
    border-radius: 6px;
  }
  .media-info {
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 4px;
    font-size: 12px;
    flex: 1;
  }
  .media-name {
    font-weight: 600;
    font-size: 13px;
    word-break: break-all;
  }
  .media-meta { color: var(--muted); word-break: break-all; }
  .media-actions {
    padding: 8px 12px;
    border-top: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }

  .sticky-bar {
    position: fixed;
    bottom: 0;
    left: 0;
    right: 0;
    background: var(--surface);
    border-top: 1px solid var(--border);
    padding: 12px 24px;
    display: none;
    z-index: 30;
  }
  .sticky-bar.visible { display: block; }
  .sticky-inner {
    max-width: 1360px;
    margin: 0 auto;
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
    justify-content: space-between;
  }

  .empty-state {
    text-align: center;
    padding: 48px 20px;
    color: var(--muted);
  }
  .lightbox {
    position: fixed;
    inset: 0;
    background: rgba(0,0,0,0.88);
    display: none;
    align-items: center;
    justify-content: center;
    z-index: 50;
    padding: 24px;
  }
  .lightbox.open { display: flex; }
  .lightbox img { max-width: 95vw; max-height: 90vh; border-radius: 8px; }
  .toast {
    position: fixed;
    top: 80px;
    right: 24px;
    background: #1e293b;
    border: 1px solid var(--border);
    padding: 12px 16px;
    border-radius: 10px;
    box-shadow: 0 10px 30px rgba(0,0,0,0.4);
    z-index: 60;
    display: none;
  }
  .toast.show { display: block; }
</style>
</head>
<body>
  <header>
    <div class="header-inner">
      <h1>Duplicate Photo &amp; Video Finder</h1>
      <div style="font-size:13px; color:var(--muted)" id="headerStatus">Ready to scan</div>
    </div>
  </header>

  <div class="container">
    <div class="panel">
      <div class="controls-grid">
        <div class="field grow">
          <label for="folderInput">Target Folder</label>
          <input type="text" id="folderInput" placeholder="C:\path\to\photos" />
        </div>
        <div class="field">
          <label for="modeSelect">Detection Mode</label>
          <select id="modeSelect">
            <option value="exact">Exact Duplicates (Fast, 100% identical)</option>
            <option value="exact_and_similar">Exact + Visually Similar (Photos &amp; Videos)</option>
          </select>
        </div>
        <div class="field" id="thresholdWrap" style="display:none; min-width:160px;">
          <label for="thresholdRange">Similarity Sensitivity: <span id="thresholdVal">6</span></label>
          <input type="range" id="thresholdRange" min="1" max="14" value="6" />
        </div>
        <label class="checkbox-row">
          <input type="checkbox" id="recursiveCheck" checked />
          Include subfolders
        </label>
        <button class="btn-primary" id="scanBtn">Start Scan</button>
      </div>

      <div class="progress-wrap" id="progressWrap">
        <div style="display:flex; justify-content:space-between; font-size:13px;">
          <span id="phaseText">Scanning...</span>
          <span id="progressPct">0%</span>
        </div>
        <div class="progress-bar-bg">
          <div class="progress-bar-fill" id="progressFill"></div>
        </div>
      </div>
    </div>

    <div id="resultsSection" style="display:none;">
      <div class="stats-grid" id="statsGrid"></div>

      <div class="toolbar">
        <div class="filter-pills">
          <span class="pill active" data-filter="all">All Cases</span>
          <span class="pill" data-filter="photo">Photos</span>
          <span class="pill" data-filter="video">Videos</span>
          <span class="pill" data-filter="exact">Exact Only</span>
          <span class="pill" data-filter="similar">Similar Only</span>
        </div>
        <div style="display:flex; gap:8px; flex-wrap:wrap; align-items:center;">
          <button class="btn-ghost btn-sm" id="autoSelectBtn">Auto-Select Duplicates (Keep 1 per case)</button>
          <button class="btn-ghost btn-sm" id="clearSelectBtn">Clear Selection</button>
        </div>
      </div>

      <div id="groupsContainer"></div>
    </div>
  </div>

  <div class="sticky-bar" id="stickyBar">
    <div class="sticky-inner">
      <div>
        <strong id="selectedCountText">0 files selected</strong>
        <span style="color:var(--muted); margin-left:8px;" id="selectedSizeText">(0 B)</span>
      </div>
      <div style="display:flex; gap:12px; align-items:center; flex-wrap:wrap;">
        <label class="checkbox-row" style="padding:0;">
          <input type="checkbox" id="trashCheck" checked />
          Move to Recycle Bin (safer)
        </label>
        <button class="btn-danger" id="deleteSelectedBtn">Delete Selected</button>
      </div>
    </div>
  </div>

  <div class="lightbox" id="lightbox">
    <img id="lightboxImg" src="" alt="Preview" />
  </div>
  <div class="toast" id="toast"></div>

<script>
let currentGroups = [];
let selectedPaths = new Set();
let fileSizeMap = new Map();
let activeFilter = "all";
let pollTimer = null;

const $ = (id) => document.getElementById(id);

function fmtBytes(bytes) {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = 0, v = bytes;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
  return `${v.toFixed(i === 0 ? 0 : 2)} ${units[i]}`;
}

function showToast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.add("show");
  setTimeout(() => t.classList.remove("show"), 3500);
}

async function init() {
  const res = await fetch("/api/config");
  const cfg = await res.json();
  $("folderInput").value = cfg.state.folder || cfg.default_folder;
  $("recursiveCheck").checked = cfg.state.recursive;
  $("modeSelect").value = cfg.state.mode;
  $("thresholdRange").value = cfg.state.similarity_threshold;
  $("thresholdVal").textContent = cfg.state.similarity_threshold;
  $("thresholdWrap").style.display = cfg.state.mode === "exact_and_similar" ? "flex" : "none";
  if (!cfg.has_cv2) {
    $("modeSelect").querySelector('option[value="exact_and_similar"]').disabled = true;
  }
  if (!cfg.is_windows) {
    $("trashCheck").checked = false;
    $("trashCheck").disabled = true;
  }
  if (cfg.state.status === "scanning" || cfg.state.status === "done") {
    pollStatus();
  }
}

$("modeSelect").addEventListener("change", (e) => {
  $("thresholdWrap").style.display = e.target.value === "exact_and_similar" ? "flex" : "none";
});
$("thresholdRange").addEventListener("input", (e) => {
  $("thresholdVal").textContent = e.target.value;
});

$("scanBtn").addEventListener("click", async () => {
  const folder = $("folderInput").value.trim();
  const recursive = $("recursiveCheck").checked;
  const mode = $("modeSelect").value;
  const similarity_threshold = parseInt($("thresholdRange").value, 10);

  selectedPaths.clear();
  updateStickyBar();
  $("scanBtn").disabled = true;
  $("progressWrap").classList.add("active");
  $("phaseText").textContent = "Starting scan...";
  $("progressFill").style.width = "5%";

  const res = await fetch("/api/scan", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ folder, recursive, mode, similarity_threshold }),
  });
  const data = await res.json();
  if (!res.ok) {
    showToast(data.error || "Failed to start scan");
    $("scanBtn").disabled = false;
    $("progressWrap").classList.remove("active");
    return;
  }
  pollStatus();
});

async function pollStatus() {
  if (pollTimer) clearTimeout(pollTimer);
  const res = await fetch("/api/status");
  const st = await res.json();

  if (st.status === "scanning") {
    $("scanBtn").disabled = true;
    $("progressWrap").classList.add("active");
    const pct = st.total > 0 ? Math.min(99, Math.round((st.progress / st.total) * 100)) : 10;
    $("phaseText").textContent = st.phase || "Scanning...";
    $("progressPct").textContent = `${pct}%`;
    $("progressFill").style.width = `${pct}%`;
    $("headerStatus").textContent = `Scanning... (${st.elapsed || 0}s)`;
    pollTimer = setTimeout(pollStatus, 400);
    return;
  }

  $("scanBtn").disabled = false;
  $("progressWrap").classList.remove("active");

  if (st.status === "error") {
    $("headerStatus").textContent = "Scan error";
    showToast(`Error: ${st.error}`);
    return;
  }

  if (st.status === "done") {
    $("headerStatus").textContent = `Scanned ${st.stats.total_files} files in ${st.elapsed}s`;
    currentGroups = st.groups || [];
    fileSizeMap.clear();
    currentGroups.forEach(g => g.files.forEach(f => fileSizeMap.set(f.path, f.size)));
    // Prune any selected paths no longer present
    for (const p of Array.from(selectedPaths)) {
      if (!fileSizeMap.has(p)) selectedPaths.delete(p);
    }
    renderStats(st);
    renderGroups();
    updateStickyBar();
    $("resultsSection").style.display = "block";
  }
}

function renderStats(st) {
  const s = st.stats;
  $("statsGrid").innerHTML = `
    <div class="stat-card"><div class="stat-label">Total Media Scanned</div><div class="stat-val">${s.total_files}</div><div class="stat-label">${s.photo_count} photos · ${s.video_count} videos</div></div>
    <div class="stat-card"><div class="stat-label">Duplicate Cases</div><div class="stat-val">${s.duplicate_groups}</div></div>
    <div class="stat-card"><div class="stat-label">Duplicate Files</div><div class="stat-val">${s.duplicate_files}</div></div>
    <div class="stat-card"><div class="stat-label">Reclaimable Space</div><div class="stat-val">${fmtBytes(s.reclaimable_bytes)}</div></div>
    <div class="stat-card"><div class="stat-label">Freed This Session</div><div class="stat-val" style="color:var(--success)">${fmtBytes(st.freed_bytes)}</div><div class="stat-label">${st.deleted_count} files deleted</div></div>
  `;
}

function getFilteredGroups() {
  return currentGroups.filter(g => {
    if (activeFilter === "photo") return g.media_type === "photo";
    if (activeFilter === "video") return g.media_type === "video";
    if (activeFilter === "exact") return g.match_type === "exact";
    if (activeFilter === "similar") return g.match_type === "similar";
    return true;
  });
}

function renderGroups() {
  const container = $("groupsContainer");
  const groups = getFilteredGroups();
  if (!groups.length) {
    container.innerHTML = `<div class="panel empty-state"><h3>No duplicate media found for this filter.</h3><p>Try switching filters or enabling "Exact + Visually Similar" mode.</p></div>`;
    return;
  }

  container.innerHTML = "";
  groups.forEach((g, idx) => {
    const card = document.createElement("div");
    card.className = "group-card";

    const header = document.createElement("div");
    header.className = "group-header";
    header.innerHTML = `
      <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
        <strong>Case #${idx + 1}</strong>
        <span class="badge ${g.match_type === 'exact' ? 'badge-exact' : 'badge-similar'}">${g.match_type}</span>
        <span class="badge badge-type">${g.media_type}</span>
        <span style="color:var(--muted); font-size:13px;">${g.files.length} files · Save ${fmtBytes(g.reclaimable_bytes)} · ${g.reason}</span>
      </div>
      <div style="display:flex; gap:8px;">
        <button class="btn-ghost btn-sm select-dups-btn">Select Duplicates (Keep 1st)</button>
      </div>
    `;
    header.querySelector(".select-dups-btn").addEventListener("click", () => {
      g.files.forEach((f, i) => {
        if (i === 0) selectedPaths.delete(f.path);
        else selectedPaths.add(f.path);
      });
      renderGroups();
      updateStickyBar();
    });
    card.appendChild(header);

    const grid = document.createElement("div");
    grid.className = "media-grid";

    g.files.forEach((f, fi) => {
      const isSel = selectedPaths.has(f.path);
      const item = document.createElement("div");
      item.className = `media-card ${isSel ? "selected" : (fi === 0 ? "original" : "")}`;

      const mediaUrl = `/api/media?path=${encodeURIComponent(f.path)}`;
      const thumbHtml = f.type === "video"
        ? `<video controls preload="metadata" src="${mediaUrl}"></video>`
        : `<img loading="lazy" src="${mediaUrl}" alt="${f.name}" />`;

      item.innerHTML = `
        <div class="media-thumb">
          ${fi === 0 ? '<span class="tag-original">Keep (Original)</span>' : ''}
          ${thumbHtml}
        </div>
        <div class="media-info">
          <div class="media-name">${escapeHtml(f.name)}</div>
          <div class="media-meta">Folder: ${escapeHtml(f.folder)}</div>
          <div class="media-meta">${fmtBytes(f.size)} · ${f.mtime_str}</div>
        </div>
        <div class="media-actions">
          <label class="checkbox-row" style="padding:0; font-size:13px;">
            <input type="checkbox" class="file-check" ${isSel ? "checked" : ""} />
            Select
          </label>
          <button class="btn-danger btn-sm single-del-btn">Delete</button>
        </div>
      `;

      if (f.type === "photo") {
        item.querySelector("img").addEventListener("click", () => {
          $("lightboxImg").src = mediaUrl;
          $("lightbox").classList.add("open");
        });
      }
      item.querySelector(".file-check").addEventListener("change", (e) => {
        if (e.target.checked) selectedPaths.add(f.path);
        else selectedPaths.delete(f.path);
        item.className = `media-card ${e.target.checked ? "selected" : (fi === 0 ? "original" : "")}`;
        updateStickyBar();
      });
      item.querySelector(".single-del-btn").addEventListener("click", () => {
        confirmAndDelete([f.path]);
      });

      grid.appendChild(item);
    });

    card.appendChild(grid);
    container.appendChild(card);
  });
}

function escapeHtml(s) {
  return s.replace(/[&<>"']/g, c => ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;" }[c]));
}

function updateStickyBar() {
  const count = selectedPaths.size;
  let bytes = 0;
  selectedPaths.forEach(p => { bytes += (fileSizeMap.get(p) || 0); });
  $("selectedCountText").textContent = `${count} file${count === 1 ? "" : "s"} selected`;
  $("selectedSizeText").textContent = `(${fmtBytes(bytes)})`;
  $("stickyBar").classList.toggle("visible", count > 0);
}

async function confirmAndDelete(paths) {
  if (!paths.length) return;
  const useTrash = $("trashCheck").checked;
  const action = useTrash ? "move to the Recycle Bin" : "PERMANENTLY delete";
  if (!confirm(`Are you sure you want to ${action} ${paths.length} file(s)?`)) return;

  const res = await fetch("/api/delete", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ paths, use_trash: useTrash }),
  });
  const data = await res.json();
  if (data.deleted && data.deleted.length) {
    data.deleted.forEach(p => selectedPaths.delete(p));
    showToast(`Deleted ${data.deleted.length} file(s), freed ${fmtBytes(data.freed_bytes)}`);
  }
  if (data.failed && data.failed.length) {
    showToast(`Failed to delete ${data.failed.length} file(s)`);
  }
  pollStatus();
}

$("deleteSelectedBtn").addEventListener("click", () => {
  confirmAndDelete(Array.from(selectedPaths));
});

$("autoSelectBtn").addEventListener("click", () => {
  getFilteredGroups().forEach(g => {
    g.files.forEach((f, i) => {
      if (i === 0) selectedPaths.delete(f.path);
      else selectedPaths.add(f.path);
    });
  });
  renderGroups();
  updateStickyBar();
});

$("clearSelectBtn").addEventListener("click", () => {
  selectedPaths.clear();
  renderGroups();
  updateStickyBar();
});

document.querySelectorAll(".pill").forEach(el => {
  el.addEventListener("click", () => {
    document.querySelectorAll(".pill").forEach(p => p.classList.remove("active"));
    el.classList.add("active");
    activeFilter = el.dataset.filter;
    renderGroups();
  });
});

$("lightbox").addEventListener("click", () => {
  $("lightbox").classList.remove("open");
  $("lightboxImg").src = "";
});

init();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description="Duplicate Photo & Video Finder (Web UI)")
    parser.add_argument("--dir", default=os.path.dirname(os.path.abspath(__file__)),
                        help="Default folder to scan (defaults to this script's folder)")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=5050, help="Port to listen on (default: 5050)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    app.config["DEFAULT_FOLDER"] = os.path.abspath(args.dir)
    url = f"http://{args.host}:{args.port}"
    print(f"Duplicate Photo & Video Finder running at {url}")
    print(f"Default folder: {app.config['DEFAULT_FOLDER']}")
    print("Press Ctrl+C to stop.")

    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
