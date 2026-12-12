import hashlib
import math
import os
import re
import shutil
import subprocess
import sys
import threading
from collections import deque, defaultdict
from datetime import datetime
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from typing import Any, Callable, Literal, Optional

try:
    from PIL import Image, ExifTags, ImageTk
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "Pillow"])
    from PIL import Image, ExifTags, ImageTk

try:
    import numpy as np
    import onnxruntime  # noqa: F401
    from insightface.app import FaceAnalysis

    FACE_RECOGNITION_AVAILABLE = True
except ImportError:
    np = None  # type: ignore[assignment]
    onnxruntime = None  # type: ignore[assignment]
    FaceAnalysis = None  # type: ignore[assignment]
    FACE_RECOGNITION_AVAILABLE = False

# Supported image extensions
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".tiff", ".tif", ".png", ".webp", ".heic"}
DEFAULT_FONT_FAMILY = "Arial"
SideLiteral = Literal["left", "right", "top", "bottom"]
DEFAULT_FACE_SIMILARITY_THRESHOLD = 0.45

INFO_TEXT_EN = (
    "Lismo Photo Organizer finds duplicate photos, searches for photos containing a "
    "specific person's face from a reference photo, and groups photos by the time and "
    "location when they were taken, copying them to separate folders according to "
    "user-specified thresholds of time and location differences.\n\n"
    "For example, photos taken at three different towns on three different days can be "
    "grouped by specifying the time threshold as 1 day and location threshold as "
    "5000 meters. Multiple photos taken at the same location around the same time can "
    "be found by specifying a very small threshold difference in both time and "
    "location (for example, time threshold difference = 0.00001 day and location "
    "threshold difference = 0.5 m).\n\n"
    "Contact: countrylife2nd@gmail.com"
)

INFO_TEXT_ZH = (
    "Lismo Photo Organizer 可查找重复照片和相似人脸照片，"
    "也可按用户设定的拍摄时间和位置差异阈值将照片分组复制到不同的文件夹中。"
    "例如，将时间阈值设为 1 天、位置阈值设为 5000 米，可将不同天数在三个不同城镇拍摄的照片区分开；"
    "将时间和位置阈值都设为很小的值（例如：时间阈值差 = 0.00001 天，位置阈值差 = 0.5 米），"
    "可找出同一地点、相近时间拍摄的多张照片。\n\n"
    "联系方式：countrylife2nd@gmail.com"
)

TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "app_title": "Lismo Photo Organizer",
        "header_title": "Find duplicates, similar faces & group photos",
        "lang_english": "English",
        "lang_chinese": "中文",
        "section_folders": "1. Select Folders",
        "source_folder": "Source Folder:",
        "dest_folder": "Destination Folder:",
        "browse": "Browse...",
        "browse_source_title": "Select Source Folder Containing Photos",
        "browse_dest_title": "Select Destination Folder for Organized Subfolders",
        "browse_person_title": "Select Reference Photo Containing Target Person's Face",
        "section_thresholds": "2. Grouping Thresholds",
        "max_days": "Max Time Difference (days):",
        "days_hint": "(e.g., 1 = 24 hours, 0.5 = 12 hours)",
        "max_meters": "Max Distance (meters):",
        "meters_hint": "(e.g., 500 = 500m radius)",
        "check_duplicates": "Check for Duplicates",
        "find_person": "Find face",
        "group_and_copy": "Group Photos",
        "info_btn": "Info",
        "info_title": "About Lismo Photo Organizer",
        "info_body": INFO_TEXT_EN,
        "exit_app": "Exit",
        "status_ready": "Ready. Select a source folder to begin.",
        "status_scanning": "Scanning source folder for photos...",
        "status_no_photos": "No photos found.",
        "status_inspecting": "Inspecting photo ({idx}/{total}): {name}",
        "status_checking_dups": "Checking for duplicate photos...",
        "status_waiting_dup_review": "Waiting for duplicate selection...",
        "status_dup_cancelled": "Duplicate check cancelled by user.",
        "status_dup_complete": "Duplicate check complete.",
        "status_loading_face_model": "Loading face recognition model...",
        "status_extracting_ref_face": "Extracting reference face from photo...",
        "status_searching_person": "Searching faces ({idx}/{total}): {name}",
        "status_person_search_complete": "Person search complete ({count} match(es)).",
        "status_preparing_preview": "Preparing group preview...",
        "status_copy_cancelled": "Copy cancelled by user.",
        "status_copying": "Copying ({copied}/{total})...",
        "status_done": "Done!",
        "msg_no_photos_title": "No Photos Found",
        "msg_no_photos_body": "No supported image files were found in the source folder.",
        "msg_dup_complete_title": "Duplicate Check Complete",
        "msg_no_dups_found": "No duplicate photos were found.",
        "msg_dup_deleted_summary": "Duplicate check finished.\n• Duplicate photos deleted: {count}",
        "msg_face_lib_missing_title": "Face Recognition Library Required",
        "msg_face_lib_missing_body": (
            "Face search requires 'insightface', 'onnxruntime', and 'numpy'.\n\n"
            "Install them in your Python environment with:\n"
            "pip install insightface onnxruntime numpy"
        ),
        "msg_no_ref_face_title": "No Face Detected in Reference Photo",
        "msg_no_ref_face_body": "Could not detect a clear face in the selected reference photo:\n{path}",
        "msg_no_person_matches_title": "No Matching Photos Found",
        "msg_no_person_matches_body": "No photos containing the target person's face were found in the source folder.",
        "msg_invalid_source_title": "Invalid Source",
        "msg_invalid_source_body": "Please select a valid source folder.",
        "msg_invalid_dest_title": "Invalid Destination",
        "msg_missing_dest_body": "Please specify a destination folder.",
        "msg_same_folder_body": "Destination folder must be different from the source folder.",
        "msg_invalid_input_title": "Invalid Input",
        "msg_invalid_input_body": "Please enter valid positive numbers for days and meters.",
        "msg_delete_failed_title": "Delete Failed",
        "msg_delete_failed_body": "Could not delete {name}:\n{err}",
        "msg_org_complete_title": "Organization Complete",
        "msg_org_complete_body": (
            "Successfully organized and copied {copied} photos into:\n{dst}\n\n"
            "• Location + Time folders created: {gps_count}\n"
            "• Time-only folders (missing GPS): {no_gps_count}"
        ),
        "msg_error_title": "Error",
        "msg_error_body": "An error occurred:\n{err}",
        # DuplicateReviewDialog
        "dup_dlg_title": "Review Duplicate Photos",
        "dup_dlg_header": "Found {count} Duplicate Set(s)",
        "dup_dlg_sub": "Select which copy to KEEP for each set. Unselected copies will be permanently deleted when confirmed.",
        "dup_set_label": "Duplicate Set #{idx} ({count} copies)",
        "keep_label": "Keep",
        "no_preview": "[No Preview]",
        "dup_item_info": "{filename}\nSize: {size}  |  Resolution: {w}x{h}  |  Time: {time}",
        "keep_all_btn": "Keep All (Skip Deletion)",
        "cancel_btn": "Cancel",
        "delete_unselected_btn": "Delete Unselected",
        "confirm_delete_title": "Confirm Deletion",
        "confirm_delete_body": "Permanently delete {count} unselected duplicate photo(s) from the source folder?",
        # PersonMatchesDialog
        "person_dlg_title": "Matching Photos Found",
        "person_dlg_header": "Found {count} Photo(s) Matching Target Person",
        "person_dlg_sub": "Reference: {ref_name}   |   Similarity threshold: {thresh:.2f}",
        "person_item_info": "{filename}\nSimilarity: {score:.2f}  |  Size: {size}  |  Resolution: {w}x{h}  |  Time: {time}",
        "view_photo_btn": "Preview Photo",
        "save_to_subfolder_btn": "Save to Subfolder...",
        "save_subfolder_prompt_title": "Save Matched Photos",
        "save_subfolder_prompt_body": "Enter a subfolder name inside the source folder:",
        "save_subfolder_done_title": "Photos Saved",
        "save_subfolder_done_body": "Copied {count} matching photo(s) to:\n{folder}",
        # GroupingPreviewDialog
        "prev_dlg_title": "Preview Photo Groups & Adjust Ranges",
        "prev_dlg_header": "Review Proposed Groups Before Copying",
        "adjust_thresholds_frame": "Adjust Grouping Thresholds",
        "prev_max_days": "Max Time (days):",
        "prev_max_meters": "Max Distance (meters):",
        "regroup_btn": "Re-Group",
        "col_name": "Group / Photo Filename",
        "col_count": "Photos",
        "col_time": "Time / Timestamp",
        "col_location": "Location (Lat, Lon)",
        "no_gps": "No GPS",
        "group_prefix": "Group",
        "nogps_group_prefix": "NoGPS_Group",
        "open_photo_btn": "Open Selected Photo",
        "cancel_copy_btn": "Cancel Copy",
        "confirm_copy_btn": "Confirm & Copy Photos",
        "prev_summary": (
            "Total Photos: {total}  |  GPS Groups: {gps}  |  "
            "No-GPS Groups: {no_gps}  |  (Select or double-click a photo to preview)"
        ),
        "invalid_thresholds_title": "Invalid Thresholds",
        "invalid_thresholds_body": "Please enter non-negative numbers for days and meters.",
        "select_photo_title": "Select a Photo",
        "select_photo_body": "Expand a group and select an individual photo file to open it.",
        # PhotoViewerDialog
        "viewer_title": "Photo Preview - {filename}",
        "viewer_info": "{filename}   |   {w}x{h}   |   {size}   |   {time}   |   Location: {loc}",
        "viewer_error": "Could not render inline preview:\n{err}\n\nUse 'Open in System Viewer' below.",
        "open_system_viewer": "Open in System Viewer",
        "close_btn": "Close",
        "file_not_found_title": "File Not Found",
        "file_not_found_body": "File no longer exists:\n{path}",
        "open_failed_title": "Open Failed",
        "open_failed_body": "Could not open photo:\n{err}",
    },
    "zh": {
        "app_title": "Lismo Photo Organizer",
        "header_title": "找重复照片，相似人脸照片 & 照片分组",
        "lang_english": "English",
        "lang_chinese": "中文",
        "section_folders": "1. 选择文件夹",
        "source_folder": "源文件夹：",
        "dest_folder": "目标文件夹：",
        "browse": "浏览...",
        "browse_source_title": "选择包含照片的源文件夹",
        "browse_dest_title": "选择存放整理后子文件夹的目标文件夹",
        "browse_person_title": "选择包含目标人物面孔的参考照片",
        "section_thresholds": "2. 分组阈值",
        "max_days": "最大时间差（天）：",
        "days_hint": "（例如：1 = 24 小时，0.5 = 12 小时）",
        "max_meters": "最大距离（米）：",
        "meters_hint": "（例如：500 = 500 米半径）",
        "check_duplicates": "查找重复照片",
        "find_person": "查找相似人脸",
        "group_and_copy": "照片分组",
        "info_btn": "说明",
        "info_title": "简介",
        "info_body": INFO_TEXT_ZH,
        "exit_app": "退出",
        "status_ready": "就绪，请选择源文件夹开始。",
        "status_scanning": "正在扫描源文件夹中的照片...",
        "status_no_photos": "未找到照片。",
        "status_inspecting": "正在检查照片 ({idx}/{total})：{name}",
        "status_checking_dups": "正在检查重复照片...",
        "status_waiting_dup_review": "等待确认重复照片...",
        "status_dup_cancelled": "已取消重复照片检查。",
        "status_dup_complete": "重复照片检查完成。",
        "status_loading_face_model": "正在加载人脸识别模型...",
        "status_extracting_ref_face": "正在提取参考照片中的人脸特征...",
        "status_searching_person": "正在比对人脸 ({idx}/{total})：{name}",
        "status_person_search_complete": "人物查找完成（匹配 {count} 张照片）。",
        "status_preparing_preview": "正在准备分组预览...",
        "status_copy_cancelled": "已取消复制照片。",
        "status_copying": "正在复制 ({copied}/{total})...",
        "status_done": "完成！",
        "msg_no_photos_title": "未找到照片",
        "msg_no_photos_body": "源文件夹中未找到支持的图片文件。",
        "msg_dup_complete_title": "重复照片检查完成",
        "msg_no_dups_found": "未发现重复照片。",
        "msg_dup_deleted_summary": "重复照片检查已完成。\n• 已删除重复照片数量：{count}",
        "msg_face_lib_missing_title": "需要安装人脸识别库",
        "msg_face_lib_missing_body": (
            "查找人物功能需要安装 'insightface'、'onnxruntime' 和 'numpy'。\n\n"
            "请在当前 Python 环境中运行以下命令安装：\n"
            "pip install insightface onnxruntime numpy"
        ),
        "msg_no_ref_face_title": "参考照片中未检测到人脸",
        "msg_no_ref_face_body": "无法在所选参考照片中检测到清晰的人脸：\n{path}",
        "msg_no_person_matches_title": "未找到匹配照片",
        "msg_no_person_matches_body": "源文件夹及子文件夹中未找到包含该人物面孔的照片。",
        "msg_invalid_source_title": "源文件夹无效",
        "msg_invalid_source_body": "请选择有效的源文件夹。",
        "msg_invalid_dest_title": "目标文件夹无效",
        "msg_missing_dest_body": "请指定目标文件夹。",
        "msg_same_folder_body": "目标文件夹不能与源文件夹相同。",
        "msg_invalid_input_title": "输入无效",
        "msg_invalid_input_body": "请输入有效的非负数作为天数和米数。",
        "msg_delete_failed_title": "删除失败",
        "msg_delete_failed_body": "无法删除 {name}：\n{err}",
        "msg_org_complete_title": "整理完成",
        "msg_org_complete_body": (
            "已成功整理并复制 {copied} 张照片至：\n{dst}\n\n"
            "• 已创建位置+时间文件夹：{gps_count}\n"
            "• 已创建仅时间文件夹（无 GPS）：{no_gps_count}"
        ),
        "msg_error_title": "错误",
        "msg_error_body": "发生错误：\n{err}",
        # DuplicateReviewDialog
        "dup_dlg_title": "审核重复照片",
        "dup_dlg_header": "发现 {count} 组重复照片",
        "dup_dlg_sub": "为每组选择要保留的照片。确认后将永久删除未选中的副本。",
        "dup_set_label": "重复组 #{idx}（共 {count} 张）",
        "keep_label": "保留",
        "no_preview": "[无预览]",
        "dup_item_info": "{filename}\n大小：{size}  |  分辨率：{w}x{h}  |  时间：{time}",
        "keep_all_btn": "全部保留（跳过删除）",
        "cancel_btn": "取消",
        "delete_unselected_btn": "删除未选中项",
        "confirm_delete_title": "确认删除",
        "confirm_delete_body": "确定要从源文件夹中永久删除 {count} 张未选中的重复照片吗？",
        # PersonMatchesDialog
        "person_dlg_title": "匹配到的照片",
        "person_dlg_header": "找到 {count} 张包含目标人物的照片",
        "person_dlg_sub": "参考照片：{ref_name}   |   相似度阈值：{thresh:.2f}",
        "person_item_info": "{filename}\n相似度：{score:.2f}  |  大小：{size}  |  分辨率：{w}x{h}  |  时间：{time}",
        "view_photo_btn": "预览照片",
        "save_to_subfolder_btn": "保存到子文件夹...",
        "save_subfolder_prompt_title": "保存匹配照片",
        "save_subfolder_prompt_body": "请输入源文件夹内的子文件夹名称：",
        "save_subfolder_done_title": "保存完成",
        "save_subfolder_done_body": "已将 {count} 张匹配照片复制到：\n{folder}",
        # GroupingPreviewDialog
        "prev_dlg_title": "预览照片分组与调整范围",
        "prev_dlg_header": "复制前预览建议分组",
        "adjust_thresholds_frame": "调整分组阈值",
        "prev_max_days": "最大时间（天）：",
        "prev_max_meters": "最大距离（米）：",
        "regroup_btn": "重新分组",
        "col_name": "分组 / 照片文件名",
        "col_count": "照片数",
        "col_time": "时间范围 / 时间戳",
        "col_location": "位置（纬度, 经度）",
        "no_gps": "无 GPS",
        "group_prefix": "分组",
        "nogps_group_prefix": "无GPS分组",
        "open_photo_btn": "打开选中照片",
        "cancel_copy_btn": "取消复制",
        "confirm_copy_btn": "确认并复制照片",
        "prev_summary": (
            "照片总数：{total}  |  GPS 分组：{gps}  |  "
            "无 GPS 分组：{no_gps}  |  （选中或双击照片可预览）"
        ),
        "invalid_thresholds_title": "阈值无效",
        "invalid_thresholds_body": "请输入非负数作为天数和米数。",
        "select_photo_title": "请选择照片",
        "select_photo_body": "请展开分组并选择单个照片文件后再打开。",
        # PhotoViewerDialog
        "viewer_title": "照片预览 - {filename}",
        "viewer_info": "{filename}   |   {w}x{h}   |   {size}   |   {time}   |   位置：{loc}",
        "viewer_error": "无法显示内置预览：\n{err}\n\n请点击下方“使用系统查看器打开”。",
        "open_system_viewer": "使用系统查看器打开",
        "close_btn": "关闭",
        "file_not_found_title": "文件不存在",
        "file_not_found_body": "文件已不存在：\n{path}",
        "open_failed_title": "打开失败",
        "open_failed_body": "无法打开照片：\n{err}",
    },
}


def get_debug_log_path() -> str:
    """Return path to lismo_debug.log next to the frozen .exe or current directory."""
    if getattr(sys, "frozen", False):
        base_dir = os.path.dirname(os.path.abspath(sys.executable))
    else:
        base_dir = os.path.abspath(os.getcwd())
    return os.path.join(base_dir, "lismo_debug.log")


def write_debug_log(message: str) -> None:
    """Append a timestamped debug line immediately for troubleshooting frozen builds."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    line = f"[{ts}] {message}\n"
    try:
        with open(get_debug_log_path(), "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
    except OSError:
        pass


def tr(lang: str, key: str, **kwargs: Any) -> str:
    """Return translated string for the given language code and key."""
    lang_map = TRANSLATIONS.get(lang, TRANSLATIONS["en"])
    template = lang_map.get(key, TRANSLATIONS["en"].get(key, key))
    if kwargs:
        return template.format(**kwargs)
    return template


def to_int(value: Any, default: int = 0) -> int:
    """Safely convert numeric/string values to int for static type checkers."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return default
    return default


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate the great-circle distance between two points on Earth in meters."""
    earth_radius_m = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(delta_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return earth_radius_m * c


def dms_to_decimal(dms: Any, ref: str) -> float:
    """Convert EXIF GPS degrees, minutes, seconds tuple to decimal degrees."""
    degrees = float(dms[0])
    minutes = float(dms[1])
    seconds = float(dms[2])
    decimal = degrees + (minutes / 60.0) + (seconds / 3600.0)
    if ref in ("S", "W"):
        decimal = -decimal
    return decimal


def compute_file_sha256(filepath: str) -> str:
    """Compute SHA-256 hash of a file's raw bytes."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_perceptual_hash(filepath: str, size: int = 16) -> Optional[str]:
    """
    Compute an average-brightness perceptual hash on a small grayscale grid
    to catch re-encoded or slightly resized duplicate images.
    """
    try:
        with Image.open(filepath) as img:
            gray = img.convert("L").resize((size, size), Image.Resampling.LANCZOS)
            pixels = list(gray.getdata())
            if not pixels:
                return None
            avg = sum(float(p) for p in pixels) / float(len(pixels))
            bits = "".join("1" if float(p) >= avg else "0" for p in pixels)
            return f"{int(bits, 2):0{size * size // 4}x}"
    except (OSError, ValueError):
        return None


def inspect_photo(filepath: str, compute_hashes: bool = True) -> dict[str, Any]:
    """
    Extract creation datetime, (latitude, longitude), dimensions, file size,
    and (optionally) hashes from an image. Falls back to file mtime if EXIF date is missing.
    """
    photo_time: Optional[datetime] = None
    coords: Optional[tuple[float, float]] = None
    dimensions: tuple[int, int] = (0, 0)

    try:
        with Image.open(filepath) as img:
            dimensions = (int(img.size[0]), int(img.size[1]))
            exif_data = img.getexif()
            if exif_data:
                # 1. Extract Timestamp (36867: DateTimeOriginal, 36868: DateTimeDigitized, 306: DateTime)
                for tag_id in (36867, 36868, 306):
                    date_val = exif_data.get(tag_id)
                    if date_val:
                        try:
                            photo_time = datetime.strptime(str(date_val).strip(), "%Y:%m:%d %H:%M:%S")
                            break
                        except ValueError:
                            pass

                # 2. Extract GPS Info (IFD 34853)
                gps_ifd = exif_data.get_ifd(34853)
                if isinstance(gps_ifd, dict):
                    gps_data = {
                        ExifTags.GPSTAGS.get(key, key): val
                        for key, val in gps_ifd.items()
                    }
                    if all(
                        k in gps_data
                        for k in ("GPSLatitude", "GPSLatitudeRef", "GPSLongitude", "GPSLongitudeRef")
                    ):
                        lat = dms_to_decimal(gps_data["GPSLatitude"], str(gps_data["GPSLatitudeRef"]))
                        lon = dms_to_decimal(gps_data["GPSLongitude"], str(gps_data["GPSLongitudeRef"]))
                        coords = (lat, lon)
    except (OSError, ValueError):
        pass

    if photo_time is None:
        mtime = os.path.getmtime(filepath)
        photo_time = datetime.fromtimestamp(mtime)

    file_size = os.path.getsize(filepath)
    sha256 = compute_file_sha256(filepath) if compute_hashes else None
    phash = compute_perceptual_hash(filepath) if compute_hashes else None

    return {
        "path": filepath,
        "filename": os.path.basename(filepath),
        "time": photo_time,
        "coords": coords,
        "dimensions": dimensions,
        "size": file_size,
        "sha256": sha256,
        "phash": phash,
    }


def _collect_duplicate_sets(
    buckets: dict[str, list[dict[str, Any]]],
    visited_paths: set[str],
    output_groups: list[list[dict[str, Any]]],
) -> None:
    """Append unvisited multi-photo buckets as duplicate groups and record their paths."""
    for group in buckets.values():
        filtered = [item for item in group if str(item["path"]) not in visited_paths]
        if len(filtered) > 1:
            output_groups.append(filtered)
            for item in filtered:
                visited_paths.add(str(item["path"]))


def find_duplicate_groups(photos: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """
    Group photos that are exact byte duplicates or share a perceptual hash.
    Returns a list of lists, where each inner list contains 2+ duplicate photo dicts.
    """
    visited_paths: set[str] = set()
    duplicate_groups: list[list[dict[str, Any]]] = []

    by_sha: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in photos:
        sha_val = p.get("sha256")
        if isinstance(sha_val, str) and sha_val:
            by_sha[sha_val].append(p)
    _collect_duplicate_sets(by_sha, visited_paths, duplicate_groups)

    by_phash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in photos:
        p_hash = p.get("phash")
        if isinstance(p_hash, str) and p_hash:
            by_phash[p_hash].append(p)
    _collect_duplicate_sets(by_phash, visited_paths, duplicate_groups)

    return duplicate_groups


def format_file_size(num_bytes: int) -> str:
    """Format byte size into a human-readable string."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


def score_duplicate_candidate(item: dict[str, Any]) -> tuple[int, int]:
    """Score a photo candidate by pixel area and file size so the highest-quality copy wins."""
    dims = item.get("dimensions")
    width = to_int(dims[0]) if isinstance(dims, (tuple, list)) and len(dims) >= 1 else 0
    height = to_int(dims[1]) if isinstance(dims, (tuple, list)) and len(dims) >= 2 else 0
    area = width * height
    size = to_int(item.get("size"))
    return area, size


def add_dialog_button(
    parent: tk.Misc,
    text: str,
    command: Callable[[], None],
    side: SideLiteral = "right",
    padx: Any = 6,
    bg: Optional[str] = None,
    fg: Optional[str] = None,
    bold: bool = False,
) -> tk.Button:
    """Create and pack a standard dialog action button."""
    kwargs: dict[str, Any] = {
        "text": text,
        "command": command,
        "padx": 12,
        "pady": 6,
    }
    if bg is not None:
        kwargs["bg"] = bg
    if fg is not None:
        kwargs["fg"] = fg
    if bold:
        kwargs["font"] = (DEFAULT_FONT_FAMILY, 9, "bold")
    btn = tk.Button(parent, **kwargs)
    btn.pack(side=side, padx=padx)
    return btn


def _format_cluster_time_label(cluster: list[dict[str, Any]]) -> str:
    start_str = cluster[0]["time"].strftime("%Y-%m-%d %H:%M")
    end_str = cluster[-1]["time"].strftime("%Y-%m-%d %H:%M")
    return start_str if start_str == end_str else f"{start_str} -> {end_str}"


def cluster_photos_by_threshold(
    items: list[dict[str, Any]],
    max_seconds: float,
    max_meters: float,
    check_location: bool = True,
) -> list[list[dict[str, Any]]]:
    """Group photos where connected pairs are within max_seconds and (optionally) max_meters."""
    n = len(items)
    visited = [False] * n
    clusters: list[list[dict[str, Any]]] = []

    for i in range(n):
        if not visited[i]:
            visited[i] = True
            cluster: list[dict[str, Any]] = []
            queue: deque[int] = deque([i])

            while queue:
                curr = queue.popleft()
                cluster.append(items[curr])

                for nxt in range(n):
                    if not visited[nxt]:
                        curr_time: datetime = items[curr]["time"]
                        nxt_time: datetime = items[nxt]["time"]
                        time_diff = abs((curr_time - nxt_time).total_seconds())
                        if time_diff <= max_seconds:
                            if not check_location:
                                visited[nxt] = True
                                queue.append(nxt)
                            else:
                                curr_coords = items[curr]["coords"]
                                nxt_coords = items[nxt]["coords"]
                                if curr_coords is not None and nxt_coords is not None:
                                    dist = haversine_distance(
                                        curr_coords[0],
                                        curr_coords[1],
                                        nxt_coords[0],
                                        nxt_coords[1],
                                    )
                                    if dist <= max_meters:
                                        visited[nxt] = True
                                        queue.append(nxt)
            clusters.append(cluster)
    return clusters


def load_image_bgr(filepath: str) -> Optional[Any]:
    """Load an image via Pillow and convert it to a BGR NumPy array for InsightFace."""
    if np is None:
        return None
    try:
        with Image.open(filepath) as img:
            rgb = img.convert("RGB")
            arr = np.asarray(rgb, dtype=np.uint8)
            return arr[:, :, ::-1].copy()
    except (OSError, ValueError):
        return None


def extract_reference_face_embedding(face_app: Any, filepath: str) -> Optional[Any]:
    """Extract a normalized face embedding from a reference image (picks largest face if multiple)."""
    write_debug_log(f"extract_reference_face_embedding start: {filepath}")
    if np is None or face_app is None:
        write_debug_log("np or face_app is None")
        return None
    bgr = load_image_bgr(filepath)
    write_debug_log(f"load_image_bgr returned shape={None if bgr is None else bgr.shape}")
    if bgr is None:
        return None
    write_debug_log("Calling face_app.get(bgr)...")
    faces = face_app.get(bgr)
    write_debug_log(f"face_app.get(bgr) returned {len(faces) if faces is not None else 0} face(s)")
    if not faces:
        return None

    def _box_area(face: Any) -> float:
        bbox = getattr(face, "bbox", None)
        if bbox is None or len(bbox) < 4:
            return 0.0
        return max(0.0, float(bbox[2] - bbox[0])) * max(0.0, float(bbox[3] - bbox[1]))

    best_face = max(faces, key=_box_area)
    emb = getattr(best_face, "normed_embedding", None)
    if emb is None:
        raw_emb = getattr(best_face, "embedding", None)
        if raw_emb is None:
            return None
        vec = np.asarray(raw_emb, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            return None
        return vec / norm
    return np.asarray(emb, dtype=np.float32)


def best_face_similarity(face_app: Any, filepath: str, target_embedding: Any) -> Optional[float]:
    """Return the highest cosine similarity among all faces detected in filepath, or None if no face."""
    if np is None or face_app is None or target_embedding is None:
        return None
    bgr = load_image_bgr(filepath)
    if bgr is None:
        return None
    faces = face_app.get(bgr)
    if not faces:
        return None

    best_sim: Optional[float] = None
    for face in faces:
        emb = getattr(face, "normed_embedding", None)
        if emb is None:
            raw_emb = getattr(face, "embedding", None)
            if raw_emb is None:
                continue
            vec = np.asarray(raw_emb, dtype=np.float32)
            norm = float(np.linalg.norm(vec))
            if norm == 0.0:
                continue
            vec = vec / norm
        else:
            vec = np.asarray(emb, dtype=np.float32)

        sim = float(np.dot(target_embedding, vec))
        if best_sim is None or sim > best_sim:
            best_sim = sim
    return best_sim


def sanitize_folder_name(name: str) -> str:
    """Sanitize a user-entered subfolder name for safe Windows/POSIX filesystem creation."""
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", name.strip())
    cleaned = cleaned.strip(" .")
    return cleaned


def unique_copy_dest(target_dir: str, filename: str) -> str:
    """Return a non-colliding destination path inside target_dir for filename."""
    candidate = os.path.join(target_dir, filename)
    if not os.path.exists(candidate):
        return candidate
    stem, ext = os.path.splitext(filename)
    counter = 1
    while True:
        alt = os.path.join(target_dir, f"{stem}_{counter}{ext}")
        if not os.path.exists(alt):
            return alt
        counter += 1


class InfoDialog(tk.Toplevel):
    """Modal popup window displaying information about Lismo Photo Organizer."""

    def __init__(self, parent: tk.Tk, lang: str = "en"):
        super().__init__(parent)
        self.lang = lang
        self.title(tr(self.lang, "info_title"))
        self.geometry("500x320")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()
        self._build_ui()

    def _build_ui(self) -> None:
        header = tk.Label(
            self,
            text=tr(self.lang, "info_title"),
            font=(DEFAULT_FONT_FAMILY, 12, "bold"),
        )
        header.pack(pady=(14, 8))

        body = tk.Label(
            self,
            text=tr(self.lang, "info_body"),
            justify="left",
            anchor="nw",
            wraplength=460,
            font=(DEFAULT_FONT_FAMILY, 9),
        )
        body.pack(fill="both", expand=True, padx=20, pady=4)

        btn_bar = tk.Frame(self)
        btn_bar.pack(fill="x", padx=20, pady=(6, 14))
        add_dialog_button(btn_bar, tr(self.lang, "close_btn"), self.destroy, side="right", padx=0)


class PhotoViewerDialog(tk.Toplevel):
    """Lightweight modal viewer for inspecting an individual photo from the preview tree."""

    def __init__(self, parent: tk.Misc, photo: dict[str, Any], lang: str = "en"):
        super().__init__(parent)
        self.photo = photo
        self.lang = lang
        self.title(tr(self.lang, "viewer_title", filename=photo["filename"]))
        self.geometry("760x620")
        self.transient(parent)
        self._photo_image: Any = None
        self._build_ui()

    def _build_ui(self) -> None:
        dims = self.photo.get("dimensions")
        w = to_int(dims[0]) if isinstance(dims, (tuple, list)) and len(dims) >= 1 else 0
        h = to_int(dims[1]) if isinstance(dims, (tuple, list)) and len(dims) >= 2 else 0
        size_str = format_file_size(to_int(self.photo.get("size")))
        time_str = self.photo["time"].strftime("%Y-%m-%d %H:%M:%S")
        coords = self.photo.get("coords")
        loc_str = f"{coords[0]:.5f}, {coords[1]:.5f}" if coords is not None else tr(self.lang, "no_gps")

        info_text = tr(
            self.lang,
            "viewer_info",
            filename=self.photo["filename"],
            w=w,
            h=h,
            size=size_str,
            time=time_str,
            loc=loc_str,
        )
        tk.Label(self, text=info_text, font=(DEFAULT_FONT_FAMILY, 9, "bold"), wraplength=730).pack(
            pady=(10, 6), padx=12
        )

        img_frame = tk.Frame(self, bg="#1E1E1E")
        img_frame.pack(fill="both", expand=True, padx=12, pady=4)

        filepath = str(self.photo["path"])
        try:
            with Image.open(filepath) as img:
                img_copy = img.copy()
                img_copy.thumbnail((720, 480), Image.Resampling.LANCZOS)
                if img_copy.mode not in ("RGB", "RGBA"):
                    img_copy = img_copy.convert("RGB")
                self._photo_image = ImageTk.PhotoImage(img_copy)
                tk.Label(img_frame, image=self._photo_image, bg="#1E1E1E").pack(expand=True)
        except (OSError, ValueError) as e:
            tk.Label(
                img_frame,
                text=tr(self.lang, "viewer_error", err=e),
                fg="white",
                bg="#1E1E1E",
            ).pack(expand=True)

        btn_bar = tk.Frame(self)
        btn_bar.pack(fill="x", padx=12, pady=10)

        add_dialog_button(btn_bar, tr(self.lang, "close_btn"), self.destroy, side="right", padx=0)
        add_dialog_button(
            btn_bar,
            tr(self.lang, "open_system_viewer"),
            self._open_external,
            side="left",
            padx=0,
            bg="#0078D7",
            fg="white",
            bold=True,
        )

    def _open_external(self) -> None:
        filepath = str(self.photo["path"])
        if not os.path.exists(filepath):
            messagebox.showwarning(
                tr(self.lang, "file_not_found_title"),
                tr(self.lang, "file_not_found_body", path=filepath),
                parent=self,
            )
            return
        try:
            if sys.platform == "win32":
                os.startfile(filepath)  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", filepath])
            else:
                subprocess.Popen(["xdg-open", filepath])
        except OSError as e:
            messagebox.showerror(
                tr(self.lang, "open_failed_title"),
                tr(self.lang, "open_failed_body", err=e),
                parent=self,
            )


class PersonMatchesDialog(tk.Toplevel):
    """Modal dialog displaying photos matching a reference person's face."""

    def __init__(
        self,
        parent: tk.Tk,
        matches: list[dict[str, Any]],
        ref_photo_path: str,
        threshold: float,
        lang: str = "en",
        source_dir: str = "",
    ):
        super().__init__(parent)
        self.lang = lang
        self.matches = matches
        self.ref_photo_path = ref_photo_path
        self.threshold = threshold
        self.source_dir = source_dir
        self._thumbnails: list[Any] = []

        self.title(tr(self.lang, "person_dlg_title"))
        self.geometry("820x560")
        self.transient(parent)
        self.grab_set()
        self._build_ui()

    def _make_thumbnail(self, filepath: str, max_w: int = 110, max_h: int = 110) -> Any:
        try:
            with Image.open(filepath) as img:
                img_copy = img.copy()
                img_copy.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
                if img_copy.mode not in ("RGB", "RGBA"):
                    img_copy = img_copy.convert("RGB")
                photo_img = ImageTk.PhotoImage(img_copy)
                self._thumbnails.append(photo_img)
                return photo_img
        except (OSError, ValueError):
            return None

    def _format_display_name(self, item: dict[str, Any]) -> str:
        item_path = str(item["path"])
        if self.source_dir:
            try:
                return os.path.relpath(item_path, self.source_dir)
            except ValueError:
                pass
        return str(item["filename"])

    def _save_to_subfolder(self) -> None:
        if not self.source_dir or not self.matches:
            return

        ref_stem = os.path.splitext(os.path.basename(self.ref_photo_path))[0]
        default_name = sanitize_folder_name(f"Matched_{ref_stem}") or "Matched_Person"

        entered = simpledialog.askstring(
            tr(self.lang, "save_subfolder_prompt_title"),
            tr(self.lang, "save_subfolder_prompt_body"),
            initialvalue=default_name,
            parent=self,
        )
        if entered is None:
            return

        folder_name = sanitize_folder_name(entered)
        if not folder_name:
            return

        target_dir = os.path.join(self.source_dir, folder_name)
        os.makedirs(target_dir, exist_ok=True)

        copied_count = 0
        for item in self.matches:
            src_path = str(item["path"])
            if os.path.exists(src_path) and os.path.dirname(os.path.abspath(src_path)) != os.path.abspath(target_dir):
                dest_path = unique_copy_dest(target_dir, str(item["filename"]))
                shutil.copy2(src_path, dest_path)
                copied_count += 1

        messagebox.showinfo(
            tr(self.lang, "save_subfolder_done_title"),
            tr(self.lang, "save_subfolder_done_body", count=copied_count, folder=target_dir),
            parent=self,
        )

    def _build_ui(self) -> None:
        header = tk.Label(
            self,
            text=tr(self.lang, "person_dlg_header", count=len(self.matches)),
            font=(DEFAULT_FONT_FAMILY, 13, "bold"),
        )
        header.pack(pady=(12, 4))

        sub = tk.Label(
            self,
            text=tr(
                self.lang,
                "person_dlg_sub",
                ref_name=os.path.basename(self.ref_photo_path),
                thresh=self.threshold,
            ),
            fg="white",
        )
        sub.pack(pady=(0, 8))

        container = tk.Frame(self)
        container.pack(fill="both", expand=True, padx=14, pady=4)

        canvas = tk.Canvas(container, highlightthickness=0)
        scrollbar = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
        scroll_frame = tk.Frame(canvas)

        scroll_frame.bind(
            "<Configure>",
            lambda _e, c=canvas: c.configure(scrollregion=c.bbox("all")),
        )
        canvas.create_window((0, 0), window=scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        for item in self.matches:
            row = tk.Frame(scroll_frame, relief="groove", bd=1, padx=8, pady=6)
            row.pack(fill="x", padx=4, pady=5)

            thumb = self._make_thumbnail(str(item["path"]))
            if thumb is not None:
                tk.Label(row, image=thumb).pack(side="left", padx=(0, 10))
            else:
                tk.Label(row, text=tr(self.lang, "no_preview"), width=12, relief="groove").pack(
                    side="left", padx=(0, 10)
                )

            dims = item.get("dimensions")
            w = to_int(dims[0]) if isinstance(dims, (tuple, list)) and len(dims) >= 1 else 0
            h = to_int(dims[1]) if isinstance(dims, (tuple, list)) and len(dims) >= 2 else 0
            size_str = format_file_size(to_int(item.get("size")))
            time_str = item["time"].strftime("%Y-%m-%d %H:%M:%S")
            score = float(item.get("similarity", 0.0))
            display_name = self._format_display_name(item)

            info_text = tr(
                self.lang,
                "person_item_info",
                filename=display_name,
                score=score,
                size=size_str,
                w=w,
                h=h,
                time=time_str,
            )
            tk.Label(row, text=info_text, justify="left", anchor="w").pack(side="left", fill="x", expand=True)

            tk.Button(
                row,
                text=tr(self.lang, "view_photo_btn"),
                command=lambda p=item: PhotoViewerDialog(self, p, lang=self.lang),
                padx=10,
                pady=4,
            ).pack(side="right", padx=(8, 0))

        btn_bar = tk.Frame(self)
        btn_bar.pack(fill="x", padx=14, pady=12)

        if self.source_dir:
            add_dialog_button(
                btn_bar,
                tr(self.lang, "save_to_subfolder_btn"),
                self._save_to_subfolder,
                side="left",
                padx=0,
                bg="#2E7D32",
                fg="white",
                bold=True,
            )

        add_dialog_button(btn_bar, tr(self.lang, "close_btn"), self.destroy, side="right", padx=0)


class DuplicateReviewDialog(tk.Toplevel):
    """
    Modal dialog showing duplicate photo sets and letting the user choose
    which copy to keep before deleting unselected duplicates.
    """

    def __init__(
        self,
        parent: tk.Tk,
        duplicate_groups: list[list[dict[str, Any]]],
        lang: str = "en",
        source_dir: str = "",
    ):
        super().__init__(parent)
        self.lang = lang
        self.source_dir = source_dir
        self.title(tr(self.lang, "dup_dlg_title"))
        self.geometry("820x560")
        self.transient(parent)
        self.grab_set()

        self.duplicate_groups = duplicate_groups
        self.paths_to_delete: list[str] = []
        self.confirmed = False
        self._thumbnails: list[Any] = []
        self.keep_vars: list[tk.IntVar] = []

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_cancel)

    def _make_thumbnail(self, filepath: str, max_w: int = 110, max_h: int = 110) -> Any:
        try:
            with Image.open(filepath) as img:
                img_copy = img.copy()
                img_copy.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
                if img_copy.mode not in ("RGB", "RGBA"):
                    img_copy = img_copy.convert("RGB")
                photo_img = ImageTk.PhotoImage(img_copy)
                self._thumbnails.append(photo_img)
                return photo_img
        except (OSError, ValueError):
            return None

    def _format_display_name(self, item: dict[str, Any]) -> str:
        item_path = str(item["path"])
        if self.source_dir:
            try:
                return os.path.relpath(item_path, self.source_dir)
            except ValueError:
                pass
        return str(item["filename"])

    def _build_ui(self) -> None:
        header = tk.Label(
            self,
            text=tr(self.lang, "dup_dlg_header", count=len(self.duplicate_groups)),
            font=(DEFAULT_FONT_FAMILY, 13, "bold"),
        )
        header.pack(pady=(12, 4))

        sub = tk.Label(
            self,
            text=tr(self.lang, "dup_dlg_sub"),
            fg="#444444",
        )
        sub.pack(pady=(0, 8))

        container = tk.Frame(self)
        container.pack(fill="both", expand=True, padx=14, pady=4)

        canvas = tk.Canvas(container, highlightthickness=0)
        scrollbar = ttk.Scrollbar(container, orient="vertical", command=canvas.yview)
        scroll_frame = tk.Frame(canvas)

        scroll_frame.bind(
            "<Configure>",
            lambda _e, c=canvas: c.configure(scrollregion=c.bbox("all")),
        )
        canvas.create_window((0, 0), window=scroll_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        for g_idx, group in enumerate(self.duplicate_groups, start=1):
            best_idx = max(range(len(group)), key=lambda i: score_duplicate_candidate(group[i]))
            var = tk.IntVar(value=best_idx)
            self.keep_vars.append(var)

            lf = tk.LabelFrame(
                scroll_frame,
                text=tr(self.lang, "dup_set_label", idx=g_idx, count=len(group)),
                font=(DEFAULT_FONT_FAMILY, 10, "bold"),
                padx=10,
                pady=8,
            )
            lf.pack(fill="x", padx=4, pady=6)

            for p_idx, item in enumerate(group):
                row = tk.Frame(lf)
                row.pack(fill="x", pady=4)

                rb = tk.Radiobutton(
                    row,
                    text=tr(self.lang, "keep_label"),
                    variable=var,
                    value=p_idx,
                    font=(DEFAULT_FONT_FAMILY, 9, "bold"),
                )
                rb.pack(side="left", padx=(0, 8))

                thumb = self._make_thumbnail(str(item["path"]))
                if thumb is not None:
                    img_lbl = tk.Label(row, image=thumb)
                    img_lbl.pack(side="left", padx=(0, 10))
                else:
                    no_prev = tk.Label(row, text=tr(self.lang, "no_preview"), width=12, relief="groove")
                    no_prev.pack(side="left", padx=(0, 10))

                dims = item.get("dimensions")
                w = to_int(dims[0]) if isinstance(dims, (tuple, list)) and len(dims) >= 1 else 0
                h = to_int(dims[1]) if isinstance(dims, (tuple, list)) and len(dims) >= 2 else 0
                size_str = format_file_size(to_int(item.get("size")))
                time_str = item["time"].strftime("%Y-%m-%d %H:%M:%S")
                display_name = self._format_display_name(item)

                info_text = tr(
                    self.lang,
                    "dup_item_info",
                    filename=display_name,
                    size=size_str,
                    w=w,
                    h=h,
                    time=time_str,
                )
                info_lbl = tk.Label(row, text=info_text, justify="left", anchor="w")
                info_lbl.pack(side="left", fill="x", expand=True)

        btn_bar = tk.Frame(self)
        btn_bar.pack(fill="x", padx=14, pady=12)

        add_dialog_button(btn_bar, tr(self.lang, "keep_all_btn"), self._keep_all_and_continue, side="left", padx=0)
        add_dialog_button(btn_bar, tr(self.lang, "cancel_btn"), self._on_cancel, side="right", padx=(8, 0))
        add_dialog_button(
            btn_bar,
            tr(self.lang, "delete_unselected_btn"),
            self._delete_unselected_and_continue,
            side="right",
            padx=0,
            bg="#C62828",
            fg="white",
            bold=True,
        )

    def _keep_all_and_continue(self) -> None:
        self.paths_to_delete = []
        self.confirmed = True
        self.destroy()

    def _delete_unselected_and_continue(self) -> None:
        to_delete: list[str] = []
        for group, var in zip(self.duplicate_groups, self.keep_vars):
            keep_i = var.get()
            for idx, item in enumerate(group):
                if idx != keep_i:
                    to_delete.append(str(item["path"]))

        if to_delete:
            confirm = messagebox.askyesno(
                tr(self.lang, "confirm_delete_title"),
                tr(self.lang, "confirm_delete_body", count=len(to_delete)),
                parent=self,
            )
            if not confirm:
                return

        self.paths_to_delete = to_delete
        self.confirmed = True
        self.destroy()

    def _on_cancel(self) -> None:
        self.confirmed = False
        self.paths_to_delete = []
        self.destroy()


class GroupingPreviewDialog(tk.Toplevel):
    """
    Modal dialog showing proposed groups before copying files.
    Allows the user to adjust max_days and max_meters, re-cluster,
    and open individual photos in a group before confirming the copy.
    """

    def __init__(
        self,
        parent: tk.Tk,
        photos: list[dict[str, Any]],
        initial_days: float,
        initial_meters: float,
        cluster_fn: Callable[[list[dict[str, Any]], float, float, bool], list[list[dict[str, Any]]]],
        lang: str = "en",
    ):
        super().__init__(parent)
        self.lang = lang
        self.title(tr(self.lang, "prev_dlg_title"))
        self.geometry("840x600")
        self.transient(parent)
        self.grab_set()

        self.photos = photos
        self.cluster_fn = cluster_fn
        self.days_var = tk.StringVar(value=str(initial_days))
        self.meters_var = tk.StringVar(value=str(initial_meters))

        self.confirmed = False
        self.final_days = initial_days
        self.final_meters = initial_meters
        self.gps_clusters: list[list[dict[str, Any]]] = []
        self.no_gps_clusters: list[list[dict[str, Any]]] = []
        self._tree_photo_map: dict[str, dict[str, Any]] = {}

        self._build_ui()
        self._recompute_groups()
        self.protocol("WM_DELETE_WINDOW", self._on_cancel)

    def _build_ui(self) -> None:
        top = tk.Label(
            self,
            text=tr(self.lang, "prev_dlg_header"),
            font=(DEFAULT_FONT_FAMILY, 13, "bold"),
        )
        top.pack(pady=(12, 6))

        ctrl_frame = tk.LabelFrame(self, text=tr(self.lang, "adjust_thresholds_frame"), padx=10, pady=8)
        ctrl_frame.pack(fill="x", padx=14, pady=4)

        tk.Label(ctrl_frame, text=tr(self.lang, "prev_max_days")).grid(row=0, column=0, sticky="w")
        tk.Entry(ctrl_frame, textvariable=self.days_var, width=10).grid(row=0, column=1, padx=(4, 16))

        tk.Label(ctrl_frame, text=tr(self.lang, "prev_max_meters")).grid(row=0, column=2, sticky="w")
        tk.Entry(ctrl_frame, textvariable=self.meters_var, width=10).grid(row=0, column=3, padx=(4, 16))

        tk.Button(
            ctrl_frame,
            text=tr(self.lang, "regroup_btn"),
            bg="#0078D7",
            fg="white",
            font=(DEFAULT_FONT_FAMILY, 9, "bold"),
            command=self._recompute_groups,
            padx=12,
            pady=3,
        ).grid(row=0, column=4)

        self.summary_label = tk.Label(self, text="", font=(DEFAULT_FONT_FAMILY, 9, "italic"), fg="#333333")
        self.summary_label.pack(anchor="w", padx=16, pady=(4, 2))

        tree_frame = tk.Frame(self)
        tree_frame.pack(fill="both", expand=True, padx=14, pady=4)

        columns = ("count", "time_range", "location")
        self.tree = ttk.Treeview(tree_frame, columns=columns, show="tree headings", selectmode="browse")
        self.tree.heading("#0", text=tr(self.lang, "col_name"))
        self.tree.heading("count", text=tr(self.lang, "col_count"))
        self.tree.heading("time_range", text=tr(self.lang, "col_time"))
        self.tree.heading("location", text=tr(self.lang, "col_location"))

        self.tree.column("#0", width=340, anchor="w")
        self.tree.column("count", width=70, anchor="center")
        self.tree.column("time_range", width=230, anchor="w")
        self.tree.column("location", width=165, anchor="w")

        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)
        self.tree.bind("<Double-1>", self._on_tree_double_click)

        vsb = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

        btn_bar = tk.Frame(self)
        btn_bar.pack(fill="x", padx=14, pady=12)

        self.open_photo_btn = add_dialog_button(
            btn_bar,
            tr(self.lang, "open_photo_btn"),
            self._open_selected_photo,
            side="left",
            padx=0,
        )
        self.open_photo_btn.config(state="disabled")

        add_dialog_button(btn_bar, tr(self.lang, "cancel_copy_btn"), self._on_cancel, side="right", padx=(8, 0))
        add_dialog_button(
            btn_bar,
            tr(self.lang, "confirm_copy_btn"),
            self._confirm_copy,
            side="right",
            padx=0,
            bg="#2E7D32",
            fg="white",
            bold=True,
        )

    def _on_tree_select(self, _event: Any = None) -> None:
        selection = self.tree.selection()
        if selection and selection[0] in self._tree_photo_map:
            self.open_photo_btn.config(state="normal")
        else:
            self.open_photo_btn.config(state="disabled")

    def _on_tree_double_click(self, _event: Any = None) -> None:
        selection = self.tree.selection()
        if selection and selection[0] in self._tree_photo_map:
            self._open_selected_photo()

    def _open_selected_photo(self) -> None:
        selection = self.tree.selection()
        if not selection:
            return
        photo = self._tree_photo_map.get(selection[0])
        if photo is None:
            messagebox.showinfo(
                tr(self.lang, "select_photo_title"),
                tr(self.lang, "select_photo_body"),
                parent=self,
            )
            return
        PhotoViewerDialog(self, photo, lang=self.lang)

    def _populate_cluster_nodes(self, clusters: list[list[dict[str, Any]]], label_prefix: str, has_gps: bool) -> None:
        no_gps_text = tr(self.lang, "no_gps")
        for idx, cluster in enumerate(clusters, start=1):
            t_label = _format_cluster_time_label(cluster)

            if has_gps and cluster[0]["coords"] is not None:
                lat, lon = cluster[0]["coords"]
                loc_label = f"{lat:.4f}, {lon:.4f}"
            else:
                loc_label = no_gps_text

            parent_id = self.tree.insert(
                "",
                "end",
                text=f"{label_prefix}_{idx:02d}",
                values=(len(cluster), t_label, loc_label),
                open=False,
            )
            for p in cluster:
                p_coords = p.get("coords")
                p_loc_label = f"{p_coords[0]:.4f}, {p_coords[1]:.4f}" if has_gps and p_coords is not None else no_gps_text
                child_id = self.tree.insert(
                    parent_id,
                    "end",
                    text=p["filename"],
                    values=("", p["time"].strftime("%Y-%m-%d %H:%M:%S"), p_loc_label),
                )
                self._tree_photo_map[child_id] = p

    def _recompute_groups(self) -> None:
        try:
            days_val = float(self.days_var.get())
            meters_val = float(self.meters_var.get())
            if days_val < 0 or meters_val < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                tr(self.lang, "invalid_thresholds_title"),
                tr(self.lang, "invalid_thresholds_body"),
                parent=self,
            )
            return

        self.final_days = days_val
        self.final_meters = meters_val
        max_seconds = days_val * 86400.0

        gps_photos = [p for p in self.photos if p["coords"] is not None]
        no_gps_photos = [p for p in self.photos if p["coords"] is None]

        self.gps_clusters = self.cluster_fn(gps_photos, max_seconds, meters_val, True)
        self.no_gps_clusters = self.cluster_fn(no_gps_photos, max_seconds, meters_val, False)

        for cluster in self.gps_clusters + self.no_gps_clusters:
            cluster.sort(key=lambda x: x["time"])

        self._tree_photo_map.clear()
        for item in self.tree.get_children():
            self.tree.delete(item)

        self._populate_cluster_nodes(self.gps_clusters, tr(self.lang, "group_prefix"), has_gps=True)
        self._populate_cluster_nodes(self.no_gps_clusters, tr(self.lang, "nogps_group_prefix"), has_gps=False)
        self._on_tree_select()

        self.summary_label.config(
            text=tr(
                self.lang,
                "prev_summary",
                total=len(self.photos),
                gps=len(self.gps_clusters),
                no_gps=len(self.no_gps_clusters),
            )
        )

    def _confirm_copy(self) -> None:
        self._recompute_groups()
        self.confirmed = True
        self.destroy()

    def _on_cancel(self) -> None:
        self.confirmed = False
        self.destroy()


class PhotoOrganizerApp:
    def __init__(self, main_window: tk.Tk):
        self.root = main_window
        self.lang_var = tk.StringVar(value="en")
        self.root.geometry("680x465")
        self.root.resizable(False, False)

        self.source_dir = tk.StringVar()
        self.dest_dir = tk.StringVar()
        self.max_days = tk.StringVar(value="1.0")
        self.max_meters = tk.StringVar(value="500")
        self._status_key: str = "status_ready"
        self._status_kwargs: dict[str, Any] = {}
        self._face_app: Any = None

        write_debug_log(
            f"App initialized. frozen={getattr(sys, 'frozen', False)} "
            f"executable={sys.executable} cwd={os.getcwd()} log={get_debug_log_path()}"
        )
        self._build_ui()
        self._apply_language()

    @property
    def lang(self) -> str:
        val = self.lang_var.get()
        return val if val in TRANSLATIONS else "en"

    def _build_ui(self) -> None:
        pad_opts = {"padx": 15, "pady": 6}

        top_bar = tk.Frame(self.root)
        top_bar.pack(fill="x", padx=15, pady=(12, 2))

        self.header_label = tk.Label(
            top_bar,
            font=(DEFAULT_FONT_FAMILY, 14, "bold"),
        )
        self.header_label.pack(side="left")

        lang_frame = tk.Frame(top_bar)
        lang_frame.pack(side="right")

        self.en_radio = tk.Radiobutton(
            lang_frame,
            variable=self.lang_var,
            value="en",
            command=self._apply_language,
        )
        self.en_radio.pack(side="left", padx=(0, 6))

        self.zh_radio = tk.Radiobutton(
            lang_frame,
            variable=self.lang_var,
            value="zh",
            command=self._apply_language,
        )
        self.zh_radio.pack(side="left")

        self.folder_frame = tk.LabelFrame(self.root, padx=10, pady=10)
        self.folder_frame.pack(fill="x", **pad_opts)

        self.src_label = tk.Label(self.folder_frame)
        self.src_label.grid(row=0, column=0, sticky="w", pady=4)
        tk.Entry(self.folder_frame, textvariable=self.source_dir, width=54).grid(row=0, column=1, padx=5)
        self.src_browse_btn = tk.Button(self.folder_frame, command=self.browse_source)
        self.src_browse_btn.grid(row=0, column=2)

        self.dst_label = tk.Label(self.folder_frame)
        self.dst_label.grid(row=1, column=0, sticky="w", pady=4)
        tk.Entry(self.folder_frame, textvariable=self.dest_dir, width=54).grid(row=1, column=1, padx=5)
        self.dst_browse_btn = tk.Button(self.folder_frame, command=self.browse_dest)
        self.dst_browse_btn.grid(row=1, column=2)

        self.param_frame = tk.LabelFrame(self.root, padx=10, pady=10)
        self.param_frame.pack(fill="x", **pad_opts)

        self.days_label = tk.Label(self.param_frame)
        self.days_label.grid(row=0, column=0, sticky="w", pady=4)
        tk.Entry(self.param_frame, textvariable=self.max_days, width=15).grid(row=0, column=1, sticky="w", padx=10)
        self.days_hint_label = tk.Label(self.param_frame, fg="gray")
        self.days_hint_label.grid(row=0, column=2, sticky="w")

        self.meters_label = tk.Label(self.param_frame)
        self.meters_label.grid(row=1, column=0, sticky="w", pady=4)
        tk.Entry(self.param_frame, textvariable=self.max_meters, width=15).grid(row=1, column=1, sticky="w", padx=10)
        self.meters_hint_label = tk.Label(self.param_frame, fg="gray")
        self.meters_hint_label.grid(row=1, column=2, sticky="w")

        action_frame = tk.Frame(self.root)
        action_frame.pack(fill="x", padx=15, pady=10)

        btn_row = tk.Frame(action_frame)
        btn_row.pack(fill="x")

        self.dup_btn = tk.Button(
            btn_row,
            font=(DEFAULT_FONT_FAMILY, 10),
            #bg="#6A1B9A",
            bg="#F4F3F2",
            fg="black",
            height=2,
            command=self.start_duplicate_check,
        )
        self.dup_btn.pack(side="left", fill="x", expand=True, padx=(0, 6))

        self.person_btn = tk.Button(
            btn_row,
            font=(DEFAULT_FONT_FAMILY, 10),
            #bg="#E65100",
            bg="#F4F3F2",
            fg="black",
            height=2,
            command=self.start_person_search,
        )
        self.person_btn.pack(side="left", fill="x", expand=True, padx=(0, 6))

        self.run_btn = tk.Button(
            btn_row,
            font=(DEFAULT_FONT_FAMILY, 10),
            #bg="#0078D7",
            #fg="white",
            bg="#F4F3F2",
            fg="black",
            height=2,
            command=self.start_processing,
        )
        self.run_btn.pack(side="left", fill="x", expand=True, padx=(0, 6))

        self.info_btn = tk.Button(
            btn_row,
            font=(DEFAULT_FONT_FAMILY, 10),
            #bg="#00838F",
            #fg="white",
            bg="#F4F3F2",
            fg="black",
            height=2,
            width=8,
            command=self.open_info_dialog,
        )
        self.info_btn.pack(side="left", padx=(0, 6))

        self.exit_btn = tk.Button(
            btn_row,
            font=(DEFAULT_FONT_FAMILY, 10),
            #bg="#455A64",
            #fg="white",
            bg="#F4F3F2",
            fg="black",
            height=2,
            width=8,
            command=self.exit_app,
        )
        self.exit_btn.pack(side="left")

        self.progress = ttk.Progressbar(action_frame, orient="horizontal", mode="determinate")
        self.progress.pack(fill="x", pady=(12, 4))

        self.status_label = tk.Label(action_frame, fg="#333333")
        self.status_label.pack(anchor="w")

    def _apply_language(self) -> None:
        current_lang = self.lang
        self.root.title(tr(current_lang, "app_title"))
        self.header_label.config(text=tr(current_lang, "header_title"))
        self.en_radio.config(text=tr(current_lang, "lang_english"))
        self.zh_radio.config(text=tr(current_lang, "lang_chinese"))

        self.folder_frame.config(text=tr(current_lang, "section_folders"))
        self.src_label.config(text=tr(current_lang, "source_folder"))
        self.dst_label.config(text=tr(current_lang, "dest_folder"))
        self.src_browse_btn.config(text=tr(current_lang, "browse"))
        self.dst_browse_btn.config(text=tr(current_lang, "browse"))

        self.param_frame.config(text=tr(current_lang, "section_thresholds"))
        self.days_label.config(text=tr(current_lang, "max_days"))
        self.days_hint_label.config(text=tr(current_lang, "days_hint"))
        self.meters_label.config(text=tr(current_lang, "max_meters"))
        self.meters_hint_label.config(text=tr(current_lang, "meters_hint"))

        self.dup_btn.config(text=tr(current_lang, "check_duplicates"))
        self.person_btn.config(text=tr(current_lang, "find_person"))
        self.run_btn.config(text=tr(current_lang, "group_and_copy"))
        self.info_btn.config(text=tr(current_lang, "info_btn"))
        self.exit_btn.config(text=tr(current_lang, "exit_app"))
        self.status_label.config(text=tr(current_lang, self._status_key, **self._status_kwargs))

    def open_info_dialog(self) -> None:
        InfoDialog(self.root, lang=self.lang)

    def exit_app(self) -> None:
        self.root.destroy()

    def browse_source(self) -> None:
        folder = filedialog.askdirectory(title=tr(self.lang, "browse_source_title"))
        if folder:
            self.source_dir.set(folder)
            if not self.dest_dir.get():
                self.dest_dir.set(os.path.join(folder, "Organized_Photos"))

    def browse_dest(self) -> None:
        folder = filedialog.askdirectory(title=tr(self.lang, "browse_dest_title"))
        if folder:
            self.dest_dir.set(folder)

    def _set_actions_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        self.root.after(0, lambda: self.dup_btn.config(state=state))
        self.root.after(0, lambda: self.person_btn.config(state=state))
        self.root.after(0, lambda: self.run_btn.config(state=state))

    def update_status(
        self,
        status_key: str,
        progress_val: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        def _apply() -> None:
            self._status_key = status_key
            self._status_kwargs = kwargs
            self.status_label.config(text=tr(self.lang, status_key, **kwargs))
            if progress_val is not None:
                self.progress["value"] = progress_val

        self.root.after(0, _apply)

    def _sync_thresholds_ui(self, days_val: float, meters_val: float) -> None:
        def _apply_days() -> None:
            self.max_days.set(str(days_val))

        def _apply_meters() -> None:
            self.max_meters.set(str(meters_val))

        self.root.after(0, _apply_days)
        self.root.after(0, _apply_meters)

    def _prompt_duplicate_review(
        self,
        duplicate_groups: list[list[dict[str, Any]]],
        source_dir: str = "",
    ) -> tuple[bool, list[str]]:
        result_holder: dict[str, Any] = {"confirmed": False, "to_delete": []}
        done_event = threading.Event()
        current_lang = self.lang
        resolved_source_dir = source_dir or self.source_dir.get().strip()

        def _open() -> None:
            dlg = DuplicateReviewDialog(
                self.root,
                duplicate_groups,
                lang=current_lang,
                source_dir=resolved_source_dir,
            )
            self.root.wait_window(dlg)
            result_holder["confirmed"] = dlg.confirmed
            result_holder["to_delete"] = dlg.paths_to_delete
            done_event.set()

        self.root.after(0, _open)
        done_event.wait()
        return bool(result_holder["confirmed"]), result_holder["to_delete"]

    def _prompt_person_matches(
        self,
        matches: list[dict[str, Any]],
        ref_photo_path: str,
        threshold: float,
        source_dir: str,
    ) -> None:
        done_event = threading.Event()
        current_lang = self.lang

        def _open() -> None:
            dlg = PersonMatchesDialog(
                self.root,
                matches=matches,
                ref_photo_path=ref_photo_path,
                threshold=threshold,
                lang=current_lang,
                source_dir=source_dir,
            )
            self.root.wait_window(dlg)
            done_event.set()

        self.root.after(0, _open)
        done_event.wait()

    def _prompt_grouping_preview(
        self,
        photos: list[dict[str, Any]],
        max_days: float,
        max_meters: float,
    ) -> dict[str, Any]:
        result_holder: dict[str, Any] = {
            "confirmed": False,
            "days": max_days,
            "meters": max_meters,
            "gps_clusters": [],
            "no_gps_clusters": [],
        }
        done_event = threading.Event()
        current_lang = self.lang

        def _open() -> None:
            dlg = GroupingPreviewDialog(
                self.root,
                photos,
                max_days,
                max_meters,
                cluster_photos_by_threshold,
                lang=current_lang,
            )
            self.root.wait_window(dlg)
            result_holder["confirmed"] = dlg.confirmed
            result_holder["days"] = dlg.final_days
            result_holder["meters"] = dlg.final_meters
            result_holder["gps_clusters"] = dlg.gps_clusters
            result_holder["no_gps_clusters"] = dlg.no_gps_clusters
            done_event.set()

        self.root.after(0, _open)
        done_event.wait()
        return result_holder

    def _scan_source_files(self, src: str) -> list[str]:
        return [
            os.path.join(src, f)
            for f in os.listdir(src)
            if os.path.isfile(os.path.join(src, f))
            and os.path.splitext(f)[1].lower() in SUPPORTED_EXTENSIONS
        ]

    def _scan_source_files_recursive(self, src: str) -> list[str]:
        matched_files: list[str] = []
        for root, _, filenames in os.walk(src):
            for filename in filenames:
                if os.path.splitext(filename)[1].lower() in SUPPORTED_EXTENSIONS:
                    matched_files.append(os.path.join(root, filename))
        return matched_files

    def _validate_source_only(self) -> Optional[str]:
        src = self.source_dir.get().strip()
        if not src or not os.path.isdir(src):
            messagebox.showerror(
                tr(self.lang, "msg_invalid_source_title"),
                tr(self.lang, "msg_invalid_source_body"),
            )
            return None
        return src

    def start_duplicate_check(self) -> None:
        src = self._validate_source_only()
        if not src:
            return

        self._set_actions_enabled(False)
        threading.Thread(
            target=self.run_duplicate_check_workflow,
            args=(src,),
            daemon=True,
        ).start()

    def start_person_search(self) -> None:
        src = self._validate_source_only()
        if not src:
            return

        if not FACE_RECOGNITION_AVAILABLE or FaceAnalysis is None:
            messagebox.showerror(
                tr(self.lang, "msg_face_lib_missing_title"),
                tr(self.lang, "msg_face_lib_missing_body"),
            )
            return

        ext_patterns = " ".join(f"*{ext}" for ext in sorted(SUPPORTED_EXTENSIONS))
        ref_photo = filedialog.askopenfilename(
            title=tr(self.lang, "browse_person_title"),
            filetypes=[("Image Files", ext_patterns), ("All Files", "*.*")],
        )
        if not ref_photo:
            return

        write_debug_log(f"start_person_search: src={src} ref_photo={ref_photo}")
        self._set_actions_enabled(False)
        threading.Thread(
            target=self.run_person_search_workflow,
            args=(src, ref_photo, DEFAULT_FACE_SIMILARITY_THRESHOLD),
            daemon=True,
        ).start()

    def _get_face_app(self) -> Any:
        write_debug_log(f"_get_face_app called; existing={self._face_app is not None}")
        if self._face_app is None and FaceAnalysis is not None:
            if getattr(sys, "frozen", False):
                # PyInstaller puts bundled --add-data files inside sys._MEIPASS (_internal)
                base_path = getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(sys.executable)))
                model_root = os.path.join(base_path, "insightface_models")
            else:
                model_root = os.path.join(os.path.expanduser("~"), ".insightface")

            write_debug_log(f"Creating FaceAnalysis with root={model_root}")
            app = FaceAnalysis(
                name="buffalo_l",
                root=model_root,
                allowed_modules=["detection", "recognition"],
                providers=["CPUExecutionProvider"],
            )
            write_debug_log("Calling app.prepare(ctx_id=-1, det_size=(640, 640))...")
            app.prepare(ctx_id=-1, det_size=(640, 640))
            write_debug_log("app.prepare completed.")
            self._face_app = app
        return self._face_app

    def run_person_search_workflow(
        self,
        src: str,
        ref_photo: str,
        threshold: float = DEFAULT_FACE_SIMILARITY_THRESHOLD,
    ) -> None:
        """Search all photos in src (recursively) for faces matching ref_photo."""
        current_lang = self.lang
        try:
            write_debug_log("run_person_search_workflow: loading model")
            self.update_status("status_loading_face_model", 5)
            face_app = self._get_face_app()

            write_debug_log("run_person_search_workflow: extracting reference face")
            self.update_status("status_extracting_ref_face", 15)
            target_embedding = extract_reference_face_embedding(face_app, ref_photo)
            write_debug_log(f"target_embedding extracted={target_embedding is not None}")
            if target_embedding is None:
                self.update_status("status_ready", 0)
                self.root.after(
                    0,
                    lambda lg=current_lang, p=ref_photo: messagebox.showwarning(
                        tr(lg, "msg_no_ref_face_title"),
                        tr(lg, "msg_no_ref_face_body", path=p),
                    ),
                )
                return

            self.update_status("status_scanning", 20)
            files = self._scan_source_files_recursive(src)
            write_debug_log(f"Found {len(files)} photo(s) in {src}")
            if not files:
                self.update_status("status_no_photos", 0)
                self.root.after(
                    0,
                    lambda lg=current_lang: messagebox.showinfo(
                        tr(lg, "msg_no_photos_title"),
                        tr(lg, "msg_no_photos_body"),
                    ),
                )
                return

            matches: list[dict[str, Any]] = []
            total = len(files)
            for idx, filepath in enumerate(files):
                self.update_status(
                    "status_searching_person",
                    20 + ((idx + 1) / total) * 75,
                    idx=idx + 1,
                    total=total,
                    name=os.path.basename(filepath),
                )
                sim = best_face_similarity(face_app, filepath, target_embedding)
                if sim is not None and sim >= threshold:
                    meta = inspect_photo(filepath, compute_hashes=False)
                    meta["similarity"] = sim
                    matches.append(meta)

            matches.sort(key=lambda item: float(item.get("similarity", 0.0)), reverse=True)
            self.update_status("status_person_search_complete", 100, count=len(matches))
            write_debug_log(f"Person search complete with {len(matches)} match(es)")

            if not matches:
                self.root.after(
                    0,
                    lambda lg=current_lang: messagebox.showinfo(
                        tr(lg, "msg_no_person_matches_title"),
                        tr(lg, "msg_no_person_matches_body"),
                    ),
                )
                return

            self._prompt_person_matches(matches, ref_photo, threshold, src)

        except (OSError, ValueError, RuntimeError) as e:
            write_debug_log(f"run_person_search_workflow error: {e}")
            self.root.after(
                0,
                lambda err=str(e), lg=current_lang: messagebox.showerror(
                    tr(lg, "msg_error_title"),
                    tr(lg, "msg_error_body", err=err),
                ),
            )
        finally:
            self._set_actions_enabled(True)

    def start_processing(self) -> None:
        src = self._validate_source_only()
        if not src:
            return

        dst = self.dest_dir.get().strip()
        if not dst:
            messagebox.showerror(
                tr(self.lang, "msg_invalid_dest_title"),
                tr(self.lang, "msg_missing_dest_body"),
            )
            return
        if os.path.abspath(src) == os.path.abspath(dst):
            messagebox.showerror(
                tr(self.lang, "msg_invalid_dest_title"),
                tr(self.lang, "msg_same_folder_body"),
            )
            return

        try:
            max_days_val = float(self.max_days.get())
            max_meters_val = float(self.max_meters.get())
            if max_days_val < 0 or max_meters_val < 0:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                tr(self.lang, "msg_invalid_input_title"),
                tr(self.lang, "msg_invalid_input_body"),
            )
            return

        self._set_actions_enabled(False)
        threading.Thread(
            target=self.process_photos,
            args=(src, dst, max_days_val, max_meters_val),
            daemon=True,
        ).start()

    def _inspect_all_photos(self, files: list[str], compute_hashes: bool = True) -> list[dict[str, Any]]:
        photos: list[dict[str, Any]] = []
        total = len(files)
        for idx, filepath in enumerate(files):
            self.update_status(
                "status_inspecting",
                5 + (idx / total) * 45,
                idx=idx + 1,
                total=total,
                name=os.path.basename(filepath),
            )
            photos.append(inspect_photo(filepath, compute_hashes=compute_hashes))
        return photos

    def _delete_selected_duplicates(self, paths_to_delete: list[str]) -> tuple[int, list[str]]:
        deleted_count = 0
        deleted_set: list[str] = []
        current_lang = self.lang
        for del_path in paths_to_delete:
            try:
                os.remove(del_path)
                deleted_count += 1
                deleted_set.append(del_path)
            except OSError as e:
                self.root.after(
                    0,
                    lambda p=del_path, err=str(e), lg=current_lang: messagebox.showwarning(
                        tr(lg, "msg_delete_failed_title"),
                        tr(lg, "msg_delete_failed_body", name=os.path.basename(p), err=err),
                    ),
                )
        return deleted_count, deleted_set

    def check_duplicates_for_photos(
        self,
        photos: list[dict[str, Any]],
        source_dir: str = "",
    ) -> tuple[list[dict[str, Any]], int]:
        """Independent duplicate-check step that inspects candidates and optionally deletes unselected copies."""
        self.update_status("status_checking_dups", 55)
        dup_groups = find_duplicate_groups(photos)
        deleted_count = 0

        if not dup_groups:
            return photos, 0

        self.update_status("status_waiting_dup_review", 60)
        confirmed, paths_to_delete = self._prompt_duplicate_review(dup_groups, source_dir=source_dir)
        if not confirmed:
            return photos, -1  # Signals user cancelled duplicate review

        deleted_count, removed_paths = self._delete_selected_duplicates(paths_to_delete)
        removed_set = set(removed_paths)
        remaining_photos = [p for p in photos if str(p["path"]) not in removed_set]
        return remaining_photos, deleted_count

    def run_duplicate_check_workflow(self, src: str) -> None:
        """Standalone workflow for checking and removing duplicates without grouping or copying files."""
        current_lang = self.lang
        try:
            self.update_status("status_scanning", 5)
            files = self._scan_source_files_recursive(src)
            if not files:
                self.update_status("status_no_photos", 0)
                self.root.after(
                    0,
                    lambda lg=current_lang: messagebox.showinfo(
                        tr(lg, "msg_no_photos_title"),
                        tr(lg, "msg_no_photos_body"),
                    ),
                )
                return

            photos = self._inspect_all_photos(files, compute_hashes=True)
            _, deleted_count = self.check_duplicates_for_photos(photos, source_dir=src)

            if deleted_count == -1:
                self.update_status("status_dup_cancelled", 0)
                return

            self.update_status("status_dup_complete", 100)
            msg = (
                tr(current_lang, "msg_no_dups_found")
                if deleted_count == 0 and not find_duplicate_groups(photos)
                else tr(current_lang, "msg_dup_deleted_summary", count=deleted_count)
            )
            self.root.after(
                0,
                lambda lg=current_lang, body=msg: messagebox.showinfo(
                    tr(lg, "msg_dup_complete_title"),
                    body,
                ),
            )

        except (OSError, ValueError, RuntimeError) as e:
            self.root.after(
                0,
                lambda err=str(e), lg=current_lang: messagebox.showerror(
                    tr(lg, "msg_error_title"),
                    tr(lg, "msg_error_body", err=err),
                ),
            )
        finally:
            self._set_actions_enabled(True)

    def _copy_cluster_list(
        self,
        dst: str,
        clusters: list[list[dict[str, Any]]],
        prefix: str,
        include_coords: bool,
        copied_count: int,
        total_to_copy: int,
    ) -> int:
        for i, cluster in enumerate(clusters, start=1):
            cluster.sort(key=lambda x: x["time"])
            start_date = cluster[0]["time"].strftime("%Y-%m-%d_%H%M")
            if include_coords and cluster[0]["coords"] is not None:
                lat, lon = cluster[0]["coords"]
                folder_name = f"{prefix}_{i:02d}_{start_date}_({lat:.4f},{lon:.4f})"
            else:
                folder_name = f"{prefix}_{i:02d}_{start_date}"

            target_dir = os.path.join(dst, folder_name)
            os.makedirs(target_dir, exist_ok=True)

            for item in cluster:
                src_path = str(item["path"])
                if os.path.exists(src_path):
                    dest_path = unique_copy_dest(target_dir, str(item["filename"]))
                    shutil.copy2(src_path, dest_path)
                    copied_count += 1
                    self.update_status(
                        "status_copying",
                        60 + (copied_count / max(total_to_copy, 1)) * 40,
                        copied=copied_count,
                        total=total_to_copy,
                    )
        return copied_count

    def process_photos(self, src: str, dst: str, max_days: float, max_meters: float) -> None:
        """Independent grouping & copying workflow (skips hash computation for faster scanning)."""
        current_lang = self.lang
        try:
            self.update_status("status_scanning", 5)
            files = self._scan_source_files(src)

            if not files:
                self.update_status("status_no_photos", 0)
                self.root.after(
                    0,
                    lambda lg=current_lang: messagebox.showinfo(
                        tr(lg, "msg_no_photos_title"),
                        tr(lg, "msg_no_photos_body"),
                    ),
                )
                return

            photos = self._inspect_all_photos(files, compute_hashes=False)

            self.update_status("status_preparing_preview", 55)
            preview_res = self._prompt_grouping_preview(photos, max_days, max_meters)
            if not preview_res["confirmed"]:
                self.update_status("status_copy_cancelled", 55)
                return

            final_days = float(preview_res["days"])
            final_meters = float(preview_res["meters"])
            self._sync_thresholds_ui(final_days, final_meters)

            clusters: list[list[dict[str, Any]]] = preview_res["gps_clusters"]
            no_gps_clusters: list[list[dict[str, Any]]] = preview_res["no_gps_clusters"]

            os.makedirs(dst, exist_ok=True)
            total_to_copy = len(photos)
            copied_count = self._copy_cluster_list(dst, clusters, "Group", True, 0, total_to_copy)
            copied_count = self._copy_cluster_list(dst, no_gps_clusters, "NoGPS_Group", False, copied_count, total_to_copy)

            self.update_status("status_done", 100)
            summary = tr(
                current_lang,
                "msg_org_complete_body",
                copied=copied_count,
                dst=dst,
                gps_count=len(clusters),
                no_gps_count=len(no_gps_clusters),
            )
            self.root.after(
                0,
                lambda lg=current_lang, body=summary: messagebox.showinfo(
                    tr(lg, "msg_org_complete_title"),
                    body,
                ),
            )

        except (OSError, ValueError, RuntimeError) as e:
            self.root.after(
                0,
                lambda err=str(e), lg=current_lang: messagebox.showerror(
                    tr(lg, "msg_error_title"),
                    tr(lg, "msg_error_body", err=err),
                ),
            )
        finally:
            self._set_actions_enabled(True)


if __name__ == "__main__":
    app_root = tk.Tk()
    app = PhotoOrganizerApp(app_root)
    app_root.mainloop()
