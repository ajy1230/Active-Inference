# generate_train_val_split.py
# 支持两种输入来源：
# 1) processed_lantu/calib/*.json
# 2) processed_lantu/train.csv
# 自动兼容 CAM_FRONT_path 字段；生成 train.csv / val.csv 带 label_id
# ✅ 改进：允许“雷达兜底样本”（Radar 或 LiDAR 其一存在）

import os
import json
import csv
import random
import numpy as np
from pathlib import Path
from collections import Counter
from typing import Optional, List, Tuple

DATA_ROOT = "/home/datacenter/an/20241227-120225_91vp/processed_lantu"

# ---------- 通用工具 ----------
def _file_exists_nonzero(root: str, rel: str) -> bool:
    if not rel:
        return False
    full = os.path.join(root, rel)
    try:
        return os.path.isfile(full) and os.path.getsize(full) > 0
    except Exception:
        return False

def _radar_ok(root: str, rel: str) -> bool:
    """检查雷达文件是否有效"""
    if not rel:
        return False
    full = os.path.join(root, rel)
    return os.path.isfile(full) and os.path.getsize(full) > 0

def normsep(p: str) -> str:
    return "" if not p else p.replace("\\", "/").replace("//", "/")

def ensure_rel(p: str, root: str) -> str:
    if not p:
        return ""
    p = normsep(p)
    if not os.path.isabs(p):
        return p
    try:
        return normsep(os.path.relpath(p, root))
    except Exception:
        return p

# ---------- 依赖探测 ----------
try:
    import open3d as o3d
    _HAS_O3D = True
except Exception:
    _HAS_O3D = False

try:
    from PIL import Image
    _HAS_PIL = True
except Exception:
    _HAS_PIL = False


# ---------- 读取数据 ----------
def read_rows() -> List[dict]:
    calib_dir = Path(DATA_ROOT) / "calib"
    csv_path = Path(DATA_ROOT) / "train.csv"

    rows = []
    if calib_dir.exists() and any(calib_dir.glob("*.json")):
        print(f"从 calib 目录读取元数据: {calib_dir}")
        files = list(calib_dir.glob("*.json"))
        print("calib 文件数:", len(files))
        for jf in files:
            try:
                with open(jf, "r", encoding="utf-8") as f:
                    d = json.load(f)
                token = d.get("sample_token", jf.stem)
                ts = d.get("timestamp", token)
                lidar_path = ensure_rel(d.get("lidar_path", ""), DATA_ROOT)
                radar_path = ensure_rel(next(iter(d.get("radar_paths", {}).values()), ""), DATA_ROOT)
                row = {
                    "sample_token": token,
                    "scene_token": d.get("scene_token", f"scene_{token[:6]}"),
                    "timestamp": ts,
                    "lidar_path": lidar_path,
                    "radar_path": radar_path,
                }
                for cam, img in d.get("images", {}).items():
                    row[f"{cam}_path"] = ensure_rel(img, DATA_ROOT)
                rows.append(row)
            except Exception as e:
                print("读取失败:", jf, e)
        print(f"从 calib 读取 {len(rows)} 条样本")

    elif csv_path.exists():
        print(f"⚠️ calib 不存在，改为从 train.csv 读取: {csv_path}")
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(r)
        print(f"从 CSV 读取 {len(rows)} 条样本")

    else:
        raise FileNotFoundError(f"未找到 calib 目录或 train.csv：{DATA_ROOT}")
    return rows


# ---------- 图像选择 ----------
PREFERRED_CAMS = [
    "CAM_FRONT_path", "CAM_FRONT_LEFT_path", "CAM_FRONT_RIGHT_path",
    "CAM_BACK_path", "CAM_BACK_LEFT_path", "CAM_BACK_RIGHT_path"
]

def pick_any_image_path(row: dict) -> str:
    for k in PREFERRED_CAMS:
        p = row.get(k, "")
        if p:
            return p
    for k, v in row.items():
        if k.endswith("_path") and k not in ("lidar_path", "radar_path") and v:
            return v
    return ""


# ---------- 特征计算 ----------
def radar_speed_metric(json_rel_path: str) -> Optional[float]:
    if not json_rel_path:
        return None
    full = os.path.join(DATA_ROOT, json_rel_path)
    if not os.path.exists(full):
        return None
    try:
        with open(full, "r", encoding="utf-8") as f:
            obj = json.load(f)
    except Exception:
        return None

    speeds = []
    def get_num(d, keys, default=0.0):
        for k in keys:
            if k in d:
                try:
                    return float(d[k])
                except Exception:
                    pass
        return default

    def traverse(x):
        if isinstance(x, dict):
            vx = get_num(x, ['target_cartesianCSYS_vx', 'vx', 'vel_x'])
            vy = get_num(x, ['target_cartesianCSYS_vy', 'vy', 'vel_y'])
            x0 = get_num(x, ['target_cartesianCSYS_x', 'x', 'pos_x'])
            y0 = get_num(x, ['target_cartesianCSYS_y', 'y', 'pos_y'])
            if abs(vx) + abs(vy) + abs(x0) + abs(y0) > 0:
                try:
                    speeds.append(float(np.hypot(vx, vy)))
                except Exception:
                    pass
            for v in x.values():
                traverse(v)
        elif isinstance(x, list):
            for v in x:
                traverse(v)
    traverse(obj)
    return float(np.median(speeds)) if speeds else None


def lidar_point_count(rel_path: str) -> Optional[int]:
    if not rel_path or not _HAS_O3D:
        return None
    full = os.path.join(DATA_ROOT, rel_path)
    if not os.path.exists(full):
        return None
    try:
        pcd = o3d.io.read_point_cloud(full)
        return int(len(np.asarray(pcd.points)))
    except Exception:
        return None


def lidar_file_size(rel_path: str) -> Optional[int]:
    if not rel_path:
        return None
    full = os.path.join(DATA_ROOT, rel_path)
    try:
        return os.path.getsize(full)
    except Exception:
        return None


def image_left_right_diff(rel_path: str) -> Optional[float]:
    if not _HAS_PIL or not rel_path:
        return None
    full = os.path.join(DATA_ROOT, rel_path)
    if not os.path.exists(full):
        return None
    try:
        im = Image.open(full).convert("L")
        arr = np.asarray(im, dtype=np.float32)
        h, w = arr.shape
        xs, xe = int(w * 0.1), int(w * 0.9)
        ys, ye = int(h * 0.25), int(h * 0.85)
        roi = arr[ys:ye, xs:xe]
        if roi.size == 0:
            return None
        w2 = roi.shape[1] // 2
        left = float(roi[:, :w2].mean()) if w2 > 0 else float(roi.mean())
        right = float(roi[:, w2:].mean()) if w2 > 0 else float(roi.mean())
        return right - left
    except Exception:
        return None


# ---------- 工具 ----------
def tertile_bins(values: List[float]) -> Optional[Tuple[float, float]]:
    arr = np.array(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 10 or np.allclose(arr.min(), arr.max()):
        return None
    q1 = float(np.quantile(arr, 1.0 / 3.0))
    q2 = float(np.quantile(arr, 2.0 / 3.0))
    return (q1, q2) if q2 > q1 else None


def assign_by_tertiles(x: float, q1: float, q2: float) -> int:
    if x < q1:
        return 0
    if x > q2:
        return 2
    return 1


# ---------- 伪标签生成 ----------
def add_labels(rows: List[dict]) -> Tuple[List[dict], dict]:
    radar_vals, lidar_pts_vals, lidar_size_vals, img_diff_vals = [], [], [], []
    radar_by_idx, lidar_pts_by_idx, lidar_size_by_idx, img_diff_by_idx = {}, {}, {}, {}

    for i, r in enumerate(rows):
        rv = radar_speed_metric(r.get("radar_path", ""))
        if rv is not None: radar_vals.append(rv); radar_by_idx[i] = rv
        lp = lidar_point_count(r.get("lidar_path", ""))
        if lp is not None: lidar_pts_vals.append(lp); lidar_pts_by_idx[i] = lp
        ls = lidar_file_size(r.get("lidar_path", ""))
        if ls is not None: lidar_size_vals.append(ls); lidar_size_by_idx[i] = ls
        ip = pick_any_image_path(r)
        idf = image_left_right_diff(ip)
        if idf is not None: img_diff_vals.append(idf); img_diff_by_idx[i] = idf

    q_radar = tertile_bins(radar_vals)
    q_lidar_pts = tertile_bins(lidar_pts_vals)
    q_lidar_size = tertile_bins(lidar_size_vals)

    stats = {
        "radar_coverage": len(radar_vals),
        "lidar_pts_coverage": len(lidar_pts_vals),
        "lidar_size_coverage": len(lidar_size_vals),
        "img_diff_coverage": len(img_diff_vals),
        "radar_tertiles": q_radar,
        "lidar_pts_tertiles": q_lidar_pts,
        "lidar_size_tertiles": q_lidar_size,
    }

    labels = []
    for i, r in enumerate(rows):
        y = None
        rv = radar_by_idx.get(i)
        if y is None and rv is not None and q_radar:
            y = assign_by_tertiles(rv, q_radar[0], q_radar[1])
        lp = lidar_pts_by_idx.get(i)
        if y is None and lp is not None and q_lidar_pts:
            y = assign_by_tertiles(lp, q_lidar_pts[0], q_lidar_pts[1])
        ls = lidar_size_by_idx.get(i)
        if y is None and ls is not None and q_lidar_size:
            y = assign_by_tertiles(ls, q_lidar_size[0], q_lidar_size[1])
        if y is None:
            idf = img_diff_by_idx.get(i)
            if idf is not None:
                if idf < -5: y = 0
                elif idf > 5: y = 2
                else: y = 1
        if y is None:
            y = hash(r.get("sample_token", "")) % 3
        r["label_id"] = str(int(y))
        labels.append(int(y))

    stats["final_label_hist"] = dict(sorted(Counter(labels).items()))
    return rows, stats


# ---------- 写 CSV ----------
def write_csv(path: Path, data: List[dict], fields: List[str]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in data:
            w.writerow({k: r.get(k, "") for k in fields})
    print(f"写出: {path} 样本数: {len(data)}")


def show_label_stats(data: List[dict], name: str):
    cnt = Counter(int(r.get("label_id", 0)) for r in data)
    print(f"{name} 标签分布: {dict(sorted(cnt.items()))}")
    return cnt


# ---------- 主流程 ----------
def generate():
    rows = read_rows()
    before = len(rows)

    # ✅ 修改：允许雷达兜底样本
    rows = [
        r for r in rows
        if _file_exists_nonzero(DATA_ROOT, r.get("lidar_path", "")) or
           _radar_ok(DATA_ROOT, r.get("radar_path", ""))
    ]
    print(f"有效样本(含Radar兜底): {len(rows)}/{before}")

    # 去重
    seen, dedup = set(), []
    for r in rows:
        key = r.get("sample_token") or r.get("timestamp")
        if key in seen: continue
        seen.add(key); dedup.append(r)
    rows = dedup
    print(f"去重后样本数: {len(rows)}")

    # 兜底图像字段
    for r in rows:
        if not r.get("CAM_FRONT_path", ""):
            any_img = pick_any_image_path(r)
            if any_img: r["CAM_FRONT_path"] = any_img

    random.seed(2025)
    random.shuffle(rows)
    split = int(0.8 * len(rows))
    train, val = rows[:split], rows[split:]

    train, stats_tr = add_labels(train)
    val, stats_vl = add_labels(val)

    # 动态列收集
    fields = ["sample_token", "scene_token", "timestamp", "lidar_path", "label_id"]
    seen, cam_fields = set(), []
    for r in rows:
        for k in r.keys():
            if k.endswith("_path") and k not in ["lidar_path", "radar_path"]:
                if k not in seen:
                    cam_fields.append(k); seen.add(k)
    fields += cam_fields
    fields.append("radar_path")

    write_csv(Path(DATA_ROOT) / "train.csv", train, fields)
    write_csv(Path(DATA_ROOT) / "val.csv", val, fields)
    show_label_stats(train, "Train")
    show_label_stats(val, "Val")

    print("\n=== 特征覆盖统计 ===")
    print(f"Radar速度: {stats_tr['radar_coverage']} / {len(train)}")
    print(f"LiDAR点数: {stats_tr['lidar_pts_coverage']} / {len(train)}")
    print(f"LiDAR文件: {stats_tr['lidar_size_coverage']} / {len(train)}")
    print(f"图像亮度: {stats_tr['img_diff_coverage']} / {len(train)}")

    print("\n=== 数据集结构 ===")
    print(f"Train 样本数: {len(train)}, Val 样本数: {len(val)}, 总数: {len(rows)}")

    meta = {"train_stats": stats_tr, "val_stats": stats_vl}
    meta_path = Path(DATA_ROOT) / "csv_gen_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"CSV 生成元信息: {meta_path}")


if __name__ == "__main__":
    generate()
