#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import open3d as o3d

# --------------------------- PCD / Radar readers ---------------------------

def lidar_roi_mask_attack(
    src_pcd: Path,
    dst_pcd: Path,
    x_min=0.0, x_max=40.0,
    y_abs=12.0,
    z_min=-2.5, z_max=2.5,
    keep_ratio=0.3,
):
 
    xyz = read_pcd_xyz(src_pcd)
    if xyz.shape[0] == 0:
        return False

    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    roi = (
        (x >= x_min) & (x <= x_max) &
        (np.abs(y) <= y_abs) &
        (z >= z_min) & (z <= z_max)
    )

    roi_idx = np.where(roi)[0]
    keep_n = max(1, int(len(roi_idx) * keep_ratio))
    keep_roi_idx = np.random.choice(roi_idx, keep_n, replace=False) if len(roi_idx) > 0 else []

    keep_mask = np.zeros(len(xyz), dtype=bool)
    keep_mask[~roi] = True
    keep_mask[keep_roi_idx] = True

    attacked_xyz = xyz[keep_mask]

    # 鐩存帴澶嶇敤 src 鐨� header锛屽啓 ascii锛堟渶绋筹級
    dst_pcd.parent.mkdir(parents=True, exist_ok=True)
    with open(dst_pcd, "w") as f:
        f.write(f"""# .PCD v0.7
VERSION 0.7
FIELDS x y z
SIZE 4 4 4
TYPE F F F
COUNT 1 1 1
WIDTH {len(attacked_xyz)}
HEIGHT 1
VIEWPOINT 0 0 0 1 0 0 0
POINTS {len(attacked_xyz)}
DATA ascii
""")
        for p in attacked_xyz:
            f.write(f"{p[0]} {p[1]} {p[2]}\n")

    return True


def lidar_has_points_in_roi(pcd_path,
                            x_min=0.0, x_max=30.0,
                            y_abs_max=10.0,
                            z_min=-2.0, z_max=2.0,
                            min_points=10):

    try:
        pcd = o3d.io.read_point_cloud(str(pcd_path))
        if pcd.is_empty():
            return False
        pts = np.asarray(pcd.points)
        if pts.shape[0] == 0:
            return False

        x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
        mask = (
            (x >= x_min) & (x <= x_max) &
            (np.abs(y) <= y_abs_max) &
            (z >= z_min) & (z <= z_max)
        )
        return mask.sum() >= min_points
    except Exception:
        return False

def read_pcd_xyz(pcd_path: Path):
    """Return Nx3 float32 xyz from .pcd. Supports ascii and binary."""
    with open(pcd_path, 'rb') as f:
        header = []
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f'Bad PCD (no DATA): {pcd_path}')
            header.append(line)
            if line.strip().lower().startswith(b'data'):
                data_line = line.strip().decode('utf-8', errors='ignore').lower()
                break

        header_text = b''.join(header).decode('utf-8', errors='ignore')
        # parse header
        def _get(key, default=None):
            m = None
            for ln in header_text.splitlines():
                if ln.lower().startswith(key):
                    m = ln
                    break
            if m is None:
                return default
            return m.split(None, 1)[1].strip() if len(m.split(None, 1)) > 1 else default

        fields = _get('fields', '').split()
        if not fields:
            # some pcd uses FIELDS
            fields = _get('fields', _get('fields', '')).split()
        size = list(map(int, _get('size', '4 4 4').split()))
        types = _get('type', 'F F F').split()
        count = list(map(int, _get('count', '1 1 1').split()))
        width = int(_get('width', '0') or 0)
        height = int(_get('height', '1') or 1)
        points = int(_get('points', str(width * height)) or (width * height))

        if points <= 0:
            # try infer by reading remaining bytes (best effort)
            points = width * height if width > 0 else 0

        # locate x,y,z indices
        def idx_of(name):
            try:
                return fields.index(name)
            except ValueError:
                return None

        ix, iy, iz = idx_of('x'), idx_of('y'), idx_of('z')
        if ix is None or iy is None or iz is None:
            # sometimes fields are X Y Z
            ix, iy, iz = idx_of('X'), idx_of('Y'), idx_of('Z')
        if ix is None or iy is None or iz is None:
            raise ValueError(f'PCD missing xyz fields: {pcd_path}, fields={fields}')

        # compute dtype for each field (assume count=1 for xyz)
        # handle only common F(4) or F(8)
        fmt_map = {
            ('f', 4): np.float32,
            ('f', 8): np.float64,
            ('u', 1): np.uint8,
            ('u', 2): np.uint16,
            ('u', 4): np.uint32,
            ('i', 1): np.int8,
            ('i', 2): np.int16,
            ('i', 4): np.int32,
        }

        data_mode = data_line.split()[1] if len(data_line.split()) > 1 else 'ascii'
        if data_mode == 'ascii':
            # read rest as text
            rest = f.read().decode('utf-8', errors='ignore').strip().splitlines()
            if not rest:
                return np.zeros((0, 3), dtype=np.float32)
            # fast parse: split whitespace, take xyz columns
            xyz = []
            for ln in rest:
                if not ln.strip():
                    continue
                parts = ln.strip().split()
                if len(parts) <= max(ix, iy, iz):
                    continue
                xyz.append([float(parts[ix]), float(parts[iy]), float(parts[iz])])
            return np.asarray(xyz, dtype=np.float32)

        # binary / binary_compressed
        # We'll support plain binary; compressed rare -> fallback to empty
        if 'compressed' in data_mode:
            # safest fallback (avoid silent wrong decode)
            return np.zeros((0, 3), dtype=np.float32)

        # build structured dtype
        dtype_fields = []
        for name, sz, tp, ct in zip(fields, size, types, count):
            if ct != 1:
                # skip multi-count fields
                dtype_fields.append((name, (np.float32, ct)))
                continue
            npdt = fmt_map.get((tp.lower(), sz), np.float32)
            dtype_fields.append((name, npdt))
        dt = np.dtype(dtype_fields)
        raw = f.read()
        if points > 0:
            arr = np.frombuffer(raw, dtype=dt, count=points)
        else:
            arr = np.frombuffer(raw, dtype=dt)
        x = arr[fields[ix]].astype(np.float32)
        y = arr[fields[iy]].astype(np.float32)
        z = arr[fields[iz]].astype(np.float32)
        return np.stack([x, y, z], axis=1)
    
def pcd_data_mode(pcd_path: Path) -> str:
    """Return data mode: ascii / binary / binary_compressed / unknown."""
    try:
        with open(pcd_path, "rb") as f:
            while True:
                line = f.readline()
                if not line:
                    return "unknown"
                ls = line.strip().lower()
                if ls.startswith(b"data"):
                    parts = ls.decode("utf-8", errors="ignore").split()
                    return parts[1] if len(parts) > 1 else "unknown"
    except Exception:
        return "unknown"


def radar_occ_from_json(
    radar_path: Path,
    x_min: float = 0.0,
    x_max: float = 30.0,
    y_abs: float = 10.0,
) -> int:
    """
    Compute a simple "ROI occupancy" score from Lantu radar .json.

    This dataset's radar json is NOT a simple {"points":[...]} format.
    It typically has:
        {"one_corner_radar":[{"target_data":[{target_cartesianCSYS_x, target_cartesianCSYS_y, extra_confidence, ...}, ...]}, ...]}

    Notes / heuristics:
    - Many entries are padding with sentinel coords (x=-409.6, y=-204.7, z=-50) and confidence=0.
    - We count only targets with extra_confidence>0 (or snr>0 as fallback), and valid coords.
    - ROI is forward (x in [x_min, x_max]) and lateral |y|<=y_abs by default.
      (y_abs must be wide enough; in your file y can be ~11m.)
    """
    try:
        with open(radar_path, "r", encoding="utf-8") as f:
            obj = json.load(f)
    except Exception:
        return 0

    def _is_sentinel(xx: float, yy: float) -> bool:
        return (abs(xx + 409.6) < 1e-3 and abs(yy + 204.7) < 1e-3)

    c = 0

    # --- Lantu format: one_corner_radar -> target_data
    if isinstance(obj, dict) and isinstance(obj.get("one_corner_radar", None), list):
        for sensor in obj["one_corner_radar"]:
            if not isinstance(sensor, dict):
                continue
            tlist = sensor.get("target_data", [])
            if not isinstance(tlist, list):
                continue
            for t in tlist:
                if not isinstance(t, dict):
                    continue
                x = t.get("target_cartesianCSYS_x", None)
                y = t.get("target_cartesianCSYS_y", None)
                if x is None or y is None:
                    continue
                try:
                    x = float(x); y = float(y)
                except Exception:
                    continue

                if _is_sentinel(x, y):
                    continue

                conf = t.get("extra_confidence", 0)
                snr = t.get("extra_snr", 0)
                try:
                    conf = float(conf)
                except Exception:
                    conf = 0.0
                try:
                    snr = float(snr)
                except Exception:
                    snr = 0.0

                # valid target
                if conf <= 0 and snr <= 0:
                    continue

                if (x_min <= x <= x_max) and (abs(y) <= y_abs):
                    c += 1
        return int(c)

    # --- Fallback: try common formats
    pts = None
    if isinstance(obj, dict):
        for k in ("points", "objects", "data"):
            if k in obj and isinstance(obj[k], list):
                pts = obj[k]
                break
    elif isinstance(obj, list):
        pts = obj

    if not pts:
        return 0

    for p in pts:
        if not isinstance(p, dict):
            continue
        x = p.get("x", p.get("X", p.get("pos_x", None)))
        y = p.get("y", p.get("Y", p.get("pos_y", None)))
        if x is None or y is None:
            continue
        try:
            x = float(x); y = float(y)
        except Exception:
            continue
        if (x_min <= x <= x_max) and (abs(y) <= y_abs):
            c += 1
    return int(c)


# --------------------------- ROI occupancy + pairing ---------------------------

def lidar_occ_from_pcd(pcd_path: Path, x_min=0.0, x_max=30.0, y_abs=10.0, z_min=-2.0, z_max=2.0):
    xyz = read_pcd_xyz(pcd_path)
    if xyz.shape[0] == 0:
        return 0
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    m = (x >= x_min) & (x <= x_max) & (np.abs(y) <= y_abs) & (z >= z_min) & (z <= z_max)
    return int(m.sum())

def safe_copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)

    if not src.exists():
        print(f"[WARN] src not exists: {src}")
        return False

   
    try:
        if src.resolve() == dst.resolve():
            return True
    except Exception:
        pass

    shutil.copy2(src, dst)

    # ---- LiDAR PCD sanity check  ----
    if dst.suffix.lower() == ".pcd":
        try:
           
            with open(dst, "rb") as f:
                head = f.read(512)
            if b"DATA" not in head and b"data" not in head:
                print(f"[ERROR] Broken PCD after copy (missing DATA): {dst}")
                return False
            # 闃叉 0 byte
            if dst.stat().st_size < 200:
                print(f"[ERROR] Broken PCD after copy (too small): {dst} size={dst.stat().st_size}")
                return False
        except Exception as e:
            print(f"[ERROR] Broken PCD after copy: {dst}, err={e}")
            return False

    return True

import numpy as np
from pathlib import Path

def _load_lidar_xyz(path: Path) -> np.ndarray:
    """
    Load lidar points as (N,3) xyz.
    - .bin: float32, commonly (N,5) or (N,4). We'll take first 3 dims.
    - .pcd: use read_pcd_xyz() (supports ASCII and most binary PCD; binary_compressed returns empty)
    """
    path = Path(path)
    suf = path.suffix.lower()

    if suf == ".bin":
        arr = np.fromfile(str(path), dtype=np.float32)
        if arr.size % 5 == 0:
            arr = arr.reshape(-1, 5)
        elif arr.size % 4 == 0:
            arr = arr.reshape(-1, 4)
        else:
            arr = arr.reshape(-1, 3)
        return arr[:, :3].astype(np.float32, copy=False)

    if suf == ".pcd":
      
        xyz = read_pcd_xyz(path)
        return xyz.astype(np.float32, copy=False)

    raise RuntimeError(f"Unsupported lidar format: {path}")



def _save_lidar_xyz_like(src_path: Path, xyz: np.ndarray, dst_path: Path) -> None:
    """
    Save xyz back in a minimal way:
    - .bin: save as (N,4) with intensity=0 (safe for nuScenes-like loaders that use first 3 dims)
    - .pcd: write ASCII xyz PCD (FIELDS x y z)
    """
    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    suf = dst_path.suffix.lower()
    if suf == ".bin":
        out = np.zeros((xyz.shape[0], 4), dtype=np.float32)
        out[:, :3] = xyz.astype(np.float32)
        out.tofile(str(dst_path))
        return

    if suf == ".pcd":
        xyz = xyz.astype(np.float32)
        header = "\n".join([
            "# .PCD v0.7 - Point Cloud Data file format",
            "VERSION 0.7",
            "FIELDS x y z",
            "SIZE 4 4 4",
            "TYPE F F F",
            "COUNT 1 1 1",
            f"WIDTH {xyz.shape[0]}",
            "HEIGHT 1",
            "VIEWPOINT 0 0 0 1 0 0 0",
            f"POINTS {xyz.shape[0]}",
            "DATA ascii",
        ]) + "\n"
        with open(dst_path, "w") as f:
            f.write(header)
            for p in xyz:
                f.write(f"{p[0]} {p[1]} {p[2]}\n")
        return

    raise RuntimeError(f"Unsupported lidar format for save: {dst_path}")


def lidar_roi_replace_attack(
    orig_src: Path,
    donor_src: Path,
    dst: Path,
    roi_params: dict,
    donor_keep_ratio: float = 0.3,
    keep_ratio: float = None, 
    seed: int = 0,
) -> bool:
  
    
  
    if keep_ratio is not None:
        donor_keep_ratio = keep_ratio

    try:
        orig_xyz = _load_lidar_xyz(orig_src)
        donor_xyz = _load_lidar_xyz(donor_src)

        x_min = roi_params["x_min"]; x_max = roi_params["x_max"]
        y_abs = roi_params["y_abs"]
        z_min = roi_params["z_min"]; z_max = roi_params["z_max"]

        def roi_mask(xyz):
            x = xyz[:, 0]; y = xyz[:, 1]; z = xyz[:, 2]
            return (x >= x_min) & (x <= x_max) & (np.abs(y) <= y_abs) & (z >= z_min) & (z <= z_max)

        m_orig = roi_mask(orig_xyz)
        m_donor = roi_mask(donor_xyz)

        orig_outside = orig_xyz[~m_orig]
        donor_roi = donor_xyz[m_donor]

        if donor_roi.shape[0] == 0:
           
            out_xyz = orig_outside
        else:
            rng = np.random.default_rng(seed)
            k = int(max(1, round(donor_keep_ratio * donor_roi.shape[0])))
            k = min(k, donor_roi.shape[0])
            idx = rng.choice(donor_roi.shape[0], size=k, replace=False)
            donor_keep = donor_roi[idx]
            out_xyz = np.concatenate([orig_outside, donor_keep], axis=0)

        _save_lidar_xyz_like(orig_src, out_xyz, dst)
        return True

    except Exception as e:
        print(f"[WARN] lidar_roi_replace_attack failed: {orig_src} <- {donor_src} | {e}")
        return False


def build_pairs(df, num_pairs, window_ms, extreme_q, cam_col, radar_col, lidar_col,clean_root, onset_k=0, timestamp_ms=2000, is_car_col="is_car"):
    """
    Build pairs with extreme A and nearest-in-window opposite B within same scene.
    Returns list of dicts for image/radar/lidar.
    If insufficient, caller may retry with larger window.
    """
    # globally determine score thresholds
    car_df = df[df[is_car_col]].copy()
    no_df = df[~df[is_car_col]].copy()
    if len(car_df) == 0 or len(no_df) == 0:
        return [], [], []

    car_thr = car_df['score'].quantile(1 - extreme_q)
    no_thr  = no_df['score'].quantile(extreme_q)

    car_top = car_df[car_df['score'] >= car_thr]
    no_bot  = no_df[no_df['score'] <= no_thr]

    # For logging
    return _pair_with_sets(df, car_top, no_bot, num_pairs, window_ms, cam_col, radar_col, lidar_col, clean_root,onset_k=onset_k, timestamp_ms=timestamp_ms), (car_thr, no_thr, len(car_top), len(no_bot))

# radar/lidar substitution
def apply_temporal_attack(
    pairs,
    clean_root,
    attack_root,
    df,
    A_key="A_radar",
    B_key="B_radar",
    attack_len=1,
    attack_gap_ms=2000,
    roi_params=None,
    lidar_keep_ratio=0.1,
    debug=3,
):
    
    import shutil
    from pathlib import Path

    df = df.sort_values(["scene_token", "timestamp"]).reset_index(drop=True)




    clean_root = Path(clean_root)
    attack_root = Path(attack_root)

    def norm_rel(p):
        p = str(p).replace("\\", "/")
        if p.startswith("/"):
            p = p[1:]
        return p

    def get_ts_ms(row):
        try:
            return int(row.get("timestamp", 0) or 0)  
        except Exception:
            return 0




    if "lidar" in A_key.lower():
        target_col = "lidar_path"
    elif "radar" in A_key.lower():
        target_col = "radar_path"
    else:
        raise ValueError(f"apply_temporal_attack: cannot infer target from A_key={A_key}")

   
    rel2idx = {}
    for i in range(len(df)):
        rel = norm_rel(df.iloc[i].get(target_col, ""))
        if rel:
            rel2idx.setdefault(rel, []).append(i)

    attacked_relpaths = set()

    
    for pi, pr in enumerate(pairs):
        A_rel = norm_rel(pr.get(A_key, ""))
        B_rel = norm_rel(pr.get(B_key, ""))

        if not A_rel or not B_rel:
            continue

       
        A_idxs = rel2idx.get(A_rel, [])
        if len(A_idxs) == 0:
            if pi < debug:
                print(f"[WARN] A_rel not found in val.csv for temporal expand: {A_rel}")
            continue

      
        A_idx = A_idxs[0]
        A_ts = get_ts_ms(df.iloc[A_idx])

      
        A_scene = df.iloc[A_idx].get("scene_token", "")
        selected = [A_idx]



        last_ts = A_ts
        j = A_idx + 1
        while j < len(df) and len(selected) < attack_len:
            ts = get_ts_ms(df.iloc[j])
            if df.iloc[j].get("scene_token", "") != A_scene:
                break
            if ts == 0:
                j += 1
                continue
            if ts - last_ts <= attack_gap_ms:
                selected.append(j)
                last_ts = ts
            else:
                break  

            j += 1

        if pi < debug:
            rels = [norm_rel(df.iloc[ii].get(target_col, "")) for ii in selected]
            tss  = [get_ts_ms(df.iloc[ii]) for ii in selected]
            gaps = [tss[i]-tss[i-1] for i in range(1, len(tss))]
            print(f"[DEBUG] selected={len(selected)} rels={rels[:3]}... gaps(ms)={gaps}")

     
        src = clean_root / B_rel

       
        for k, idx in enumerate(selected):
            dst_rel = norm_rel(df.iloc[idx].get(target_col, ""))
            if not dst_rel:
                continue

            dst = attack_root / dst_rel
            dst.parent.mkdir(parents=True, exist_ok=True)

            ok = True
            try:
                if "radar" in target_col:
                 
                    if not src.exists():
                        raise FileNotFoundError(str(src))
                    shutil.copy2(str(src), str(dst))
                else:
                   
                    ok = lidar_roi_replace_attack(
                        str(clean_root / dst_rel),
                        str(src),
                        str(dst),
                        roi_params=roi_params,
                        keep_ratio=lidar_keep_ratio,
                    )
            except Exception as e:
                ok = False
                if pi < debug:
                    print(f"[WARN] temporal_attack failed: {dst_rel} <- {B_rel} | {e}")

            if ok:
                attacked_relpaths.add(dst_rel)

        if pi < debug:
            print(f"[DEBUG] pair#{pi}: {A_rel} -> {attack_root / A_rel}")
            print(f"        donor(B)={B_rel}  src={src}")

    return sorted(attacked_relpaths)




def expand_image_pairs_to_sequence(df, pairs_image, cam_col, attack_len, attack_gap_ms=2000, seed=0, avoid_overlap=True, attack_strength_variation=True,tag="medium"):
    """
    pairs_image: list[dict] 每个元素至少包含 sample_token / attack_direction / cam_path
    return: expanded list[dict]，每个 onset 扩展为 attack_len 个“时间连续(间隔<=attack_gap_ms)”帧（包含 onset）
    同时可选 avoid_overlap=True：尽量避免不同 onset 的扩展序列重叠，让 unique attacked frames 更接近 num_pairs*attack_len
    """
    if attack_len <= 1:
        return pairs_image

    # 建索引：scene 内按 timestamp 排序（你的 val.csv 里 timestamp 本身就是 ms 级，前面 radar/lidar gaps(ms) 也是这么算的）
    df2 = df[['sample_token', 'scene_token', 'timestamp', cam_col]].copy()
    df2 = df2.sort_values(['scene_token', 'timestamp']).reset_index(drop=True)

    # scene -> list of indices
    scene_groups = {}
    for i, row in df2.iterrows():
        scene_groups.setdefault(row['scene_token'], []).append(i)

    # token -> (scene, pos_in_scene_list)
    token_pos = {}
    for scene, idx_list in scene_groups.items():
        for j, idx in enumerate(idx_list):
            tok = df2.loc[idx, 'sample_token']
            token_pos[tok] = (scene, j)

    # 为了减少 overlap：记录已经被选为 attacked 的 token
    used = set()

    # 为了让选择更随机可复现
    import random
    rng = random.Random(seed)
    onset_list = list(pairs_image)
    rng.shuffle(onset_list)

    expanded = []
    kept_onsets = 0

    for rec in onset_list:
        onset_tok = rec['sample_token']
        direction = rec.get('attack_direction', 'car_to_no')

        if onset_tok not in token_pos:
            continue
        scene, j = token_pos[onset_tok]
        idx_list = scene_groups[scene]

        # 需要 j..j+attack_len-1 都存在
        if j + attack_len > len(idx_list):
            continue

        # 取出这段序列并检查时间间隔
        seq = []
        ok = True
        prev_t = None
        for k in range(attack_len):
            idx = idx_list[j + k]
            tok_k = df2.loc[idx, 'sample_token']
            t_k = int(df2.loc[idx, 'timestamp'])
            cam_k = df2.loc[idx, cam_col]

            if prev_t is not None:
                if (t_k - prev_t) > int(attack_gap_ms):
                    ok = False
                    break
            prev_t = t_k
            seq.append((tok_k, cam_k))

        if not ok:
            continue

        # 避免不同 onset 的序列重叠（否则 unique attacked 可能仍然很小）
        if avoid_overlap:
            if any(tok in used for tok, _ in seq):
                continue

        # 通过检查：写入 expanded
        for k, (tok_k, cam_k) in enumerate(seq):
            # 计算攻击强度因子
            # 修复攻击强度计算
            if attack_strength_variation:
                # 根据tag调整基础强度
                base_strength = {
                    "mild": 0.3,
                    "medium": 0.6, 
                    "strong": 0.9
                }.get(tag, 1.0)  # tag通过参数传递
                
                # 随时间衰减
                decay_factor = max(0.3, 1.0 - (k / (attack_len * 2.0)))
                strength = base_strength * decay_factor
                strength = max(0.1, min(1.0, strength))
            else:
                strength = 1.0
            
            expanded.append({
                'sample_token': tok_k,
                'attack_direction': direction,
                'cam_src': cam_k,
                'cam_path': cam_k,
                'onset_token': onset_tok,
                'k': k,
                'attack_strength': float(strength),
                'attack_tag': tag  # 保存攻击强度标签
            })

    return expanded






def _pair_with_sets(df_all, car_top, no_bot, num_pairs, window_ms, cam_col, radar_col, lidar_col, clean_root, onset_k=0, timestamp_ms=2000,is_car_col = 'is_car'):

    # --- timestamp normalization (ms) ---
    if "timestamp_ms" not in df_all.columns:
        raise ValueError("timestamp_ms not found; please create it in main()")

    else:
        df_all['timestamp_ms'] = df_all['timestamp_ms'].astype('int64')

    # keep per-set timestamps too (avoid KeyError)
    if 'timestamp_ms' not in car_top.columns:
        car_top = car_top.merge(df_all[['sample_token','timestamp_ms']], on='sample_token', how='left')
    if 'timestamp_ms' not in no_bot.columns:
        no_bot = no_bot.merge(df_all[['sample_token','timestamp_ms']], on='sample_token', how='left')

    # index per scene for fast lookup
    pairs_image, pairs_radar, pairs_lidar = [], [], []

    need_each = num_pairs // 2
    got_inject = 0
    got_remove = 0

    # group by scene and keep arrays for time search
    scenes = {}
    for scene, dsc in df_all.groupby('scene_token'):
        dsc = dsc.sort_values('timestamp_ms').reset_index(drop=True)
        scenes[scene] = dsc

    idx_maps = {}
    for scene, scene_df in scenes.items():
        idx_maps[scene] = {str(scene_df.loc[i, 'sample_token']): i for i in range(len(scene_df))}

    def has_prev_k(scene_df, idx):
        if onset_k <= 0:
            return True
        if idx is None or idx < onset_k:
            return False
        # Require a continuous segment of length onset_k+1 ending at idx
        for j in range(idx - onset_k + 1, idx + 1):
            t0 = int(scene_df.loc[j-1, 'timestamp_ms'])
            t1 = int(scene_df.loc[j, 'timestamp_ms'])
            if (t1 - t0) > timestamp_ms:
                return False
        return True

    # helper: find nearest B in same scene within window among target_is_car
    def find_nearest(scene_df, tA, want_car):
        cand = scene_df[scene_df[is_car_col] == want_car]
        if len(cand) == 0:
            return None
        dt = (cand['timestamp_ms'] - tA).abs()
        within = cand[dt <= window_ms]
        if len(within) == 0:
            # fallback: choose a donor from any scene (still creates a semantic flip)
            global_cand = df_all[df_all['is_car'] == want_car]
            if len(global_cand) == 0:
                return None
            return global_cand.sample(1).iloc[0]
        j = (within['timestamp_ms'] - tA).abs().idxmin()
        return within.loc[j]

    # iterate A candidates in time order (per scene)
    # no_to_car: A from no_bot, B from is_car==True (any car, not necessarily top)
    for _, A in no_bot.sort_values(['scene_token','timestamp_ms']).iterrows():
        if got_inject >= need_each:
            break
        scene_df = scenes.get(A['scene_token'])
        if scene_df is None:
            continue
        idx = idx_maps.get(A['scene_token'], {}).get(str(A['sample_token']))
        if not has_prev_k(scene_df, idx):
            continue
        B = find_nearest(scene_df, int(A['timestamp_ms']), True)
        if B is None:
            continue
        pairs_image.append({
            'sample_token': A['sample_token'],
            'attack_direction': 'no_to_car',
            'cam_path': A[cam_col]
        })
        pairs_radar.append({'A_radar': A[radar_col], 'B_radar': B[radar_col]})
        A_l = Path(A[lidar_col]); B_l = Path(B[lidar_col])
        A_abs = A_l if A_l.is_absolute() else (clean_root / A_l)
        B_abs = B_l if B_l.is_absolute() else (clean_root / B_l)

        if pcd_data_mode(A_abs) == "binary_compressed":
            continue
        if pcd_data_mode(B_abs) == "binary_compressed":
            continue

        try:
            if read_pcd_xyz(A_abs).shape[0] < 50: 
                continue
            if read_pcd_xyz(B_abs).shape[0] < 50:
                continue
        except Exception:
            continue

        pairs_lidar.append({'A_lidar': A[lidar_col], 'B_lidar': B[lidar_col]})

        got_inject += 1

    # car_to_no: A from car_top, B from is_car==False (any no)
    for _, A in car_top.sort_values(['scene_token','timestamp_ms']).iterrows():
        if got_remove >= need_each:
            break
        scene_df = scenes.get(A['scene_token'])
        if scene_df is None:
            continue
        idx = idx_maps.get(A['scene_token'], {}).get(str(A['sample_token']))
        if not has_prev_k(scene_df, idx):
            continue
        B = find_nearest(scene_df, int(A['timestamp_ms']), False)
        if B is None:
            continue
        pairs_image.append({
            'sample_token': A['sample_token'],
            'attack_direction': 'car_to_no',
            'cam_path': A[cam_col]
        })
        pairs_radar.append({'A_radar': A[radar_col], 'B_radar': B[radar_col]})

        A_l = Path(A[lidar_col]); B_l = Path(B[lidar_col])
        A_abs = A_l if A_l.is_absolute() else (clean_root / A_l)
        B_abs = B_l if B_l.is_absolute() else (clean_root / B_l)

        
        if pcd_data_mode(A_abs) == "binary_compressed":
            continue
        if pcd_data_mode(B_abs) == "binary_compressed":
            continue

       
        try:
            if read_pcd_xyz(A_abs).shape[0] < 50:
                continue
            if read_pcd_xyz(B_abs).shape[0] < 50:
                continue
        except Exception:
            continue


        pairs_lidar.append({'A_lidar': A[lidar_col], 'B_lidar': B[lidar_col]})
        got_remove += 1

    # trim to requested num_pairs (if odd, keep first num_pairs)
    k = min(num_pairs, len(pairs_image))
    return pairs_image[:k], pairs_radar[:k], pairs_lidar[:k]


# --------------------------- main ---------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--val_csv', required=True)
    p.add_argument('--clean_root', required=True)
    p.add_argument('--attack_images_root', required=True)
    p.add_argument('--attack_radar_root', required=True)
    p.add_argument('--attack_lidar_root', required=True)
    p.add_argument('--out_dir', default='./pairs_out')
    p.add_argument('--edit_pack', default='./edit_pack')
    p.add_argument('--num_pairs', type=int, default=50)
    p.add_argument('--window_ms', type=int, default=40000)
    p.add_argument('--extreme_q', type=float, default=0.2)
    p.add_argument('--onset_k', type=int, default=0,
                   help='Onset attack constraint: require >=k previous frames in the same continuous segment for each attacked sample A (0=disable).')
    p.add_argument('--timestamp_ms', type=int, default=2000,
                   help='Max timestamp gap (ms) between consecutive frames to be treated as continuous for onset_k check.')
    p.add_argument('--cam_col', default='CAM_FRONT_path')
    p.add_argument('--radar_col', default='radar_path')
    p.add_argument('--lidar_col', default='lidar_path')
    p.add_argument('--image_mode', choices=['manual', 'occlusion'], default='manual')
    p.add_argument('--cache_dir', default='')
    # ROI params
    p.add_argument('--x_min', type=float, default=0.0)
    p.add_argument('--x_max', type=float, default=30.0)
    p.add_argument('--y_abs', type=float, default=10.0)
    p.add_argument('--z_min', type=float, default=-2.0)
    p.add_argument('--z_max', type=float, default=2.0)

    p.add_argument('--attack_len', type=int, default=3,
               help='Number of consecutive frames to apply attack (temporal consistency)')
    
    p.add_argument('--attack_gap_ms', type=int, default=2000,
               help='Max gap (ms) for temporal expansion in apply_temporal_attack() only.')
    p.add_argument('--seed', type=int, default=0, help='Random seed for pair sampling (reproducibility)')
    p.add_argument("--image_car_source", choices=["occ", "label"], default="occ")
    p.add_argument("--image_car_label_ids", type=str, default="0")  # 你之前就是 [0] 当 CAR
    p.add_argument('--img_timestamp_ms', type=int, default=None,
                    help='time step (ms) for image temporal expansion; default uses timestamp_ms')
    p.add_argument('--attack_tag', type=str, default='medium',
                   choices=['mild', 'medium', 'strong'],
                   help='Attack strength tag: mild(0.3), medium(0.6), strong(0.9)')





    return p.parse_args()

def main():
    args = parse_args()

    df = pd.read_csv(args.val_csv)
    for c in ['sample_token','scene_token','timestamp', args.cam_col, args.radar_col, args.lidar_col]:
        if c not in df.columns:
            raise ValueError(f"val.csv  {c}.{df.columns.tolist()}")

    df['timestamp'] = df['timestamp'].astype(int)

    ts = df["timestamp"].astype("int64")
    ts_med = int(ts.median())

    # 缁熶竴杞垚 ms
    if ts_med > 10**17:        
        df["timestamp_ms"] = ts // 1_000_000
    elif ts_med > 10**14:        
        df["timestamp_ms"] = ts // 1_000
    elif ts_med > 10**11:        
        df["timestamp_ms"] = ts
    else:                        
        df["timestamp_ms"] = ts * 1_000


    clean_root = Path(args.clean_root)
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)

    print('[INFO] Computing ROI occupancy for all samples (LiDAR .pcd + Radar .json)...')

    lidar_occ_list = []
    radar_occ_list = []

    for i, row in df.iterrows():
        lp = Path(row[args.lidar_col])
        rp = Path(row[args.radar_col])

        # resolve to absolute
        lidar_abs = lp if lp.is_absolute() else (clean_root / lp)
        radar_abs = rp if rp.is_absolute() else (clean_root / rp)

        # cache key
        key = None
        if cache_dir:
            key = f"{row['sample_token']}.npz"
            cache_file = cache_dir / key
            if cache_file.exists():
                z = np.load(cache_file)
                lidar_occ_list.append(int(z['lidar_occ']))
                radar_occ_list.append(int(z['radar_occ']))
                continue

        # lidar
        try:
            lo = lidar_occ_from_pcd(lidar_abs, args.x_min, args.x_max, args.y_abs, args.z_min, args.z_max)
        except Exception:
            lo = 0

        # radar (optional)
        try:
            ro = radar_occ_from_json(radar_abs, args.x_min, args.x_max, args.y_abs)
        except Exception:
            ro = 0

        lidar_occ_list.append(int(lo))
        radar_occ_list.append(int(ro))

        if cache_dir:
            np.savez_compressed(cache_file, lidar_occ=int(lo), radar_occ=int(ro))

    df['lidar_occ'] = lidar_occ_list
    df['radar_occ'] = radar_occ_list

    # score: primarily lidar_occ (radar too sparse; your stats show all 0)
    df['score'] = df['lidar_occ'].astype(float) + 0.1 * df['radar_occ'].astype(float)


    thr = float(df['score'].median())
    df['is_car'] = df['score'] > thr
    # 只给 image 用的 car/no-car 判别
    if args.image_car_source == "label":
        car_ids = set(int(x) for x in args.image_car_label_ids.split(",") if x.strip() != "")
        df["is_car_img"] = df["label_id"].astype(int).isin(car_ids)
    else:
        df["is_car_img"] = df["is_car"]
    car_n = int(df['is_car'].sum())
    no_n  = int((~df['is_car']).sum())

    print(f"[INFO] ROI-score threshold={thr:.3f} | car={car_n} | no_car={no_n}")
    print(f"[INFO] lidar_occ stats: min={int(df['lidar_occ'].min())} med={int(df['lidar_occ'].median())} max={int(df['lidar_occ'].max())}")
    print(f"[INFO] radar_occ stats: min={int(df['radar_occ'].min())} med={int(df['radar_occ'].median())} max={int(df['radar_occ'].max())}")



    # Try build pairs; if insufficient, relax window progressively
    window = int(args.window_ms)
    pairs_image = pairs_radar = pairs_lidar = []
    meta = None

    for attempt in range(4):
        (pairs_image, pairs_radar, pairs_lidar), meta = build_pairs(
            df, args.num_pairs, window, args.extreme_q, args.cam_col, args.radar_col, args.lidar_col,clean_root, onset_k=args.onset_k, timestamp_ms=args.timestamp_ms
        )
        car_thr, no_thr, car_top_n, no_bot_n = meta
        print(f"[INFO] attempt={attempt+1} window_ms={window} | car_top@{1-args.extreme_q:.0%} thr={car_thr:.1f} (n={car_top_n}) | no_bot@{args.extreme_q:.0%} thr={no_thr:.1f} (n={no_bot_n})")
        if len(pairs_image) >= args.num_pairs:
            break
        window *= 2

    if len(pairs_image) < args.num_pairs:
        print(f"[WARN] Only built {len(pairs_image)} pairs (requested {args.num_pairs}). "
              f"Consider increasing --window_ms (current tried up to {window//2}) or loosening --extreme_q (e.g. 0.3).")

    # Save CSVs
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(pairs_image).to_csv(out_dir / 'pairs_image_50.csv', index=False)
    pd.DataFrame(pairs_radar).to_csv(out_dir / 'pairs_radar_50.csv', index=False)
    pd.DataFrame(pairs_lidar).to_csv(out_dir / 'pairs_lidar_50.csv', index=False)

    print(f"[OK]  image targets: {len(pairs_image)}")
    print(f"[OK]  radar pairs:   {len(pairs_radar)}")
    print(f"[OK]  lidar pairs:   {len(pairs_lidar)}")

        # -----------------------------
    # Image temporal expansion (match radar/lidar attack_len behavior)
    # -----------------------------
    # Image temporal expansion
    pairs_image_onset = list(pairs_image)
    # For images, use a stricter max-gap to enforce true temporal continuity.
    img_step_ms = args.img_timestamp_ms if args.img_timestamp_ms is not None else args.timestamp_ms
    # tolerate up to 2x expected step (handles small jitter)
    img_gap_ms = int(img_step_ms * 2)

    pairs_image_seq = expand_image_pairs_to_sequence(
        df, pairs_image_onset, args.cam_col, args.attack_len,
        attack_gap_ms=img_gap_ms,
        seed=getattr(args, "seed", 0),
        avoid_overlap=True,   # <-- 建议先关掉，后面解释
        attack_strength_variation=True,  # 启用强度变化
        tag=args.attack_tag  # 传递攻击强度标签
    )

    # 2) 把每一帧的 cam_path 重写为唯一文件名（按 sample_token）
    # ✅ 保持使用 val.csv 里的真实相机路径（CAM_FRONT_path）
    #    不要重写为 images_seq/{sample_token}.jpg
    for r in pairs_image_seq:
        src_cam = r.get("cam_src", r["cam_path"])
        # 统一成 posix 风格路径
        src_cam = str(src_cam).replace("\\", "/")
        r["cam_src"] = src_cam
        r["cam_path"] = src_cam


        
        


    if len(pairs_image_seq) == 0:
        pairs_image_seq = pairs_image_onset

    # 保存 onset + expanded（注意：pairs_image_50.csv 写 expanded）
    pd.DataFrame(pairs_image_onset).to_csv(out_dir / 'pairs_image_onset.csv', index=False)
    pd.DataFrame(pairs_image_seq).to_csv(out_dir / 'pairs_image_50.csv', index=False)
    print(f"[INFO][IMG] onset={len(pairs_image_onset)} | expanded={len(pairs_image_seq)} (attack_len={args.attack_len})")

    # Save attacked_image_relpaths.csv for strict_attack in attack_eval
    img_rels = []
    for r in pairs_image_seq:
        rel = str(r["cam_path"]).replace("\\", "/")
        img_rels.append(rel)
    pd.Series(img_rels, name="relpath").to_csv(out_dir / "attacked_image_relpaths.csv", index=False)
    print("dup =", len(img_rels) - len(set(img_rels)))
    print(f"[saved] attacked_image_relpaths.csv -> {out_dir/'attacked_image_relpaths.csv'} | n={len(set(img_rels))}")


    # Pack images for manual edit + do radar/lidar substitution
    edit_pack = Path(args.edit_pack); edit_pack.mkdir(parents=True, exist_ok=True)
    img_pack = edit_pack / 'images'; img_pack.mkdir(parents=True, exist_ok=True)

    attack_img_root = Path(args.attack_images_root)
    attack_rad_root = Path(args.attack_radar_root)
    attack_lid_root = Path(args.attack_lidar_root)

    todo = []
    for r in pairs_image_seq:
        cam_rel = Path(r["cam_path"])            # unique: images_seq/{token}.jpg
        cam_src = Path(r.get("cam_src", r["cam_path"]))  # original source in clean_root

        src = cam_src if cam_src.is_absolute() else (clean_root / cam_src)
        dst = img_pack / cam_rel
        safe_copy(src, dst)

        todo.append({
            "attack_direction": r["attack_direction"],
            "edit_this": str(dst),
            "overwrite_to": str(attack_img_root / cam_rel),
            "relpath": str(cam_rel),             # 建议加上，auto_image_attack 会更稳
            "sample_token": r.get("sample_token", ""),
            "onset_token": r.get("onset_token", ""),
            "k": r.get("k", -1),
            "attack_strength": r.get("attack_strength", 1.0),  # 添加攻击强度
            "attack_tag": r.get("attack_tag", "medium"),      # 添加攻击标签
        })

    pd.DataFrame(todo).to_csv(edit_pack / 'todo_image_edit.csv', index=False)
    print(f"[OK]  {len(todo)}  {img_pack}")



    # radar
    radar_attacked = apply_temporal_attack(
        pairs_radar,
        clean_root=args.clean_root,
        attack_root=args.attack_radar_root,
        df=df,
        A_key="A_radar",
        B_key="B_radar",
        attack_len=args.attack_len,
        attack_gap_ms=args.attack_gap_ms,
        roi_params=None,
        lidar_keep_ratio=0.1,
        debug=3,
    )

    

    os.makedirs(args.out_dir, exist_ok=True)
    pd.DataFrame({"relpath": radar_attacked}).to_csv(
        os.path.join(args.out_dir, "attacked_radar_relpaths.csv"), index=False
    )

    print(f"[OK]  {args.attack_radar_root}  radar  (len={len(radar_attacked)}, attack_len={args.attack_len})")
    print(f"[saved] attacked_radar_relpaths.csv -> {os.path.join(args.out_dir, 'attacked_radar_relpaths.csv')}")

    # lidar
    roi_params = dict(
        x_min=args.x_min, x_max=args.x_max,
        y_abs=args.y_abs,
        z_min=args.z_min, z_max=args.z_max,
    )

    lidar_attacked = apply_temporal_attack(
        pairs_lidar,
        clean_root=args.clean_root,
        attack_root=args.attack_lidar_root,
        df=df,
        A_key="A_lidar",
        B_key="B_lidar",
        attack_len=args.attack_len,
        attack_gap_ms=args.attack_gap_ms,

        roi_params=roi_params,
        lidar_keep_ratio=0.1,
        debug=3,
    )

    os.makedirs(args.out_dir, exist_ok=True)
    pd.DataFrame({"relpath": lidar_attacked}).to_csv(
        os.path.join(args.out_dir, "attacked_lidar_relpaths.csv"), index=False
    )

    print(f"[OK]  {args.attack_lidar_root}  lidar  (len={len(lidar_attacked)}, attack_len={args.attack_len})")
    print(f"[saved] attacked_lidar_relpaths.csv -> {os.path.join(args.out_dir, 'attacked_lidar_relpaths.csv')}")






   

    print(f"[saved] pairs CSVs under: {out_dir}")
    print(f"[saved] todo_image_edit.csv under: {edit_pack}")

    # Save attacked image relpaths for attack_eval --strict_attack
    img_rels = sorted({str(Path(r['cam_path'])) for r in pairs_image_seq})
    pd.DataFrame({"relpath": img_rels}).to_csv(out_dir / "attacked_image_relpaths.csv", index=False)
    print(f"[saved] attacked_image_relpaths.csv -> {out_dir / 'attacked_image_relpaths.csv'} | n={len(img_rels)}")


if __name__ == '__main__':
    main()