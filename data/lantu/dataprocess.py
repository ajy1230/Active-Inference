# dataprocess.py
# 蓝途数据集样本构建（仅生成 calib JSON）+ 智能时间戳单位自适应 + 保留全部样本（即使无 LiDAR）

import os
import json
import shutil
from pathlib import Path

MATCH_TOLERANCE_MS = 500  # 匹配容差（毫秒）
LANTU_ROOT = "/home/datacenter/an/20241227-120225_91vp/sampled_data"
OUTPUT_DIR = "/home/datacenter/an/20241227-120225_91vp/processed_lantu"

ALL_CAMERA_CHANNELS = [
    'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
    'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'
]


# ---------------- 时间戳工具 ----------------
def extract_timestamp_from_filename(filename):
    """从文件名中提取时间戳（支持 frame-xxx_xxx.jpg 等格式）"""
    stem = Path(filename).stem
    if stem.startswith('frame-') and '_' in stem:
        return stem.split('_')[-1]
    return stem


def normalize_timestamp(ts):
    """自动将 16 位（微秒）或 13 位（毫秒）时间戳统一转换为毫秒字符串"""
    s = str(ts)
    try:
        val = int(s)
        if val > 1e15:  # 微秒级，如 1735272158200039
            return str(val // 1000)
        elif val > 1e12:  # 毫秒级，如 1735273341486
            return str(val)
        else:  # 秒级等异常情况
            return str(val * 1000)
    except Exception:
        return s


def find_best_timestamp_match(target_ts, candidates, tolerance=MATCH_TOLERANCE_MS):
    """根据毫秒时间戳匹配最接近的样本"""
    try:
        target = int(normalize_timestamp(target_ts))
    except ValueError:
        return None, None

    best, mindiff = None, float('inf')
    for ts in candidates:
        try:
            diff = abs(int(normalize_timestamp(ts)) - target)
            if diff < mindiff and diff <= tolerance:
                best, mindiff = ts, diff
        except Exception:
            continue
    return best, mindiff if best else None


# ---------------- 主逻辑 ----------------
def create_multi_camera_sample_mapping():
    print("=== 蓝途数据集样本构建（智能时间戳匹配 + 保留所有样本版）===")
    root = Path(LANTU_ROOT)
    out_root = Path(OUTPUT_DIR)
    calib_dir = out_root / "calib"
    calib_dir.mkdir(parents=True, exist_ok=True)

    # 1️⃣ 收集图像
    img_dir = root / "images"
    img_files = list(img_dir.glob("*.jpg")) if img_dir.exists() else []
    print(f"图像文件数: {len(img_files)}")

    samples = {}
    for f in img_files:
        ts = extract_timestamp_from_filename(f.name)
        samples[ts] = {
            "sample_token": ts,
            "timestamp": ts,
            "scene_token": f"scene_{ts[:6]}",
            "images": {"CAM_FRONT": str(f.relative_to(root))},
            "lidar_path": "",
            "radar_paths": {},
            "calib": {}
        }

    # 2️⃣ 匹配 LiDAR
    lidar_dir = root / "lidar"
    lidar_files = list(lidar_dir.glob("*.pcd")) if lidar_dir.exists() else []
    print(f"匹配 LiDAR 文件数: {len(lidar_files)}")

    if lidar_files:
        lidar_example = lidar_files[0].stem
        lidar_is_micro = len(str(lidar_example)) > 13
        print(f"LiDAR 时间戳格式检测: {'微秒(μs)' if lidar_is_micro else '毫秒(ms)'}")

    matched_lidar = 0
    unmatched_lidar = []
    for lf in lidar_files:
        ts = extract_timestamp_from_filename(lf.name)
        match, diff = find_best_timestamp_match(ts, list(samples.keys()))
        if match:
            samples[match]["lidar_path"] = str(lf.relative_to(root))
            matched_lidar += 1
        else:
            unmatched_lidar.append(ts)
    print(f"✅ LiDAR 匹配成功: {matched_lidar}/{len(lidar_files)}")

    if unmatched_lidar:
        print(f"❌ 未匹配 LiDAR 文件数: {len(unmatched_lidar)}")
        for t in unmatched_lidar[:5]:
            print(f"  示例未匹配时间戳: {t}")

    # 3️⃣ 匹配 Radar
    radar_dir = root / "radar"
    radar_files = list(radar_dir.glob("*.json")) if radar_dir.exists() else []
    print(f"匹配 Radar 文件数: {len(radar_files)}")

    if radar_files:
        radar_example = radar_files[0].stem
        radar_is_micro = len(str(radar_example)) > 13
        print(f"Radar 时间戳格式检测: {'微秒(μs)' if radar_is_micro else '毫秒(ms)'}")

    matched_radar = 0
    unmatched_radar = []
    for rf in radar_files:
        ts = extract_timestamp_from_filename(rf.name)
        match, diff = find_best_timestamp_match(ts, list(samples.keys()))
        if match:
            samples[match]["radar_paths"]["RADAR_FRONT"] = str(rf.relative_to(root))
            matched_radar += 1
        else:
            unmatched_radar.append(ts)
    print(f"✅ Radar 匹配成功: {matched_radar}/{len(radar_files)}")

    if unmatched_radar:
        print(f"❌ 未匹配 Radar 文件数: {len(unmatched_radar)}")
        for t in unmatched_radar[:5]:
            print(f"  示例未匹配时间戳: {t}")

    # 4️⃣ 打印哪些图像缺少 LiDAR（但保留它们）
    missing_lidar = [sid for sid, sdata in samples.items() if not sdata.get("lidar_path")]
    if missing_lidar:
        print(f"⚠️ 缺少 LiDAR 的样本: {len(missing_lidar)}")
        for t in missing_lidar[:5]:
            print(f"  示例无LiDAR样本: {t}")

    # 🚫 不再过滤任何样本，全部保留
    print(f"✅ 保留所有 {len(samples)} 个样本（包括无 LiDAR / Radar）")

    # 5️⃣ 写出 calib JSON
    print(f"生成 {len(samples)} 个 calib JSON 文件...")
    for sid, sdata in samples.items():
        with open(calib_dir / f"{sid}.json", "w", encoding="utf-8") as f:
            json.dump(sdata, f, ensure_ascii=False, indent=2)
    print(f"✅ calib 文件已保存至: {calib_dir}")

    # 6️⃣ 复制数据文件
    print("\n复制文件到 processed_lantu 目录...")
    for sub in ["images", "lidar", "radar"]:
        src_dir = root / sub
        dst_dir = out_root / sub
        dst_dir.mkdir(exist_ok=True)
        if src_dir.exists():
            for f in src_dir.glob("*.*"):
                dst = dst_dir / f.name
                if not dst.exists():
                    shutil.copy2(f, dst)
    print("✅ 文件复制完成")

    print(f"\n处理完成！样本总数: {len(samples)}")
    print(f"输出目录: {OUTPUT_DIR}")
    return samples


def main():
    create_multi_camera_sample_mapping()


if __name__ == "__main__":
    main()
