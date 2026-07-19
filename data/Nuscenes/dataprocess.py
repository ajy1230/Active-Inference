# extract_nuscenes_data.py
# 提取 NuScenes mini 数据集中每一帧的图像、LiDAR、Radar点云和标定信息

import os
import json
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud, RadarPointCloud
import numpy as np
from PIL import Image
import shutil

# 配置
NUSCENES_ROOT = "/root/autodl-tmp/nuScenes"  # 修改为你的NuScenes mini数据路径
OUTPUT_DIR = "/root/autodl-tmp/nuScenes/processed_nuscenes"
CAMERA_CHANNELS = [
    'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
    'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'
]
RADAR_CHANNELS = [
    'RADAR_FRONT', 'RADAR_FRONT_LEFT', 'RADAR_FRONT_RIGHT',
    'RADAR_BACK_LEFT', 'RADAR_BACK_RIGHT'
]

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "lidar"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "radar"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "calib"), exist_ok=True)
for cam in CAMERA_CHANNELS:
    os.makedirs(os.path.join(OUTPUT_DIR, "images", cam), exist_ok=True)

# 初始化NuScenes对象
nusc = NuScenes(version='v1.0-trainval', dataroot=NUSCENES_ROOT, verbose=True)

# 遍历所有sample帧
for sample in nusc.sample:
    sample_token = sample['token']
    sample_data = {
        "images": {},
        "lidar_path": None,
        "radar_paths": {},
        "calib": {}
    }

    # 保存6个摄像头图像及标定
    for cam in CAMERA_CHANNELS:
        cam_token = sample['data'][cam]
        cam_data = nusc.get('sample_data', cam_token)
        src_img_path = os.path.join(nusc.dataroot, cam_data['filename'])
        dst_img_path = os.path.join(OUTPUT_DIR, "images", cam, f"{sample_token}.jpg")
        shutil.copy(src_img_path, dst_img_path)
        sample_data["images"][cam] = dst_img_path

        cs_record = nusc.get('calibrated_sensor', cam_data['calibrated_sensor_token'])
        pose_record = nusc.get('ego_pose', cam_data['ego_pose_token'])
        sample_data['calib'][cam] = {
            "camera_intrinsic": cs_record['camera_intrinsic'],
            "sensor2ego": {
                "translation": cs_record['translation'],
                "rotation": cs_record['rotation']
            },
            "ego2global": {
                "translation": pose_record['translation'],
                "rotation": pose_record['rotation']
            }
        }

    # LiDAR 点云保存
    lidar_token = sample['data']['LIDAR_TOP']
    lidar_data = nusc.get('sample_data', lidar_token)
    lidar_path = os.path.join(nusc.dataroot, lidar_data['filename'])
    dst_lidar_path = os.path.join(OUTPUT_DIR, "lidar", f"{sample_token}.bin")
    pc = LidarPointCloud.from_file(lidar_path)
    pc.points.T.astype(np.float32).tofile(dst_lidar_path)
    sample_data["lidar_path"] = dst_lidar_path

    # Radar 点云保存（多个方向）
    for radar in RADAR_CHANNELS:
        radar_token = sample['data'][radar]
        radar_data = nusc.get('sample_data', radar_token)
        radar_path = os.path.join(nusc.dataroot, radar_data['filename'])
        dst_radar_path = os.path.join(OUTPUT_DIR, "radar", f"{sample_token}_{radar}.bin")
        pc = RadarPointCloud.from_file(radar_path)
        pc.points.T.astype(np.float32).tofile(dst_radar_path)
        sample_data["radar_paths"][radar] = dst_radar_path

    # 保存该sample信息为JSON
    with open(os.path.join(OUTPUT_DIR, "calib", f"{sample_token}.json"), 'w') as f:
        json.dump(sample_data, f, indent=4)

print("数据提取完成，保存在:", OUTPUT_DIR)
