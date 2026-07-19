import os
import csv
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from pathlib import Path

# Optional: use nuscenes-devkit for robust .pcd parsing (binary_compressed)
try:
    from nuscenes.utils.data_classes import RadarPointCloud as _NuScenesRadarPC
    from nuscenes.utils.data_classes import LidarPointCloud as _NuScenesLidarPC
    _HAS_NUSC_DEVKIT = True
except Exception:
    _HAS_NUSC_DEVKIT = False

CAMERA_CHANNELS = [
    "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
    "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT",
]
RADAR_CHANNELS = [
    "RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT",
    "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT"
]

class NuScenesDataset(Dataset):
    """
    CSV-only dataset with RADAR support:
      - Reads absolute paths for LIDAR / 6 cameras / 5 radars directly from CSV.
      - Uses nuscenes-devkit to read .pcd (binary_compressed) if available; falls back to zeros if not.
      - Keeps variable-length LiDAR/Radar for compatibility with existing training code.
    """
    def __init__(self, data_root, mode='train', fps=3, max_cameras=None, debug=False,attack_target=None,attack_map=None,attacked_relpaths=None,clean_root=None,strict_attack=False,):
        super().__init__()
        self.data_root = Path(data_root)
        self.clean_root = Path(clean_root) if clean_root else None
        self.attack_map = attack_map if attack_map else {}
        self.attack_target = attack_target
        self.debug = debug

        # ---- attack states (align with LantuDataset) ----
        if attack_target is None:
            self.attack_target = ""
            self.attack_targets = []
        elif isinstance(attack_target, str):
            self.attack_target = attack_target
            self.attack_targets = [s.strip().lower() for s in attack_target.split(",") if s.strip()]
        else:
            self.attack_target = str(attack_target)
            self.attack_targets = [str(s).strip().lower() for s in attack_target if str(s).strip()]

        self.attacked_relpaths = set()
        if attacked_relpaths:
            for p in attacked_relpaths:
                k = self._norm_relpath(p)
                if k:
                    self.attacked_relpaths.add(k)

        self.strict_attack = bool(strict_attack)

        if self.attack_map:
            print(f"[NuScenesDataset] attack_target={self.attack_target}, attack_map size={len(self.attack_map)}")


        # 根据 max_cameras 限制使用的相机
        available_cams = CAMERA_CHANNELS[:]
        if self.max_cameras is not None:
            available_cams = available_cams[:self.max_cameras]
        
        self.fixed_cams = available_cams[:self.fps]
        
        # 修正 CSV 路径
        self.csv_path = self.data_root / f"{mode}.csv"
        if not self.csv_path.exists():
            # 尝试在 processed_nuscenes 子目录中查找
            alt_path = self.data_root / "processed_nuscenes" / f"{mode}.csv"
            if alt_path.exists():
                self.csv_path = alt_path
            else:
                raise FileNotFoundError(f"CSV not found: {self.csv_path} or {alt_path}")

        self.rows = self._load_csv(self.csv_path)
        self._print_stats()

        # 图像变换
        if self.mode == 'train':
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(224),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
            ])

        self._warned_no_nusc = False  # print once if missing devkit and .pcd encountered

    def _norm_relpath(self, p: str) -> str:
        if not p:
            return ""
        return str(p).replace("\\", "/").replace("//", "/").strip().lstrip("./")

    def _resolve_path(self, rel_or_abs: str, allow_clean_fallback: bool = True) -> Path:
        if not rel_or_abs:
            return Path("")
        p = Path(str(rel_or_abs))
        if p.is_absolute():
            return p

        p_data = self.data_root / rel_or_abs
        if p_data.exists():
            return p_data

        if allow_clean_fallback and (self.clean_root is not None):
            p_clean = self.clean_root / rel_or_abs
            if p_clean.exists():
                return p_clean

        return p_data





    def _load_csv(self, path):
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(r)
        return rows

    @staticmethod
    def _safe_open_image(path: str):
        if not path or not os.path.exists(path):
            return Image.new('RGB', (224, 224), color='black')
        try:
            return Image.open(path).convert('RGB')
        except Exception:
            return Image.new('RGB', (224, 224), color='black')

    def _print_stats(self):
        from collections import Counter
        cnt = Counter([r.get("label_name", r.get("label_id", "unknown")) for r in self.rows])
        empty = 0
        for r in self.rows:
            has_lidar = bool(r.get("lidar_path", ""))
            has_cam = any(bool(r.get(c, "")) for c in CAMERA_CHANNELS)
            has_rad = any(bool(r.get(rr, "")) for rr in RADAR_CHANNELS)
            if (not has_lidar) and (not has_cam) and (not has_rad):
                empty += 1
        
        print(f"[{self.mode}] samples: {len(self.rows)} | labels={dict(cnt)} | empty_paths={empty}")

    def __len__(self):
        return len(self.rows)

    # ----- Readers -----
    def _read_lidar(self, path):
        if not path:
            return np.zeros((0,4), dtype=np.float32)
        
        full_path = self._resolve_path(path)
        if not full_path.exists():
            return np.zeros((0,4), dtype=np.float32)
    
        # 专门处理 nuscenes 的 .pcd.bin 文件
        if str(full_path).endswith('.bin') or str(full_path).endswith('.pcd.bin'):
            try:
                # nuscenes LiDAR 数据是 float32，每个点5个值 (x, y, z, intensity, ring_index)
                scan = np.fromfile(str(full_path), dtype=np.float32)
                if len(scan) % 5 != 0:
                    # 如果数据长度不是5的倍数，可能是损坏的文件
                    if self.debug:
                        print(f"[Warning] LiDAR file {full_path} has irregular size: {len(scan)} bytes")
                    return np.zeros((0,4), dtype=np.float32)
                
                points = scan.reshape((-1, 5))[:, :4]  # 取前4列 (x, y, z, intensity)
                
                # Light radius clip (<80m)
                if points.shape[0] > 0:
                    r2 = points[:,0]**2 + points[:,1]**2
                    points = points[r2 < (80.0**2)]
                return points.astype(np.float32)
            except Exception as e:
                if self.debug:
                    print(f"[Error] Failed to read LiDAR file {full_path}: {e}")
                return np.zeros((0,4), dtype=np.float32)
        else:
            # 其他格式暂时返回空
            return np.zeros((0,4), dtype=np.float32)

    def _read_radar(self, path):
        if not path:
            return np.zeros((0,6), dtype=np.float32)
        
        full_path = self._resolve_path(path)
        if not full_path.exists():
            return np.zeros((0,6), dtype=np.float32)
        
        ext = os.path.splitext(str(full_path))[1].lower()

        # Prefer nuscenes-devkit for .pcd (handles DATA binary_compressed)
        if ext == '.pcd':
            if _HAS_NUSC_DEVKIT:
                try:
                    pc = _NuScenesRadarPC.from_file(str(full_path))  # points: (18, N)
                    P = pc.points.T  # (N, 18)
                    # Use compensated velocities if available, else raw
                    # Index layout (nuScenes): 0:x,1:y,2:z,3:dyn_prop,4:id,5:rcs,
                    # 6:vx,7:vy,8:vz, 9:vx_comp,10:vy_comp,11:vz_comp, ...
                    x, y, z = P[:,0], P[:,1], P[:,2]
                    rcs = P[:,5] if P.shape[1] > 5 else np.zeros(P.shape[0], np.float32)
                    if P.shape[1] > 11:
                        vx, vy = P[:,9], P[:,10]  # compensated
                    elif P.shape[1] > 7:
                        vx, vy = P[:,6], P[:,7]
                    else:
                        vx = vy = np.zeros(P.shape[0], np.float32)
                    out = np.stack([x, y, z, vx, vy, rcs], axis=1).astype(np.float32)
                    # Light radius clip
                    r2 = out[:,0]**2 + out[:,1]**2
                    out = out[r2 < (80.0**2)]
                    return out
                except Exception as e:
                    if self.debug:
                        print(f"[Error] Failed to read radar .pcd {full_path}: {e}")
                    return np.zeros((0,6), dtype=np.float32)
            else:
                if not self._warned_no_nusc:
                    print("[warn] nuscenes-devkit not found; RADAR .pcd will be empty. "
                          "Install via `pip install nuscenes-devkit` to enable radar parsing.")
                    self._warned_no_nusc = True
                return np.zeros((0,6), dtype=np.float32)

        # 其他格式暂时返回空
        return np.zeros((0,6), dtype=np.float32)

    def __getitem__(self, idx):
        row = self.samples[idx]  # 或你自己的记录对象

        # ===== 1) 从CSV/记录里取基础字段（按你实际列名改）=====
        sample_token = str(row.get("sample_token", ""))
        scene_token = str(row.get("scene_token", ""))
        timestamp = row.get("timestamp", "")

        # 常见列名兼容：你按自己 CSV 最终确认
        lidar_rel = row.get("lidar_rel", row.get("lidar_path", row.get("lidar", "")))
        radar_rel = row.get("radar_rel", row.get("radar_path", row.get("radar", "")))
        cam_rel = row.get("cam_rel", row.get("cam_path", row.get("image_path", row.get("image", ""))))

        lidar_rel = self._norm_relpath(lidar_rel)
        radar_rel = self._norm_relpath(radar_rel)
        cam_rel = self._norm_relpath(cam_rel)

        # ===== 2) 攻击命中判定（支持多模态 attack_target）=====
        targets = set(self.attack_targets)  # e.g. {"lidar","radar"}
        is_attacked = False
        hit_keys = []  # list[(modality, relkey)]

        if ("lidar" in targets) and lidar_rel:
            if (lidar_rel in self.attacked_relpaths) or (self.attack_map and lidar_rel in self.attack_map):
                is_attacked = True
                hit_keys.append(("lidar", lidar_rel))

        if ("radar" in targets) and radar_rel:
            if (radar_rel in self.attacked_relpaths) or (self.attack_map and radar_rel in self.attack_map):
                is_attacked = True
                hit_keys.append(("radar", radar_rel))

        if ("image" in targets) and cam_rel:
            if (cam_rel in self.attacked_relpaths) or (self.attack_map and cam_rel in self.attack_map):
                is_attacked = True
                hit_keys.append(("image", cam_rel))

        # ===== 3) 若命中攻击样本，按 attack_map 替换 relpath =====
        lidar_path = lidar_rel
        radar_path = radar_rel
        cam_path = cam_rel

        if is_attacked and self.attack_map:
            for m, k in hit_keys:
                mapped = self.attack_map.get(k, None)
                if not mapped:
                    continue
                mapped = self._norm_relpath(mapped)
                cand = self.data_root / mapped
                if cand.exists():
                    if m == "lidar":
                        lidar_path = mapped
                    elif m == "radar":
                        radar_path = mapped
                    elif m == "image":
                        cam_path = mapped

        # ===== 4) strict_attack: 攻击模态命中时禁止clean fallback =====
        strict_now = self.strict_attack and bool(is_attacked)
        lidar_allow_fb = not (strict_now and ("lidar" in targets))
        radar_allow_fb = not (strict_now and ("radar" in targets))
        cam_allow_fb = not (strict_now and ("image" in targets))

        # ===== 5) 读取三模态 =====
        lidar_abs = self._resolve_path(lidar_path, allow_clean_fallback=lidar_allow_fb)
        radar_abs = self._resolve_path(radar_path, allow_clean_fallback=radar_allow_fb)
        cam_abs = self._resolve_path(cam_path, allow_clean_fallback=cam_allow_fb)

        lidar = self._load_lidar(lidar_abs)
        radar = self._load_radar(radar_abs)
        image = self._load_image(cam_abs)
        label = self._load_label(row)

        # ===== 6) 返回meta（eval会用）=====
        meta = {
            "idx": idx,
            "sample_token": sample_token,
            "scene_token": scene_token,
            "timestamp": timestamp,
            "lidar_rel": lidar_rel,
            "radar_rel": radar_rel,
            "cam_rel": cam_rel,
            "lidar_path": lidar_path,
            "radar_path": radar_path,
            "cam_path": cam_path,
            "is_attacked": bool(is_attacked),
            "attack_target": self.attack_target,
        }

        return lidar, radar, image, label, meta



    @staticmethod
    def custom_collate_fn(batch):
        # batch item: (lidar, radar, image, label, meta)
        lidar_batch, radar_batch, image_batch, label_batch, meta_batch = zip(*batch)
        return (
            list(lidar_batch),
            list(radar_batch),
            torch.stack(list(image_batch), 0),
            torch.stack(list(label_batch), 0),
            list(meta_batch),
        )


def get_nuscenes_dataset(data_root, mode='train', fps=3, max_cameras=None, debug=False):
    return NuScenesDataset(data_root, mode, fps, max_cameras, debug)

__all__ = ['NuScenesDataset', 'get_nuscenes_dataset']