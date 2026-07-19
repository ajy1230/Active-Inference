# LantuDataset.py
import os
import csv
import json
import numpy as np
from pathlib import Path
from typing import Dict

try:
    import open3d as o3d
    _HAS_OPEN3D = True
except ImportError:
    _HAS_OPEN3D = False
    print("Warning: open3d not installed, cannot read binary PCD files")
    print("Please run: pip install open3d")

from typing import TYPE_CHECKING, List, Dict, Any, Optional, Tuple
if TYPE_CHECKING:
    import torch
    from torch.utils.data import Dataset
    from torchvision import transforms
    from PIL import Image, ImageOps
else:
    try:
        import torch
        from torch.utils.data import Dataset
        from torchvision import transforms
        from PIL import Image, ImageOps
    except ImportError as e:
        print(f"Import warning: {e}")

# ===== 新增：相机优先级（前向优先）=====
PREFERRED_CAMS_ORDER = [
    "CAM_FRONT_path",
    "CAM_FRONT_LEFT_path", "CAM_FRONT_RIGHT_path",
    "CAM_BACK_path",
    "CAM_BACK_LEFT_path", "CAM_BACK_RIGHT_path"
]

class LantuDataset(Dataset):
    """
    Lantu Dataset Adapter - Dynamic CSV Structure Reading
    （增强版：更强图像增强 + 统一相机优先级排序）
    """
    def __init__(
        self,
        data_root: str,
        mode: str = 'train',
        fps: int = 1,
        max_cameras: Optional[int] = None,
        debug: bool = False,
        attack_map: Optional[Dict[str, str]] = None,
        attack_target: str = "radar",
        attacked_relpaths: Optional[set] = None,
        clean_root: Optional[str] = None,
        strict_attack: bool = False,
    ):
        super().__init__()
        self.data_root = Path(data_root)
        self.clean_root = Path(clean_root) if clean_root else None

        self.mode = mode
        self.fps = fps
        self.max_cameras = max_cameras
        self.debug = debug

        self.attack_map = attack_map if attack_map else {}
        self.attack_target = attack_target

        # 兼容 "radar,lidar" 这种写法
        # 兼容 "radar,lidar" / None
        if attack_target is None:
            self.attack_target = ""          # 或者 "none"
            self.attack_targets = []
        elif isinstance(attack_target, str):
            self.attack_target = attack_target
            self.attack_targets = [s.strip() for s in attack_target.split(",") if s.strip()]
        else:
            self.attack_target = str(attack_target)
            self.attack_targets = list(attack_target)


        # attacked_relpaths：用于 attack_len 扩展后的“真正被改过的帧”
        self.attacked_relpaths = set()
        if attacked_relpaths:
            for p in attacked_relpaths:
                k = self._norm_relpath(p)
                if k:
                    self.attacked_relpaths.add(k)

        if self.attack_map:
            print(f"[LantuDataset] Attack target: {self.attack_target}, Attack map size: {len(self.attack_map)}")

        self.csv_path = self.data_root / f"{mode}.csv"
        if not self.csv_path.exists():
            raise FileNotFoundError(f"CSV not found: {self.csv_path}")

        self.rows = self._load_csv(self.csv_path)

        # val/test 时按 scene+timestamp 排序（保证 paired zip 对齐）
        if self.mode in ["val", "test"]:
            if len(self.rows) > 0 and ("timestamp" in self.rows[0]):
                def _key(r):
                    scene = r.get("scene_token", "")
                    ts = int(r.get("timestamp", 0) or 0)
                    return (scene, ts)
                self.rows = sorted(self.rows, key=_key)

        self.camera_channels, self.radar_channels = self._detect_channels()
        # 固定相机列表（默认不固定）
        self.fixed_cams = None

        # ---------------------------
        # Image transform (for PIL -> Tensor)
        # ---------------------------
        # 如果 torchvision.transforms 可用，统一把所有图像 resize 到 224 并转 tensor
        # 注意：这里只做最基本的预处理，避免引入复杂增强导致评测不稳定
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])

        # 可选：如果你训练时用 ImageNet normalize，这里要保持一致
        # self.transform = transforms.Compose([
        #     transforms.Resize((224, 224)),
        #     transforms.ToTensor(),
        #     transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        # ])



        # 相机列排序（前向优先）
        if self.camera_channels:
            def _cam_rank(c):
                try:
                    return PREFERRED_CAMS_ORDER.index(c)
                except ValueError:
                    return 999
            self.camera_channels = sorted(self.camera_channels, key=_cam_rank)

        
        self.strict_attack = bool(strict_attack)



 

    def _normalize_path_separator(self, path_str: str) -> str:
        if not path_str or not isinstance(path_str, str):
            return ""
        normalized = path_str.replace('\\', '/').replace('//', '/')
        return normalized.strip()

    def _resolve_path(self, rel_or_abs: str, allow_clean_fallback: bool = True) -> Path:

        if not rel_or_abs:
            return Path("")

        p = Path(str(rel_or_abs))

        # 绝对路径直接用
        if p.is_absolute():
            return p

        # 先走 data_root
        p_data = self.data_root / rel_or_abs
        if p_data.exists():
            return p_data

        # 再回退 clean_root
        
        if allow_clean_fallback and self.clean_root:
            p_clean = self.clean_root / rel_or_abs
            if p_clean.exists():
                return p_clean


        return p_data


    def _load_csv(self, path: Path):
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(r)

        # ===== 关键：保证时序（主动推理需要 t-1 -> t）=====
        # 按 scene_token、timestamp、sample_token 排序
        def _key(r):
            scene = r.get("scene_token", "")
            ts = r.get("timestamp", "0")
            try:
                ts = int(ts)
            except Exception:
                ts = 0
            sample = r.get("sample_token", "")
            return (scene, ts, sample)

        rows = sorted(rows, key=_key)
        return rows


    def _detect_channels(self) -> Tuple[List[str], List[str]]:
        if not self.rows:
            return [], []
        first_row = self.rows[0]
        camera_channels, radar_channels = [], []
        camera_patterns = ['camera', 'cam', 'image']
        radar_patterns = ['radar', 'rad']

        for column in first_row.keys():
            col_lower = column.lower()
            if any(p in col_lower for p in camera_patterns):
                camera_channels.append(column)
            elif any(p in col_lower for p in radar_patterns):
                radar_channels.append(column)

        if not camera_channels:
            for column in first_row.keys():
                col_lower = column.lower()
                if ('path' in col_lower and 'lidar' not in col_lower and 'radar' not in col_lower):
                    camera_channels.append(column)

        if not radar_channels:
            for column in first_row.keys():
                if 'radar' in column.lower():
                    radar_channels.append(column)

        camera_channels.sort()
        radar_channels.sort()
        if self.debug:
            print(f"[Channel Detection] Camera channels: {camera_channels}")
            print(f"[Channel Detection] Radar channels: {radar_channels}")
        return camera_channels, radar_channels

    def _fallback_camera_detection(self) -> List[str]:
        if not self.rows:
            return []
        first_row = self.rows[0]
        camera_channels = []
        for column, value in first_row.items():
            col_lower = column.lower()
            if any(x in col_lower for x in ['lidar','radar','sample','scene','timestamp','label']):
                continue
            if value and any(ext in value.lower() for ext in ['.jpg','.jpeg','.png','.bmp']):
                camera_channels.append(column)
        if not camera_channels:
            image_keywords = ['front','back','left','right','image','img','cam']
            for column in first_row.keys():
                col_lower = column.lower()
                if any(keyword in col_lower for keyword in image_keywords):
                    camera_channels.append(column)
        if not camera_channels:
            standard = ['sample_token','scene_token','timestamp','lidar_path','radar_path','label_id']
            for column in first_row.keys():
                if column.lower() not in [c.lower() for c in standard]:
                    camera_channels.append(column)

        # 统一排序（前向优先）
        def cam_key(k):
            if k in PREFERRED_CAMS_ORDER:
                return (0, PREFERRED_CAMS_ORDER.index(k))
            return (1, k)
        camera_channels = sorted(camera_channels, key=cam_key)

        if self.debug:
            print(f"[Fallback Camera Detection] Found: {camera_channels}")
        return camera_channels

    @staticmethod
    def _safe_open_image(path: str) -> 'Image.Image':
        if not path or not os.path.exists(path):
            return Image.new('RGB', (224, 224), color='black')
        try:
            img = Image.open(path).convert('RGB')
            # ===== 新增：自动对比度，缓解过曝/欠曝 =====
            try:
                img = ImageOps.autocontrast(img, cutoff=1)
            except Exception:
                pass
            return img
        except Exception:
            return Image.new('RGB', (224, 224), color='black')

    def _print_stats(self):
        print(f"[{self.mode}] Total samples: {len(self.rows)}")
        print(f"[{self.mode}] Detected camera channels: {len(self.camera_channels)}")
        print(f"[{self.mode}] Detected radar channels: {len(self.radar_channels)}")
        if self.debug and self.camera_channels:
            print(f"[{self.mode}] Camera channel names: {self.camera_channels}")
        if self.debug and self.radar_channels:
            print(f"[{self.mode}] Radar channel names: {self.radar_channels}")

        has_camera = sum(1 for r in self.rows if any(r.get(cam) for cam in self.camera_channels))
        has_lidar  = sum(1 for r in self.rows if r.get("lidar_path"))
        has_radar  = sum(1 for r in self.rows if any(r.get(rad) for rad in self.radar_channels))
        print(f"  Samples with camera data: {has_camera}/{len(self.rows)} ({has_camera/len(self.rows)*100:.1f}%)")
        print(f"  Samples with LiDAR data: {has_lidar}/{len(self.rows)} ({has_lidar/len(self.rows)*100:.1f}%)")
        print(f"  Samples with Radar data: {has_radar}/{len(self.rows)} ({has_radar/len(self.rows)*100:.1f}%)")

    def _normalize_token(self, x):
        """Normalize a sample token to a comparable ID string."""
        if x is None:
            return None
        s = str(x).strip()
        if s == "" or s.lower() in {"nan", "none"}:
            return None
        # Extract the *last* long digit run (timestamps are usually 10-16 digits)
        import re
        nums = re.findall(r"(\d{10,})", s)
        if not nums:
            return None
        return nums[-1]

    def _norm_relpath(self, p: str) -> str:
        """
        把任意输入（绝对路径/相对路径/反斜杠）统一成可比较的相对 posix 形式：
        例如 /xxx/processed_lantu/lidar/123.pcd -> lidar/123.pcd
        """
        if not p:
            return ""
        p = str(p).replace("\\", "/").strip()

        # 去掉 data_root / clean_root 前缀
        for root in [getattr(self, "data_root", None), getattr(self, "clean_root", None)]:
            if root:
                rp = str(root).replace("\\", "/").rstrip("/") + "/"
                if p.startswith(rp):
                    p = p[len(rp):]

        return p.lstrip("./").lstrip("/")


    
    def __len__(self) -> int:
        return len(self.rows)
    
    

    def _read_lidar(self, path: str, allow_clean_fallback: bool = True) -> np.ndarray:
        if not path:
            return np.zeros((0, 4), dtype=np.float32)

        full_path = self._resolve_path(path, allow_clean_fallback=allow_clean_fallback)


        if not full_path.exists():
            if self.debug:
                print(f"[Warning] LiDAR file not found: {full_path}")
            return np.zeros((0, 4), dtype=np.float32)

        # 1) npy: 直接 load（你之前的版本就是这样）
        if full_path.suffix.lower() == ".npy":
            try:
                arr = np.load(str(full_path))
                arr = np.asarray(arr, dtype=np.float32)
                # 允许 (N,3) 或 (N,4)，不足补0
                if arr.ndim == 2 and arr.shape[1] == 3:
                    arr = np.concatenate([arr, np.zeros((arr.shape[0], 1), dtype=np.float32)], axis=1)
                if arr.ndim == 2 and arr.shape[1] >= 4:
                    arr = arr[:, :4]
                return arr
            except Exception as e:
                print(f"[Error] Failed to load LiDAR npy {full_path}: {e}")
                return np.zeros((0, 4), dtype=np.float32)
            
        # 1.5) bin / pcd.bin: 用 fromfile 读 float32（兼容 5/4/3 列）
        if full_path.suffix.lower() == ".bin" or str(full_path).lower().endswith(".pcd.bin"):
            try:
                scan = np.fromfile(str(full_path), dtype=np.float32)
                if scan.size == 0:
                    return np.zeros((0, 4), dtype=np.float32)

                # 尝试 5列 -> 4列
                if scan.size % 5 == 0:
                    pts = scan.reshape((-1, 5))[:, :4]
                    return pts.astype(np.float32)

                # 尝试 4列
                if scan.size % 4 == 0:
                    pts = scan.reshape((-1, 4))
                    return pts.astype(np.float32)

                # 尝试 3列（补 intensity=0）
                if scan.size % 3 == 0:
                    xyz = scan.reshape((-1, 3))
                    inten = np.zeros((xyz.shape[0], 1), dtype=np.float32)
                    pts = np.concatenate([xyz, inten], axis=1)
                    return pts.astype(np.float32)

                if self.debug:
                    print(f"[Warning] Unknown LiDAR bin format: {full_path}, float_count={scan.size}")
                return np.zeros((0, 4), dtype=np.float32)

            except Exception as e:
                if self.debug:
                    print(f"[Error] Failed to read LiDAR bin {full_path}: {e}")
                return np.zeros((0, 4), dtype=np.float32)


        # 2) pcd: 用 open3d
        if not _HAS_OPEN3D:
            print(f"[Error] open3d not installed, cannot read: {full_path}")
            return np.zeros((0, 4), dtype=np.float32)

        try:
            pcd = o3d.io.read_point_cloud(str(full_path))
            if pcd.is_empty():
                return np.zeros((0, 4), dtype=np.float32)

            points = np.asarray(pcd.points, dtype=np.float32)  # (N,3)
            intensity = np.zeros((points.shape[0], 1), dtype=np.float32)
            lidar_data = np.concatenate([points, intensity], axis=1)  # (N,4)
            return lidar_data
        except Exception as e:
            print(f"[Error] Failed to read LiDAR file {full_path}: {e}")
            return np.zeros((0, 4), dtype=np.float32)


    def _read_radar(self, path: str, allow_clean_fallback: bool = True) -> np.ndarray:
        if not path:
            return np.zeros((0, 6), dtype=np.float32)
        full_path = self._resolve_path(path, allow_clean_fallback=allow_clean_fallback)


        if not full_path.exists():
            if self.debug: print(f"[Warning] Radar file not found: {full_path}")
            return np.zeros((0, 6), dtype=np.float32)
        try:
            with open(full_path, 'r', encoding='utf-8') as f:
                radar_data = json.load(f)
            points = []
            def extract_point_data(d: Dict[str, Any]) -> Tuple[float, float, float, float, float, float]:
                x = d.get('target_cartesianCSYS_x', d.get('x', d.get('pos_x', 0)))
                y = d.get('target_cartesianCSYS_y', d.get('y', d.get('pos_y', 0)))
                z = d.get('target_cartesianCSYS_z', d.get('z', d.get('pos_z', 0)))
                vx = d.get('target_cartesianCSYS_vx', d.get('vx', d.get('vel_x', 0)))
                vy = d.get('target_cartesianCSYS_vy', d.get('vy', d.get('vel_y', 0)))
                rcs = d.get('extra_confidence', d.get('rcs', d.get('confidence', 0)))
                return x, y, z, vx, vy, rcs
            def is_valid_point(x, y, vx, vy):
                if (abs(x) < 1e-3 and abs(y) < 1e-3 and abs(vx) < 1e-3 and abs(vy) < 1e-3):
                    return False
                if abs(x) > 200 or abs(y) > 200:
                    return False
                if abs(x + 409.6) < 0.1 and abs(y + 204.7) < 0.1:
                    return False
                return True
            def traverse(obj):
                if isinstance(obj, dict):
                    ks = obj.keys()
                    if any('x' in str(k).lower() for k in ks) and any('y' in str(k).lower() for k in ks):
                        x, y, z, vx, vy, rcs = extract_point_data(obj)
                        if is_valid_point(x, y, vx, vy):
                            points.append([x, y, z, vx, vy, rcs])
                    for v in obj.values():
                        traverse(v)
                elif isinstance(obj, list):
                    for v in obj:
                        traverse(v)
            traverse(radar_data)
            return np.array(points, dtype=np.float32) if points else np.zeros((0, 6), dtype=np.float32)
        except Exception as e:
            print(f"[Error] Failed to read Radar file {full_path}: {e}")
            return np.zeros((0, 6), dtype=np.float32)
        
        # 增加噪声
    # ===== Radar 数据增强：全部用 numpy，作用在 np.ndarray 上 =====
    def add_noise_to_radar_data(self, radar_data: np.ndarray, noise_factor: float = 0.005) -> np.ndarray:
        """
        给 radar 点加高斯噪声，radar_data: [N, 6] 的 numpy 数组
        """
        if radar_data.size == 0:
            return radar_data
        noise = np.random.randn(*radar_data.shape).astype(radar_data.dtype) * noise_factor
        return radar_data + noise

    def rotate_radar_data(self, radar_data: np.ndarray, angle_range=(-np.pi / 4, np.pi / 4)) -> np.ndarray:
        """
        绕 Z 轴随机旋转 radar 点云，只对 xyz 做旋转，vx/vy/rcs 不动
        """
        if radar_data.size == 0:
            return radar_data

        angle = np.random.uniform(*angle_range)
        cos_val = np.cos(angle)
        sin_val = np.sin(angle)
        R = np.array([[cos_val, -sin_val, 0.0],
                      [sin_val,  cos_val, 0.0],
                      [0.0,      0.0,     1.0]], dtype=radar_data.dtype)

        coords = radar_data[:, :3] @ R.T       # [N,3]
        others = radar_data[:, 3:]            # [N,3]
        return np.concatenate([coords, others], axis=1)

    def translate_radar_data(self, radar_data: np.ndarray, translation_range=(-0.1, 0.1)) -> np.ndarray:
        """
        随机平移 xyz
        """
        if radar_data.size == 0:
            return radar_data

        tx = np.random.uniform(*translation_range)
        ty = np.random.uniform(*translation_range)
        tz = np.random.uniform(*translation_range)

        radar_data = radar_data.copy()
        radar_data[:, 0] += tx
        radar_data[:, 1] += ty
        radar_data[:, 2] += tz
        return radar_data

    def scale_radar_data(self, radar_data: np.ndarray, scale_range=(0.8, 1.2)) -> np.ndarray:
        """
        随机缩放 xyz
        """
        if radar_data.size == 0:
            return radar_data

        s = np.random.uniform(*scale_range)
        radar_data = radar_data.copy()
        radar_data[:, :3] *= s
        return radar_data

    # ========= Radar 数据增强：只在训练模式下调用 =========
    def _augment_radar_points(self, radar_points: np.ndarray) -> np.ndarray:
        """
        radar_points: (N, 6) 的 numpy 数组
        返回增强后的 (N', 6)
        """
        if radar_points is None or radar_points.size == 0:
            return radar_points

        pts = radar_points.astype(np.float32).copy()
        N  = pts.shape[0]

        # 1) 随机丢点（point dropout）
        # 保留比例 [0.7, 1.0] 之间随机
        if np.random.rand() < 0.7 and N > 10:
            keep_ratio = np.random.uniform(0.7, 1.0)
            keep_num   = max(10, int(N * keep_ratio))
            idx        = np.random.choice(N, keep_num, replace=False)
            pts        = pts[idx]
            N          = pts.shape[0]

        # 2) 对空间坐标加一点高斯噪声（假设前3维是 x, y, z）
        noise_xyz = np.random.normal(loc=0.0, scale=0.05, size=(N, 3)).astype(np.float32)
        pts[:, :3] += noise_xyz

        # 3) 轻微的全局缩放（0.9 ~ 1.1）
        if np.random.rand() < 0.5:
            scale = np.random.uniform(0.9, 1.1)
            pts[:, :3] *= scale

        # 4) 可以视情况对速度/多普勒通道也加点噪声（假设 3~5 维）
        if pts.shape[1] >= 5:
            noise_vel = np.random.normal(loc=0.0, scale=0.02, size=(N, 2)).astype(np.float32)
            pts[:, 3:5] += noise_vel

        return pts

    def _get_attack_path(self, token: str, target: str):
        v = self.attack_map.get(token, None)
        if v is None:
            return None
        if isinstance(v, dict):
            return v.get(target, None)
        # 兼容旧版：attack_map[token] = "some_path"
        return v


    
    def __getitem__(self, idx):
        row = self.rows[idx]

        # label
        label_str = row.get("label_id", row.get("label", "0"))
        try:
            label = int(label_str)
        except Exception:
            label = 0

        # -------- paths (raw relpaths from csv) --------
        lidar_path = row.get("lidar_path", row.get("lidar", "")) or ""
        # radar path: prefer detected channel columns
        radar_path = ""
        if self.radar_channels:
            for k in self.radar_channels:
                v = row.get(k, "")
                if v:
                    radar_path = v
                    break
        if not radar_path:
            radar_path = row.get("radar_path", row.get("radar", "")) or ""

        # one representative camera path (for attack label)
        cam_path = row.get("CAM_FRONT_path", row.get("cam_path", "")) or ""



        # ---- build image_seq relpath for this frame (for image attack) ----
        sample_tok = row.get("sample_token", "")
    
        cam_seq_rel = f"images_seq/{sample_tok}.jpg"

        cam_seq_key = self._norm_relpath(cam_seq_rel)


        # -------- attacked label (use attacked_relpaths first) --------
        is_attacked = False
        hit_keys = []

        # normalize relpath keys
        lidar_key = self._norm_relpath(lidar_path) if lidar_path else ""
        radar_key = self._norm_relpath(radar_path) if radar_path else ""
        cam_key   = self._norm_relpath(cam_path) if cam_path else ""

        attacked_set = getattr(self, "attacked_relpaths", None)
        if attacked_set is None:
            attacked_set = set()
        targets = set(getattr(self, "attack_targets", []))


        # 支持多模态：attack_target = "radar,lidar" / "image,radar" ...
        # 命中优先级：如果同时命中多个目标，记录第一个命中的 hit_key（你也可以改成记录 list）
        if ("lidar" in targets) and lidar_key:
            if (lidar_key in attacked_set) or (self.attack_map and lidar_key in self.attack_map):
                is_attacked = True
                hit_keys.append(("lidar", lidar_key))


        if ("radar" in targets) and radar_key:
            if (radar_key in attacked_set) or (self.attack_map and radar_key in self.attack_map):
                is_attacked = True
                hit_keys.append(("radar", radar_key))

        if ("image" in targets):
            # 既支持老的 cam_key，也支持 images_seq/{token}.jpg
            if (cam_key and ((cam_key in attacked_set) or (self.attack_map and cam_key in self.attack_map))) \
   or (cam_seq_key and ((cam_seq_key in attacked_set) or (self.attack_map and cam_seq_key in self.attack_map))):

                is_attacked = True
                hit_keys.append(("image", cam_seq_key if cam_seq_key in attacked_set else cam_key))



        if (not is_attacked) and ("image" in targets) and cam_key:
            if cam_key in attacked_set:
                is_attacked = True
                hit_key = cam_key
            elif self.attack_map and cam_key in self.attack_map:
                is_attacked = True
                hit_key = cam_key


        # -------- optional path replacement via attack_map --------
        if is_attacked and self.attack_map:
            for m, k in hit_keys:
                if k not in self.attack_map:
                    continue
                mapped = self.attack_map[k]
                candidate = self.data_root / mapped
                if candidate.exists():
                    if m == "lidar":
                        lidar_path = mapped
                    elif m == "radar":
                        radar_path = mapped
                    elif m == "image":
                        cam_path = mapped


        strict_now = self.strict_attack and bool(is_attacked)

        if strict_now and ("lidar" in targets):

            p = self._resolve_path(lidar_path, allow_clean_fallback=False)

            if not str(p).replace("\\","/").startswith(str(self.data_root).replace("\\","/")):
                raise RuntimeError(f"[STRICT-ATTACK] lidar resolved outside attack_root: {p}")



        # -------- load LiDAR --------
        lidar_allow_fb = not (strict_now and ("lidar" in targets))
        lidar_np = self._read_lidar(lidar_path, allow_clean_fallback=lidar_allow_fb)
        lidar_points = torch.from_numpy(lidar_np).float()




        # -------- load Radar --------
        radar_allow_fb = not (strict_now and ("radar" in targets))
        if strict_now and ("radar" in targets):

            p = self._resolve_path(radar_path, allow_clean_fallback=False)
            if not str(p).replace("\\","/").startswith(str(self.data_root).replace("\\","/")):
                raise RuntimeError(f"[STRICT-ATTACK] lidar resolved outside attack_root: {p}")
        radar_np = self._read_radar(radar_path, allow_clean_fallback=radar_allow_fb)
        if self.mode == "train":
            radar_np = self._augment_radar_points(radar_np)
        radar_points = torch.from_numpy(radar_np).float()

        # -------- Images (T,3,224,224) --------
        imgs = []
        if self.attack_target == "image" and self.fps == 1:
            cams_to_use = ["CAM_FRONT_path"] if "CAM_FRONT_path" in row else self.camera_channels[:1]
        else:
            cams_to_use = self.fixed_cams if self.fixed_cams else self.camera_channels[: self.fps]

        cam_allow_fb   = not (strict_now and ("image" in targets))

        for cam_key_name in cams_to_use:
            if ("image" in targets) and strict_now:
                # 强制从 attack_root/images_seq/{token}.jpg 读
                img_rel = cam_seq_rel
            else:
                img_rel = row.get(cam_key_name, "")
            img_path = str(self._resolve_path(img_rel, allow_clean_fallback=cam_allow_fb)) if img_rel else ""

            img_pil = self._safe_open_image(img_path)
            img_tensor = self.transform(img_pil)  # (3,224,224)
            imgs.append(img_tensor)

        if strict_now and ("image" in targets):
            # 你真正读图用的是 cam_seq_rel，所以这里也必须检查 cam_seq_rel
            p = self._resolve_path(cam_seq_rel, allow_clean_fallback=False)
            if not str(p).replace("\\","/").startswith(str(self.data_root).replace("\\","/")):
                raise RuntimeError(f"[STRICT-ATTACK] image resolved outside attack_root: {p}")




        if len(imgs) == 0:
            img_pil = Image.new("RGB", (224, 224), color="black")
            imgs = [self.transform(img_pil)]

        images = torch.stack(imgs, dim=0)  # (T,3,224,224)
        images = images.permute(1, 0, 2, 3).contiguous()  # (3,T,224,224)

        # -------- meta --------
        meta = {
            "sample_token": row.get("sample_token", ""),
            "scene_token": row.get("scene_token", ""),
            "timestamp": int(row.get("timestamp", 0) or 0),

            # IMPORTANT for attack_eval debug/labeling
            "lidar_rel": self._norm_relpath(lidar_path),
            "radar_rel": self._norm_relpath(radar_path),
            "cam_rel":   self._norm_relpath(cam_path),

            "lidar_path": lidar_path,
            "radar_path": radar_path,
            "cam_path":   cam_path,

            "is_attacked": bool(is_attacked),
            "attack_target": str(self.attack_target) if self.attack_target else "",

            "resolved_lidar": str(self._resolve_path(lidar_path, allow_clean_fallback=lidar_allow_fb)),
            "resolved_radar": str(self._resolve_path(radar_path, allow_clean_fallback=radar_allow_fb)),
            "resolved_cam":   str(self._resolve_path(cam_path,   allow_clean_fallback=cam_allow_fb)) if cam_path else "",

        }

        return lidar_points, radar_points, images, torch.tensor(label).long(), meta






    @staticmethod
    def custom_collate_fn(batch):
        lidar_batch, radar_batch, image_batch, label_batch, meta_batch = zip(*batch)

        lidar_list = list(lidar_batch)
        radar_list = list(radar_batch)

        images = torch.stack(list(image_batch), dim=0)   # [B, 3, T, H, W]
        labels = torch.stack(list(label_batch), dim=0)   # [B]

        metas = list(meta_batch)  # List[dict], len=B

        return lidar_list, radar_list, images, labels, metas




def get_lantu_dataset(data_root: str, mode: str = 'train', fps: int = 1, max_cameras: Optional[int] = None, 
                     debug: bool = False, attack_map: Optional[Dict[str, str]] = None,
                     attack_target: str = "radar") -> LantuDataset:
    return LantuDataset(data_root, mode, fps, max_cameras, debug, attack_map, attack_target)

def get_nuscenes_dataset(data_root: str, mode: str = 'train', fps: int = 1, max_cameras: Optional[int] = None,
                        debug: bool = False) -> LantuDataset:
    return LantuDataset(data_root, mode, fps, max_cameras, debug)

__all__ = ['LantuDataset', 'get_lantu_dataset', 'get_nuscenes_dataset']
