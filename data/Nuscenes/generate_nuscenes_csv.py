# generate_nuscenes_csv_corrected.py
import os
import json
import csv
from nuscenes.nuscenes import NuScenes
from collections import Counter

def get_sample_label(nusc, sample_token):
    """获取一个sample的主要类别标签"""
    # 获取该sample的所有标注
    sample_record = nusc.get('sample', sample_token)
    ann_tokens = sample_record['anns']
    
    if not ann_tokens:
        return 0  # 无标注样本，归为背景类
    
    # 收集所有标注的类别
    categories = []
    for ann_token in ann_tokens:
        ann_record = nusc.get('sample_annotation', ann_token)
        category_name = ann_record['category_name']
        categories.append(category_name)
    
    # 选择最常见的类别作为该sample的标签
    if categories:
        most_common = Counter(categories).most_common(1)[0][0]
        return category_to_label(most_common)
    
    return 0  # 默认背景类

def category_to_label(category_name):
    """将nuScenes类别名称映射到数字标签"""
    # 简化的类别映射（基于nuScenes的10个主要类别）
    category_map = {
        'vehicle.car': 0,
        'vehicle.truck': 1,
        'vehicle.bus.rigid': 2,
        'vehicle.bus.bendy': 2,  # 合并到bus类别
        'vehicle.construction': 3,
        'vehicle.motorcycle': 4,
        'vehicle.bicycle': 5,
        'vehicle.trailer': 6,
        'human.pedestrian.adult': 7,
        'human.pedestrian.child': 7,  # 合并到pedestrian类别
        'human.pedestrian.wheelchair': 7,
        'human.pedestrian.stroller': 7,
        'human.pedestrian.personal_mobility': 7,
        'human.pedestrian.police_officer': 7,
        'animal': 8,
        'movable_object': 9,
        'static_object': 9  # 合并到object类别
    }
    
    # 精确匹配
    if category_name in category_map:
        return category_map[category_name]
    
    # 模糊匹配：检查类别前缀
    for key in category_map:
        if category_name.startswith(key.split('.')[0]):
            return category_map[key]
    
    return 9  # 默认归为object类别

def generate_correct_csv(data_root, nusc_root):
    """生成正确的CSV文件"""
    
    # 初始化NuScenes
    nusc = NuScenes(version='v1.0-mini', dataroot=nusc_root, verbose=True)
    
    calib_dir = os.path.join(data_root, 'calib')
    all_json_files = sorted([f for f in os.listdir(calib_dir) if f.endswith('.json')])
    
    # 准备训练集和测试集
    train_split = int(0.8 * len(all_json_files))
    train_files = all_json_files[:train_split]
    test_files = all_json_files[train_split:]
    
    def write_correct_csv(json_files, csv_path, split_name):
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            # 简化的header，专注于主要模态
            header = [
                'sample_token', 
                'true_label', 
                'lidar_path', 
                'image_front_path',
                'radar_front_path'
            ]
            writer.writerow(header)
            
            label_distribution = Counter()
            
            for json_file in json_files:
                token = os.path.splitext(json_file)[0]
                json_path = os.path.join(calib_dir, json_file)
                
                try:
                    with open(json_path, 'r', encoding='utf-8') as jf:
                        info = json.load(jf)
                    
                    # 获取真实标签
                    true_label = get_sample_label(nusc, token)
                    label_distribution[true_label] += 1
                    
                    # 使用主要模态路径
                    lidar_path = info.get('lidar_path', '')
                    image_front_path = info.get('images', {}).get('CAM_FRONT', '')
                    radar_front_path = info.get('radar_paths', {}).get('RADAR_FRONT', '')
                    
                    row = [
                        token,
                        true_label,
                        lidar_path,
                        image_front_path,
                        radar_front_path
                    ]
                    writer.writerow(row)
                    
                except Exception as e:
                    print(f"处理文件 {json_file} 时出错: {e}")
                    continue
            
            print(f"{split_name} 标签分布: {dict(label_distribution)}")
    
    # 生成训练集和测试集CSV
    write_correct_csv(train_files, os.path.join(data_root, 'train_corrected.csv'), '训练集')
    write_correct_csv(test_files, os.path.join(data_root, 'test_corrected.csv'), '测试集')

def analyze_labels(data_root, nusc_root):
    """分析标签分布"""
    nusc = NuScenes(version='v1.0-mini', dataroot=nusc_root, verbose=True)
    
    label_names = [
        'car', 'truck', 'bus', 'construction', 'motorcycle',
        'bicycle', 'trailer', 'pedestrian', 'animal', 'object'
    ]
    
    label_count = {i: 0 for i in range(10)}
    
    for sample in nusc.sample:
        token = sample['token']
        true_label = get_sample_label(nusc, token)
        label_count[true_label] += 1
    
    print("=== 数据集标签分析 ===")
    total_samples = sum(label_count.values())
    for label_id, count in label_count.items():
        percentage = (count / total_samples) * 100
        print(f"{label_names[label_id]}({label_id}): {count} 样本, {percentage:.1f}%")
    
    return label_count

if __name__ == '__main__':
    nusc_root = 'D:/Desktop/nuScenes-mini'  # NuScenes原始数据路径
    data_root = 'D:/Desktop/nuScenes-mini/processed_nuscenes'  # 处理后的数据路径
    
    # 首先分析标签分布
    analyze_labels(data_root, nusc_root)
    
    # 生成正确的CSV文件
    generate_correct_csv(data_root, nusc_root)
    
    print("CSV文件生成完成！")