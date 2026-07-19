#!/root/autodl-tmp/extract_nuscenes.py

import os
import tarfile
import time
import threading
import subprocess
from datetime import datetime, timedelta
import math

class NuScenesExtractor:
    def __init__(self, source_dir, target_dir):
        self.source_dir = source_dir
        self.target_dir = target_dir
        self.start_time = None
        self.current_file = ""
        self.progress = 0
        self.total_files = 11  # 1个元数据 + 10个分卷
        self.completed_files = 0
        self.is_running = False
        
    def get_file_size(self, filepath):
        """获取文件大小（GB）"""
        try:
            size_bytes = os.path.getsize(filepath)
            return size_bytes / (1024 ** 3)  # 转换为GB
        except:
            return 0
    
    def get_total_size(self):
        """计算总文件大小"""
        total_gb = 0
        
        # 元数据文件
        meta_file = os.path.join(self.source_dir, "v1.0-trainval_meta.tgz")
        total_gb += self.get_file_size(meta_file)
        
        # 分卷文件
        for i in range(1, 11):
            file_num = f"{i:02d}"
            blob_file = os.path.join(self.source_dir, f"v1.0-trainval{file_num}_blobs.tgz")
            total_gb += self.get_file_size(blob_file)
            
        return total_gb
    
    def extract_with_progress(self, filepath, member_count_callback=None):
        """使用tarfile解压并显示进度"""
        try:
            with tarfile.open(filepath, 'r:gz') as tar:
                members = tar.getmembers()
                total_members = len(members)
                
                for i, member in enumerate(members):
                    tar.extract(member, path=self.target_dir)
                    if member_count_callback:
                        member_count_callback(i + 1, total_members)
                        
            return True
        except Exception as e:
            print(f"解压失败: {e}")
            return False
    
    def extract_with_system_tar(self, filepath):
        """使用系统tar命令解压（通常更快）"""
        try:
            cmd = ['tar', '-xzf', filepath, '-C', self.target_dir]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                return True
            else:
                print(f"系统tar解压失败: {result.stderr}")
                return False
        except Exception as e:
            print(f"系统tar命令执行失败: {e}")
            return False
    
    def progress_monitor(self):
        """进度监控线程"""
        while self.is_running:
            elapsed = time.time() - self.start_time
            if self.completed_files > 0:
                avg_time_per_file = elapsed / self.completed_files
                remaining_files = self.total_files - self.completed_files
                estimated_remaining = avg_time_per_file * remaining_files
                
                elapsed_str = str(timedelta(seconds=int(elapsed)))
                remaining_str = str(timedelta(seconds=int(estimated_remaining)))
                
                progress_percent = int((self.completed_files / self.total_files) * 100)
                bar_length = 30
                filled_length = int(bar_length * self.completed_files // self.total_files)
                bar = '█' * filled_length + '░' * (bar_length - filled_length)
                
                print(f"\r[{bar}] {progress_percent}% | 文件 {self.completed_files}/{self.total_files} | "
                      f"已用: {elapsed_str} | 预计剩余: {remaining_str} | 当前: {self.current_file}", 
                      end='', flush=True)
            
            time.sleep(1)
    
    def run_extraction(self):
        """运行解压过程"""
        print("=" * 70)
        print("              nuScenes 数据集解压工具")
        print("=" * 70)
        print(f"源目录: {self.source_dir}")
        print(f"目标目录: {self.target_dir}")
        print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 70)
        
        # 检查目录
        if not os.path.exists(self.source_dir):
            print(f"错误: 源目录不存在: {self.source_dir}")
            return False
            
        # 创建目标目录
        os.makedirs(self.target_dir, exist_ok=True)
        
        # 计算总大小
        total_size = self.get_total_size()
        print(f"总压缩文件大小: {total_size:.2f} GB")
        print(f"预计解压后大小: {total_size * 2:.2f} GB")  # 通常解压后是压缩的1.5-2倍
        print("=" * 70)
        
        # 检查磁盘空间
        stat = os.statvfs(self.target_dir)
        free_space_gb = (stat.f_frsize * stat.f_bavail) / (1024 ** 3)
        if free_space_gb < total_size * 2:
            print(f"警告: 磁盘空间可能不足!")
            print(f"可用空间: {free_space_gb:.2f} GB, 需要约: {total_size * 2:.2f} GB")
            response = input("是否继续? (y/N): ")
            if response.lower() != 'y':
                return False
        
        # 文件列表
        files_to_extract = []
        
        # 元数据文件
        meta_file = os.path.join(self.source_dir, "v1.0-trainval_meta.tgz")
        if os.path.exists(meta_file):
            files_to_extract.append(("v1.0-trainval_meta.tgz", meta_file))
        else:
            print(f"错误: 元数据文件不存在: {meta_file}")
            return False
        
        # 分卷文件
        for i in range(1, 11):
            file_num = f"{i:02d}"
            blob_file = os.path.join(self.source_dir, f"v1.0-trainval{file_num}_blobs.tgz")
            if os.path.exists(blob_file):
                files_to_extract.append((f"v1.0-trainval{file_num}_blobs.tgz", blob_file))
            else:
                print(f"错误: 分卷文件不存在: {blob_file}")
                return False
        
        # 开始解压
        self.start_time = time.time()
        self.is_running = True
        
        # 启动进度监控线程
        progress_thread = threading.Thread(target=self.progress_monitor)
        progress_thread.daemon = True
        progress_thread.start()
        
        success = True
        
        # 解压所有文件
        for i, (filename, filepath) in enumerate(files_to_extract):
            self.current_file = filename
            print(f"\n开始解压: {filename}")
            
            file_start_time = time.time()
            
            # 使用系统tar命令（更快）
            if self.extract_with_system_tar(filepath):
                file_end_time = time.time()
                file_time = file_end_time - file_start_time
                print(f"\n✅ {filename} 解压完成 (耗时: {file_time:.1f}秒)")
            else:
                print(f"\n❌ {filename} 解压失败")
                success = False
                break
            
            self.completed_files = i + 1
        
        self.is_running = False
        
        # 等待进度线程结束
        progress_thread.join(timeout=1)
        
        # 打印总结
        total_time = time.time() - self.start_time
        total_time_str = str(timedelta(seconds=int(total_time)))
        
        print("\n" + "=" * 70)
        if success:
            print("🎉 所有文件解压完成！")
            print(f"总耗时: {total_time_str}")
            
            # 验证解压结果
            print("\n验证解压结果...")
            required_dirs = ['maps', 'samples', 'sweeps', 'v1.0-trainval']
            all_exists = True
            
            for dir_name in required_dirs:
                dir_path = os.path.join(self.target_dir, dir_name)
                if os.path.exists(dir_path):
                    print(f"✅ {dir_name} 目录存在")
                else:
                    print(f"❌ {dir_name} 目录缺失")
                    all_exists = False
            
            if all_exists:
                print("\n✅ 数据集完整性验证通过！")
            else:
                print("\n⚠️  数据集不完整，部分文件缺失")
                
        else:
            print("❌ 解压过程中出现错误")
            
        print(f"数据集位置: {self.target_dir}")
        print("=" * 70)
        
        return success

def main():
    # 配置路径
    source_dir = "/root/autodl-pub/nuScenes/Fulldatasetv1.0/Trainval"
    target_dir = "/root/autodl-tmp/nuScenes"
    
    # 创建解压器并运行
    extractor = NuScenesExtractor(source_dir, target_dir)
    extractor.run_extraction()

if __name__ == "__main__":
    main()