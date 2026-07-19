import torch
import torch.nn as nn


class SumFusion(nn.Module):
    def __init__(self, input_dim=128, image_dim=512, output_dim=100):
        super(SumFusion, self).__init__()
        self.fc_lidar = nn.Linear(input_dim, output_dim)
        self.fc_radar = nn.Linear(input_dim, output_dim)
        self.fc_image = nn.Linear(image_dim, output_dim)

    def forward(self, lidar, radar, image):
        lidar_out = self.fc_lidar(lidar)
        radar_out = self.fc_radar(radar)
        image_out = self.fc_image(image)
        output = lidar_out + radar_out + image_out
        return lidar, radar, image, output



class ConcatFusion(nn.Module):
    def __init__(self, lidar_dim=128, radar_dim=128, image_dim=512, output_dim=100):
        super(ConcatFusion, self).__init__()
        self.fc_out = nn.Linear(lidar_dim + radar_dim + image_dim, output_dim)

    def forward(self, lidar, radar, image):
        combined = torch.cat((lidar, radar, image), dim=1)
        output = self.fc_out(combined)
        return lidar, radar, image, output



class FiLM(nn.Module):
    def __init__(self, lidar_dim=128, radar_dim=128, image_dim=512, output_dim=100, x_film=True):
        super(FiLM, self).__init__()
        self.dim = lidar_dim + radar_dim
        self.fc_film = nn.Linear(image_dim, 2 * self.dim)
        self.fc_out = nn.Linear(self.dim, output_dim)

    def forward(self, lidar, radar, image):
        combined = torch.cat((lidar, radar), dim=1)  # [B, 256]
        gamma, beta = torch.split(self.fc_film(image), self.dim, dim=1)
        fused = gamma * combined + beta
        output = self.fc_out(fused)
        return lidar, radar, image, output



class GatedFusion(nn.Module):
    def __init__(self, lidar_dim=128, radar_dim=128, image_dim=512, output_dim=100, x_gate=True):
        super(GatedFusion, self).__init__()
        self.fc_lidar = nn.Linear(lidar_dim, 256)
        self.fc_radar = nn.Linear(radar_dim, 256)
        self.fc_image = nn.Linear(image_dim, 256)
        self.fc_out = nn.Linear(256, output_dim)
        self.sigmoid = nn.Sigmoid()
        self.x_gate = x_gate

    def forward(self, lidar, radar, image):
        x = self.fc_lidar(lidar)
        y = self.fc_radar(radar)
        z = self.fc_image(image)

        if self.x_gate:
            gate = self.sigmoid(z)
        else:
            gate = self.sigmoid(x + y)

        fused = gate * (x + y)
        output = self.fc_out(fused)
        return lidar, radar, image, output
    
class TriModalFiLM(nn.Module):
    """扩展FiLM支持三模态融合"""
    def __init__(self, dim1, dim2, dim3, output_dim):
        super().__init__()
        self.film12 = nn.Linear(dim1, dim2)  # LiDAR调制Radar
        self.film13 = nn.Linear(dim1, dim3)  # LiDAR调制视觉
        self.fc_out = nn.Linear(dim2 + dim3, output_dim)

    def forward(self, x1, x2, x3):
        # x1: LiDAR, x2: Radar, x3: Visual
        gamma2 = self.film12(x1)  # [B, 128] 
        gamma3 = self.film13(x1)  # [B, 128]
        
        # Ensure gamma2 and gamma3 have the same dimension as x2 and x3
        out2 = gamma2 * x2  # Radar特征调制
        out3 = gamma3 * x3  # 视觉特征调制
        
        fused = torch.cat([out2, out3], dim=1)
        return self.fc_out(fused)


class TriModalGated(nn.Module):
    """扩展门控融合支持三模态"""
    def __init__(self, dim1, dim2, dim3, output_dim):
        super().__init__()
        self.gate12 = nn.Sequential(nn.Linear(dim1, dim2), nn.Sigmoid())
        self.gate13 = nn.Sequential(nn.Linear(dim1, dim3), nn.Sigmoid())
        self.fused_dim = dim2 + dim3
        self.fc_out = nn.Linear(self.fused_dim, output_dim)

    def forward(self, x1, x2, x3):
        gate2 = self.gate12(x1)  # LiDAR生成Radar门控
        gate3 = self.gate13(x1)  # LiDAR生成视觉门控
        
        out2 = gate2 * x2  # Radar特征门控
        out3 = gate3 * x3  # 视觉特征门控
        fused_feat = torch.cat([out2, out3], dim=1)   # 这就是 z_t
        
        logits = self.fc_out(fused_feat)
        #fused = torch.cat([out2, out3], dim=1)
        return fused_feat, logits
