import os
import glob
import torch, torch.nn as nn, torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models
from tqdm import tqdm
from models.networks import EraserNet
from tools.data_utils import HWDataset

class GradientLoss(nn.Module):
    """边缘梯度损失：强化模型对笔迹边缘(形状)的感知"""
    def __init__(self):
        super().__init__()
        kernel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]).float().view(1, 1, 3, 3)
        kernel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]).float().view(1, 1, 3, 3)
        self.register_buffer('k_x', kernel_x)
        self.register_buffer('k_y', kernel_y)

    def forward(self, x, y):
        # 转灰度后求梯度
        x_g = x.mean(dim=1, keepdim=True)
        y_g = y.mean(dim=1, keepdim=True)
        grad_x_real = F.conv2d(y_g, self.k_x, padding=1)
        grad_y_real = F.conv2d(y_g, self.k_y, padding=1)
        grad_x_pred = F.conv2d(x_g, self.k_x, padding=1)
        grad_y_pred = F.conv2d(x_g, self.k_y, padding=1)
        return torch.abs(grad_x_real - grad_x_pred).mean() + torch.abs(grad_y_real - grad_y_pred).mean()

class FeatureDrivenLoss(nn.Module):
    def __init__(self, device):
        super().__init__()
        vgg = models.vgg19(pretrained=True).features[:16].to(device).eval()
        for p in vgg.parameters(): p.requires_grad = False
        self.vgg = vgg
        self.l1 = nn.L1Loss(reduction='none')
        self.grad_loss = GradientLoss().to(device)

    '''
    def forward(self, pred, target, mask):
        # 1. 区域加权像素损失 (印刷体 10倍权重)
        px_loss = (self.l1(pred, target)*(1-mask)).mean()*15.0 + (self.l1(pred, target)*mask).mean()*1.0
        # 2. 感知损失 (结构)
        feat_loss = F.mse_loss(self.vgg(pred), self.vgg(target))
        # 3. 梯度损失 (边缘形态)
        edge_loss = self.grad_loss(pred, target)
        return 100 * px_loss + 0.1 * feat_loss + 10.0 * edge_loss
    '''
    def forward(self, pred, target, mask):
        # 确保 mask 维度和类型正确
        # diff = self.l1(pred, target)
        diff = torch.abs(pred - target) # 展开写更清晰，其实和 L1Loss(reduction='none') 一样

        # --- 核心修正：避免被极小面积稀释 ---
        # 计算有效像素的面积 (加上 1e-8 防止除以 0 报错)
        handwriting_area = mask.sum() + 1e-8
        background_area = (1 - mask).sum() + 1e-8

        # 手写体区域损失：只除以手写体面积
        #handwriting_part = (diff * mask).sum() / handwriting_area * 25.0
        handwriting_part = (diff * mask).sum() / handwriting_area * 40.0
        
        # 印刷背景区域损失：只除以背景面积
        #background_part = (diff * (1 - mask)).sum() / background_area * 15.0
        background_part = (diff * (1 - mask)).sum() / background_area * 10.0
        
        px_loss = handwriting_part + background_part
     
        feat_loss = F.mse_loss(self.vgg(pred), self.vgg(target))
        edge_loss = self.grad_loss(pred, target)

        # 如果改为面积平均后 px_loss 的绝对数值变大了，可以适当调低前面的 100
        # 建议先跑一个 Epoch 观察 Loss 数值量级
        #return 100 * px_loss + 0.1 * feat_loss + 50.0 * edge_loss
        return 100 * px_loss + 0.1 * feat_loss + 50.0 * edge_loss

def train():
    device = torch.device('cuda:3' if torch.cuda.is_available() else 'cpu')
    net = EraserNet().to(device)
    optimizer = optim.Adam(net.parameters(), lr=1e-5)
    criterion = FeatureDrivenLoss(device)
    
    # --- 断点续训逻辑 ---
    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    start_epoch = 0
    # 查找最新的权重文件
    ckpt_list = glob.glob(os.path.join(checkpoint_dir, "eraser_pure_feat_*.pth"))
    if ckpt_list:
        # 按修改时间排序，找最新的
        latest_ckpt = max(ckpt_list, key=os.path.getmtime)
        print(f"检测到断点，正在加载: {latest_ckpt}")
        
        checkpoint = torch.load(latest_ckpt, map_location=device)
        
        # 兼容处理：判断保存的是模型还是字典
        if 'model_state_dict' in checkpoint:
            net.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
        else:
            # 兼容你之前直接保存模型权重的情况
            net.load_state_dict(checkpoint)
            # 尝试从文件名提取 epoch
            try:
                start_epoch = int(latest_ckpt.split('_')[-1].split('.')[0]) + 1
            except:
                start_epoch = 0
        print(f"从第 {start_epoch} Epoch 开始继续训练...")

    # 数据加载：如果 RAM 依然报错，尝试减小 num_workers 或 batch_size
    dataset = HWDataset('./datasets/paper_hd')
    loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=4, pin_memory=True)

    for epoch in range(start_epoch, 500):
            net.train() 
            pbar = tqdm(loader, ncols=110) # 稍微调宽一点，防止显示不全
            epoch_loss = 0
            
            # 使用 enumerate(pbar, 1) 方便统计当前是第几个 step (从1开始)
            for i, data in enumerate(pbar, 1):
                A = data['A'].to(device)
                HSV = data['HSV'].to(device)
                B = data['B'].to(device)
                M = data['Mask'].to(device)
                
                optimizer.zero_grad()
                pred = net(A, HSV)
                loss = criterion(pred, B, M)
                loss.backward()
                optimizer.step()
                
                current_loss = loss.item()
                epoch_loss += current_loss
                
                # --- 关键修改：计算当前平均 Loss ---
                avg_loss = epoch_loss / i
                
                # 同时显示当前单步 Loss 和 当前 Epoch 平均 Loss
                pbar.set_description(f"Epoch {epoch} | Loss:{current_loss:.4f} | Avg:{avg_loss:.4f}")

            if epoch % 5 == 0:
                state = {
                    'epoch': epoch,
                    'model_state_dict': net.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': epoch_loss / len(loader),
                }
                torch.save(state, f"{checkpoint_dir}/eraser_pure_feat_{epoch}.pth")
                
            # 每个 Epoch 结束清理显存碎片
            torch.cuda.empty_cache()

if __name__ == "__main__":
    train()