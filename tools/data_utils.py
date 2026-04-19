import cv2, os, torch, numpy as np
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

class HWDataset(Dataset):
    def __init__(self, root, load_sz=548, crop_sz=512):
        self.root = root
        # 获取 train_A 下的所有图片文件名
        self.fns = sorted([f for f in os.listdir(os.path.join(root, 'train_A')) if f.endswith(('.jpg','.png'))])
        self.load_sz, self.crop_sz = load_sz, crop_sz

    def __len__(self): return len(self.fns)

    def __getitem__(self, idx):
        fn = self.fns[idx]
        # 读取 A (带字), B (去字), inst (Mask)
        a = cv2.imread(os.path.join(self.root, 'train_A', fn))
        b = cv2.imread(os.path.join(self.root, 'train_B', fn))
        m = cv2.imread(os.path.join(self.root, 'train_inst', fn), 0)
        
        # 尺寸缩放
        a = cv2.resize(a, (self.load_sz, self.load_sz))
        b = cv2.resize(b, (self.load_sz, self.load_sz))
        m = cv2.resize(m, (self.load_sz, self.load_sz))
        
        # 颜色空间转换用于辅助输入
        hsv_a = cv2.cvtColor(a, cv2.COLOR_BGR2HSV)

        # 随机裁剪坐标
        y, x = np.random.randint(0, self.load_sz - self.crop_sz, size=2)

        def process(img, is_mask=False):
            # 裁剪
            crop = img[y:y+self.crop_sz, x:x+self.crop_sz]
            # 转为 Tensor (C, H, W) 范围 [0, 1]
            t = TF.to_tensor(crop)
            # 如果是图像则归一化到 [-1, 1], Mask 和 HSV 保持 [0, 1]
            return t if is_mask else t * 2 - 1

        return {
            'A': process(a), 
            'HSV': process(hsv_a, True), 
            'B': process(b), 
            'Mask': process(m, True)
        }