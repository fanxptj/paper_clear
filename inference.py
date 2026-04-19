import os
import cv2
import torch
import numpy as np
import argparse # 修复 NameError
import torchvision.transforms.functional as TF
from tqdm import tqdm
from models.networks import EraserNet

def inference(model_path, img_path, out_path, gpu_id='0'):
    # 1. 设备配置
    device = torch.device(f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu')
    net = EraserNet().to(device)

    # 2. 权重加载 (增强兼容性)
    checkpoint = torch.load(model_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        net.load_state_dict(checkpoint['model_state_dict'])
        print(f"成功加载 Epoch {checkpoint.get('epoch', '?')} 的状态字典")
    else:
        net.load_state_dict(checkpoint)
        print("成功加载纯权重文件")

    net.eval()

    # 3. 读取图像
    img = cv2.imread(img_path)
    if img is None: 
        print(f"错误：无法读取图片 {img_path}"); return
        
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # 4. 分块参数 (Overlap Padding)
    ps, stride = 512, 256 
    pad_h, pad_w = (stride - h % stride) % stride, (stride - w % stride) % stride
    img_p = np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
    hsv_p = np.pad(hsv, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
    
    H, W = img_p.shape[:2]
    
    # 优化：在 CPU 上创建画布，防止超大图推理时 OOM (显存溢出)
    canvas = torch.zeros((1, 3, H, W)).cpu()
    counts = torch.zeros((1, 1, H, W)).cpu()
    
    # 5. 开始滑动窗口推理
    print("正在进行分块推理...")
    with torch.no_grad():
        # 计算总块数用于进度条
        y_range = range(0, H - ps + 1, stride)
        x_range = range(0, W - ps + 1, stride)
        
        for y in tqdm(y_range, desc="Rows"):
            for x in x_range:
                # 提取 Patch 并转为 Tensor
                p_rgb = TF.to_tensor(img_p[y:y+ps, x:x+ps]).unsqueeze(0).to(device) * 2 - 1
                p_hsv = TF.to_tensor(hsv_p[y:y+ps, x:x+ps]).unsqueeze(0).to(device)
                
                # 模型预测
                res = net(p_rgb, p_hsv).cpu() # 结果立即回传 CPU
                
                # 累加到画布
                canvas[:, :, y:y+ps, x:x+ps] += res
                counts[:, :, y:y+ps, x:x+ps] += 1
                
    # 6. 计算平均值（处理重叠区域）并裁切还原
    final = (canvas / counts).squeeze(0).permute(1, 2, 0).numpy()
    final = final[:h, :w, :] # 裁掉为了对齐块而补的边
    
    # 7. 数值映射还原 [ -1, 1 ] -> [ 0, 255 ]
    final = ((final + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    
    cv2.imwrite(out_path, final)
    print(f"处理完成！结果已保存至: {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="手写体剥离推理脚本")
    parser.add_argument('--model', type=str,  default='./checkpoints/eraser_pure_feat_45.pth', help='模型权重路径')
    parser.add_argument('--input', type=str, required=True, help='输入待处理图片路径')
    parser.add_argument('--output', type=str, default='result_clean.jpg', help='输出结果保存路径')
    parser.add_argument('--gpu', type=str, default='1', help='指定使用的GPU编号')

    args = parser.parse_args()
    inference(args.model, args.input, args.output, args.gpu)