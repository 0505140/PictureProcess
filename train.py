import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from skimage.metrics import peak_signal_noise_ratio as psnr
import random
import torch.nn.functional as F
import csv  # 添加CSV模块用于记录日志

# ===================== 6G显存专用参数（最终版）=====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SCALE = 4
EPOCHS = 80
BATCH_SIZE = 4
LR = 1e-4
FIX_SIZE = 384
GRADIENT_ACCUMULATION_STEPS = 2

# 路径
HR_DIR = r"D:\My_Projections\datasets\HR"
LR_DIR = r"D:\My_Projections\datasets\LR"
MODEL_SAVE_PATH = "best_anime_sr_final.pth"
LOG_FILE = "training_log.csv"  # 训练日志保存路径
os.makedirs(HR_DIR, exist_ok=True)
os.makedirs(LR_DIR, exist_ok=True)

# 显存优化
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False

# ===================== 中文兼容读写 =====================
def cv_imread(file_path):
    cv_img = cv2.imdecode(np.fromfile(file_path,dtype=np.uint8),-1)
    return cv_img

def cv_imwrite(file_path, img):
    cv2.imencode('.png', img)[1].tofile(file_path)

# ===================== 同步数据增强 =====================
def augment_pair(hr, lr):
    transform = random.randint(0, 7)
    
    if transform == 0:
        return hr, lr
    elif transform == 1:
        return cv2.flip(hr, 1), cv2.flip(lr, 1)
    elif transform == 2:
        return cv2.flip(hr, 0), cv2.flip(lr, 0)
    elif transform == 3:
        return cv2.rotate(hr, cv2.ROTATE_90_CLOCKWISE), cv2.rotate(lr, cv2.ROTATE_90_CLOCKWISE)
    elif transform == 4:
        return cv2.rotate(hr, cv2.ROTATE_180), cv2.rotate(lr, cv2.ROTATE_180)
    elif transform == 5:
        return cv2.rotate(hr, cv2.ROTATE_90_COUNTERCLOCKWISE), cv2.rotate(lr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif transform == 6:
        return cv2.flip(cv2.rotate(hr, cv2.ROTATE_90_CLOCKWISE), 1), cv2.flip(cv2.rotate(lr, cv2.ROTATE_90_CLOCKWISE), 1)
    elif transform == 7:
        return cv2.flip(cv2.rotate(hr, cv2.ROTATE_90_COUNTERCLOCKWISE), 1), cv2.flip(cv2.rotate(lr, cv2.ROTATE_90_COUNTERCLOCKWISE), 1)

# ===================== 生成LR图 =====================
def generate_lr():
    print("生成低分辨率训练数据...")
    for img_name in os.listdir(HR_DIR):
        if img_name.endswith(("png", "jpg", "jpeg")):
            hr = cv_imread(os.path.join(HR_DIR, img_name))
            hr = cv2.resize(hr, (FIX_SIZE, FIX_SIZE))
            lr = cv2.resize(hr, (FIX_SIZE//SCALE, FIX_SIZE//SCALE), interpolation=cv2.INTER_CUBIC)
            cv_imwrite(os.path.join(LR_DIR, img_name), lr)
    print("数据生成完毕")

# ===================== 数据集 =====================
class AnimeDataset(Dataset):
    def __init__(self):
        self.names = [f for f in os.listdir(HR_DIR) if f.endswith(("png", "jpg", "jpeg"))]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        hr = cv_imread(os.path.join(HR_DIR, name))
        lr = cv_imread(os.path.join(LR_DIR, name))
        
        hr = cv2.resize(hr, (FIX_SIZE, FIX_SIZE))
        lr = cv2.resize(lr, (FIX_SIZE//SCALE, FIX_SIZE//SCALE))
        
        hr, lr = augment_pair(hr, lr)
        
        hr_y = cv2.cvtColor(hr, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        lr_y = cv2.cvtColor(lr, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        hr_y = torch.from_numpy(hr_y / 255.0).float().unsqueeze(0)
        lr_y = torch.from_numpy(lr_y / 255.0).float().unsqueeze(0)
        return lr_y, hr_y

# ===================== 模型结构 =====================
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class ResBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.se = SEBlock(in_channels)

    def forward(self, x):
        residual = x
        out = self.relu(self.conv1(x))
        out = self.conv2(out)
        out = self.se(out)
        out += residual
        return out

class UltimateAnimeSR(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Conv2d(1, 64, 3, padding=1)
        
        self.res_blocks = nn.Sequential(
            ResBlock(64), ResBlock(64), ResBlock(64), ResBlock(64),
            ResBlock(64), ResBlock(64), ResBlock(64), ResBlock(64),
            ResBlock(64), ResBlock(64), ResBlock(64), ResBlock(64)
        )
        
        self.mid_conv = nn.Conv2d(64, 64, 3, padding=1)
        self.tail = nn.Conv2d(64, 1 * SCALE**2, 3, padding=1)
        self.pixel_shuffle = nn.PixelShuffle(SCALE)
        self.anti_alias = nn.Conv2d(1, 1, 3, padding=1)
        
        nn.init.dirac_(self.anti_alias.weight)
        nn.init.zeros_(self.anti_alias.bias)

    def forward(self, x):
        x = self.head(x)
        residual = x
        x = self.res_blocks(x)
        x = self.mid_conv(x)
        x += residual
        x = self.tail(x)
        x = self.pixel_shuffle(x)
        x = self.anti_alias(x)
        return x

# ===================== 组合损失函数 =====================
class CombinedLoss(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.l1_loss = nn.L1Loss()
        self.device = device

    def edge_loss(self, pred, target):
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3).to(self.device)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3).to(self.device)
        
        pred_edge_x = F.conv2d(pred, sobel_x, padding=1)
        pred_edge_y = F.conv2d(pred, sobel_y, padding=1)
        target_edge_x = F.conv2d(target, sobel_x, padding=1)
        target_edge_y = F.conv2d(target, sobel_y, padding=1)
        
        return self.l1_loss(pred_edge_x, target_edge_x) + self.l1_loss(pred_edge_y, target_edge_y)

    def forward(self, pred, target):
        l1 = self.l1_loss(pred, target)
        edge = self.edge_loss(pred, target)
        return l1 + 0.8 * edge

# ===================== 初始化日志文件 =====================
def init_log_file():
    with open(LOG_FILE, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Epoch', 'Train Loss', 'Val PSNR', 'Learning Rate'])

# ===================== 写入日志 =====================
def write_log(epoch, train_loss, val_psnr, lr):
    with open(LOG_FILE, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([epoch, f"{train_loss:.4f}", f"{val_psnr:.2f}", f"{lr:.6f}"])

# ===================== 训练主流程 =====================
if __name__ == "__main__":
    generate_lr()
    dataset = AnimeDataset()
    
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    model = UltimateAnimeSR().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.999))
    criterion = CombinedLoss(DEVICE)
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler()

    # 初始化日志文件
    init_log_file()

    print(f"运行设备: {DEVICE}")
    print(f"训练图片总数: {len(dataset)}")
    print(f"训练集: {train_size}张 | 验证集: {val_size}张")
    print(f"训练日志将保存到: {LOG_FILE}")

    best_psnr = 0
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        optimizer.zero_grad()
        pbar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}")

        for step, (lr, hr) in enumerate(pbar):
            lr, hr = lr.to(DEVICE), hr.to(DEVICE)
            
            with torch.cuda.amp.autocast():
                pred = model(lr)
                loss = criterion(pred, hr)
                loss = loss / GRADIENT_ACCUMULATION_STEPS
            
            scaler.scale(loss).backward()
            
            if (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            total_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS
            pbar.set_postfix(loss=f"{loss.item() * GRADIENT_ACCUMULATION_STEPS:.4f}")

        # 验证
        model.eval()
        psnr_val = 0
        with torch.no_grad():
            for lr, hr in val_dataloader:
                lr, hr = lr.to(DEVICE), hr.to(DEVICE)
                with torch.cuda.amp.autocast():
                    pred = model(lr)
                psnr_val += psnr(hr.cpu().numpy(), pred.cpu().numpy(), data_range=1.0)
        psnr_val /= len(val_dataloader)
        scheduler.step()

        avg_loss = total_loss / len(train_dataloader)
        current_lr = scheduler.get_last_lr()[0]

        print(f"\nEpoch {epoch+1} | 平均Loss: {avg_loss:.4f} | 验证PSNR: {psnr_val:.2f}")
        print(f"当前学习率: {current_lr:.6f}")

        # 写入日志
        write_log(epoch+1, avg_loss, psnr_val, current_lr)

        # 保存最优模型
        if psnr_val > best_psnr:
            best_psnr = psnr_val
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"✅ 保存最优模型 | 最佳验证PSNR: {best_psnr:.2f}")

    print(f"\n🎉 训练完成！最终最佳验证PSNR: {best_psnr:.2f}")
    print(f"训练日志已保存到: {LOG_FILE}")
    print("请运行 visualize_training.py 生成训练曲线图")