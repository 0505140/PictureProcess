import cv2
import numpy as np
import os

def generate_anime_lr(hr_img, scale=4, noise_level=10):
    h, w = hr_img.shape[:2]
    # 双三次下采样
    lr_img = cv2.resize(hr_img, (w//scale, h//scale), interpolation=cv2.INTER_CUBIC)
    # 添加模拟扫描噪声（动漫图像特有的噪声）
    noise = np.random.normal(0, noise_level, lr_img.shape).astype(np.int16)
    lr_img = np.clip(lr_img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return lr_img

# 高清图像文件夹
hr_folder = 'anime_train_hr'
# 生成的低分辨率图像文件夹
lr_folder = 'anime_train_lr_x4'
os.makedirs(lr_folder, exist_ok=True)

for img_name in os.listdir(hr_folder):
    if img_name.endswith(('.jpg', '.png', '.jpeg')):
        hr_img = cv2.imread(os.path.join(hr_folder, img_name))
        lr_img = generate_anime_lr(hr_img)
        cv2.imwrite(os.path.join(lr_folder, img_name), lr_img)