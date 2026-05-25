import cv2
import torch
import numpy as np

# ===================== 可调节参数（已针对40轮模型优化）=====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "best_anime_sr_final.pth"  # 训练生成的最优模型
SCALE = 4
SHARPEN_STRENGTH = 1.6  # 提高锐化强度，让线条更锐利
DENOISE_STRENGTH = 2    # 轻量去噪，只去除背景轻微噪点

# ===================== 中文兼容读写 =====================
def cv_imread(file_path):
    cv_img = cv2.imdecode(np.fromfile(file_path,dtype=np.uint8),-1)
    return cv_img

def cv_imwrite(file_path, img):
    cv2.imencode('.png', img)[1].tofile(file_path)

# ===================== 修复后的动漫专用锐化算法 =====================
def unsharp_mask(img, strength=1.5, radius=1, sigma_color=50, sigma_space=50):
    # 双边滤波：保留边缘的同时平滑噪声
    blurred = cv2.bilateralFilter(img, d=radius*2+1, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    mask = cv2.subtract(img, blurred)
    mask = np.clip(mask, -20, 20)  # 限制掩模最大值，防止过度锐化
    # 显式指定输出类型，解决数据类型不匹配错误
    sharpened = cv2.addWeighted(img, 1.0, mask, strength, 0.0, dtype=cv2.CV_8U)
    return sharpened

# ===================== 加载模型 =====================
from train import UltimateAnimeSR
model = UltimateAnimeSR()
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE).eval()

# 启用自动混合精度推理
torch.backends.cudnn.benchmark = True

# ===================== 超分主函数 =====================
def super_resolve(img_path, save_path="Enhangce/Pro/pro_ori1.png"):
    lr = cv_imread(img_path)
    if lr is None:
        print("❌ 图片读取失败！请检查路径是否正确")
        return
    h, w = lr.shape[:2]
    print(f"原图尺寸: {w}x{h}")

    # 分离YCrCb通道（仅超分亮度通道，色彩通道插值）
    ycrcb = cv2.cvtColor(lr, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)

    # 亮度通道超分（自动混合精度）
    y_tensor = torch.from_numpy(y / 255.0).float().unsqueeze(0).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        with torch.cuda.amp.autocast():
            y_sr = model(y_tensor)
    y_sr = np.clip(y_sr.squeeze().cpu().numpy() * 255, 0, 255).astype(np.uint8)

    # 色彩通道双三次插值放大
    cr_sr = cv2.resize(cr, (w*SCALE, h*SCALE), interpolation=cv2.INTER_CUBIC)
    cb_sr = cv2.resize(cb, (w*SCALE, h*SCALE), interpolation=cv2.INTER_CUBIC)

    # 合并通道
    merge_img = cv2.merge((y_sr, cr_sr, cb_sr))
    result = cv2.cvtColor(merge_img, cv2.COLOR_YCrCb2BGR)

    # 后处理流水线（针对40轮模型优化）
    # 1. 轻量去噪（只去除背景的轻微噪点，不影响主体细节）
    result = cv2.fastNlMeansDenoisingColored(result, None, h=DENOISE_STRENGTH, hColor=DENOISE_STRENGTH, templateWindowSize=7, searchWindowSize=21)
    
    # 2. 双边锐化（强化线条，不增加噪点）
    result = unsharp_mask(result, strength=SHARPEN_STRENGTH, radius=1)
    
    # 3. 自适应对比度增强（提高画面通透度）
    lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))  # 提高对比度增强强度
    l_clahe = clahe.apply(l)
    lab_clahe = cv2.merge((l_clahe, a, b))
    result = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
    
    # 4. 轻微抗锯齿（保留锐利度的同时消除边缘锯齿）
    result = cv2.GaussianBlur(result, (0, 0), 0.15)

    # 保存结果
    cv_imwrite(save_path, result)
    print(f"\n✅ 超分完成！已保存到：{save_path}")
    print(f"超分后尺寸: {w*SCALE}x{h*SCALE}")

if __name__ == "__main__":
    # 把你的低清图改名为test_lr.png放在Enhangce/Ori文件夹下
    super_resolve("Enhangce/Ori/ori1.png")