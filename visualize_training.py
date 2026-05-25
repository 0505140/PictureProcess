import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os

# 强制指定Windows系统中一定存在的中文字体路径
font_path = "C:/Windows/Fonts/simhei.ttf"
if os.path.exists(font_path):
    font_prop = fm.FontProperties(fname=font_path)
    plt.rcParams['font.family'] = font_prop.get_name()
    plt.rcParams['font.sans-serif'] = [font_prop.get_name()]
else:
    font_path = "C:/Windows/Fonts/msyh.ttc"
    if os.path.exists(font_path):
        font_prop = fm.FontProperties(fname=font_path)
        plt.rcParams['font.family'] = font_prop.get_name()
        plt.rcParams['font.sans-serif'] = [font_prop.get_name()]

plt.rcParams['axes.unicode_minus'] = False

def plot_separate_curves(log_file="training_log.csv"):
    # 读取训练日志
    df = pd.read_csv(log_file)
    
    # ===================== 绘制独立的训练Loss曲线 =====================
    plt.figure(figsize=(12, 6), dpi=150)
    plt.plot(df['Epoch'], df['Train Loss'], 'b-', linewidth=2, label='训练Loss')
    plt.title('动漫超分模型训练Loss曲线', fontsize=14, fontweight='bold', fontproperties=font_prop)
    plt.xlabel('训练轮数 (Epoch)', fontsize=12, fontproperties=font_prop)
    plt.ylabel('平均训练Loss', fontsize=12, fontproperties=font_prop)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(prop=font_prop, fontsize=12)
    plt.tight_layout()
    plt.savefig("training_loss_curve.png", bbox_inches='tight', dpi=150)
    print("✅ 训练Loss曲线已保存到: training_loss_curve.png")
    
    # ===================== 绘制独立的验证PSNR曲线 =====================
    plt.figure(figsize=(12, 6), dpi=150)
    plt.plot(df['Epoch'], df['Val PSNR'], 'r-', linewidth=2, label='验证PSNR')
    
    # 标记最佳PSNR点
    best_psnr = df['Val PSNR'].max()
    best_epoch = df.loc[df['Val PSNR'] == best_psnr, 'Epoch'].values[0]
    plt.scatter(best_epoch, best_psnr, color='green', s=150, zorder=5, 
                label=f'最佳PSNR: {best_psnr:.2f} (Epoch {best_epoch})')
    
    plt.title('动漫超分模型验证PSNR曲线', fontsize=14, fontweight='bold', fontproperties=font_prop)
    plt.xlabel('训练轮数 (Epoch)', fontsize=12, fontproperties=font_prop)
    plt.ylabel('验证PSNR (dB)', fontsize=12, fontproperties=font_prop)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(prop=font_prop, fontsize=12)
    plt.tight_layout()
    plt.savefig("training_psnr_curve.png", bbox_inches='tight', dpi=150)
    print("✅ 验证PSNR曲线已保存到: training_psnr_curve.png")
    
    print(f"\n📊 训练结果总结:")
    print(f"   总训练轮数: {len(df)}")
    print(f"   最佳验证PSNR: {best_psnr:.2f} dB")
    print(f"   最佳模型出现在第 {best_epoch} 轮")
    print(f"   最终训练Loss: {df['Train Loss'].iloc[-1]:.4f}")
    
    # 显示图片
    plt.show()

if __name__ == "__main__":
    plot_separate_curves()