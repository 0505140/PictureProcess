import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import os
font_path = "C:/Windows/Fonts/simhei.ttf"
if os.path.exists(font_path):
    # 加载SimHei字体
    font_prop = fm.FontProperties(fname=font_path)
    # 设置全局字体
    plt.rcParams['font.family'] = font_prop.get_name()
    plt.rcParams['font.sans-serif'] = [font_prop.get_name()]
else:
    # 备用方案：使用微软雅黑
    font_path = "C:/Windows/Fonts/msyh.ttc"
    if os.path.exists(font_path):
        font_prop = fm.FontProperties(fname=font_path)
        plt.rcParams['font.family'] = font_prop.get_name()
        plt.rcParams['font.sans-serif'] = [font_prop.get_name()]

# 解决负号显示问题
plt.rcParams['axes.unicode_minus'] = False
# 测试pandas
df = pd.DataFrame({'x': [1, 2, 3], 'y': [4, 5, 6]})
print("Pandas安装成功！")

# 测试matplotlib和中文显示
plt.plot(df['x'], df['y'])
plt.title("中文标题测试")
plt.xlabel("X轴")
plt.ylabel("Y轴")
plt.show()