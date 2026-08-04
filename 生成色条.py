import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# 1. 参数设置
DPI = 100  # 控制输出精度
HEIGHT_PIXELS = 682
WIDTH_PIXELS = 140
VMIN, VMAX = -20, 20
TICK_STEP = 2

# 2. 计算图形尺寸（英寸）
height_inch = HEIGHT_PIXELS / DPI
width_inch = WIDTH_PIXELS / DPI

# 3. 创建四段式渐变色
colors = ['#0000FF', '#00FFFF', '#FFFF00', '#FF0000']  # 蓝→青→黄→红
cmap = LinearSegmentedColormap.from_list("custom_gradient", colors, N=256)

# 4. 设置图形（精确像素控制）
fig = plt.figure(figsize=(width_inch, height_inch), dpi=DPI)
ax = fig.add_axes([0.15, 0.05, 0.2, 0.9])  # 留出边距

# 5. 生成颜色条
norm = plt.Normalize(vmin=VMIN, vmax=VMAX)
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
cbar = plt.colorbar(sm, cax=ax, orientation='vertical')

# 6. 设置刻度（-20到20，间隔2）
cbar.set_ticks(np.arange(VMIN, VMAX+1, TICK_STEP))
cbar.ax.tick_params(labelsize=8, width=0.5, length=3)
cbar.set_label('', fontsize=10, rotation=270, labelpad=-5)

# 7. 保存为精确像素尺寸的PNG
plt.savefig('colorbar_682px.png',
           dpi=DPI,
           bbox_inches='tight',
           pad_inches=0.1,
           transparent=True)

plt.close()  # 关闭图形防止内存泄漏
