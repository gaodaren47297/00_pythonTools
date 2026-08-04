from screeninfo import get_monitors


# 获取所有连接的显示器信息
monitors = get_monitors()

# 打印每个显示器的分辨率
for monitor in monitors:
    print(f"Monitor: {monitor.name}, Resolution: {monitor.width}x{monitor.height}")

# 检查是否有副屏
if len(monitors) > 1:
    # 假设副屏是第二个显示器
    second_monitor = monitors[1]
    print(f"副屏分辨率: {second_monitor.width}x{second_monitor.height}")
else:
    print("没有副屏")