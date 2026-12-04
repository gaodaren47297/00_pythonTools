import asyncio
from ultralytics.data.converter import convert_ndjson_to_yolo

# 从该位置下载对应的ndjson文件：https://platform.ultralytics.com/dvning-dvning?tab=datasets
asyncio.run(convert_ndjson_to_yolo("/home/gaoping/下载/balloon.ndjson", output_path="/home/gaoping/桌面/temp_data/"))