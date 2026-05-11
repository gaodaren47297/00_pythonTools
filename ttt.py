import os
import shutil

import tqdm


# #删除指定文件名的文件夹
# def rm_defineDIR(path,dirname):
#     files=os.listdir(path)
#     files=tqdm.tqdm(files)
#     for file in files:
#         filepath = os.path.join(path,file)
#         if os.path.isfile(filepath):
#             continue
#         if os.path.isdir(filepath) and dirname==file:
#             shutil.rmtree(filepath)
#         elif os.path.isdir(filepath):
#             rm_defineDIR(filepath,dirname)    #遍历删除
#
# path=rf"E:\02dataset\droneData\UAV123\Dataset_UAV123"
# name="annotations"
# # rm_defineDIR(path,name)
#
# f = 1 / 298.257223565  # 基准椭球体的极扁率 f=(a-b)/ass
# e2=f*(2-f)
# print(e2)

import numpy as np

data = np.random.rand(1,4,1,7).astype(np.float32)  # 你的实际数据
data.tofile("input0.bin")
