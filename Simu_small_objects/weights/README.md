# 水面分割预训练权重

本目录供 `copy_paste_ship_on_water.py` 使用。

## 已下载（YOLO26 ADE20K 语义分割）

| 文件 | 说明 |
|------|------|
| `yolo26m-sem-ade20k.pt` | 默认使用（中等精度，约 28MB） |
| `yolo26n-sem-ade20k.pt` | 更轻量备选（约 3.4MB） |

官方来源：https://github.com/ultralytics/assets/releases/tag/v8.4.0

脚本配置：

```python
YOLO26_SEM_WEIGHTS = ".../制造目标数据/weights/yolo26m-sem-ade20k.pt"
WATER_MASK_BACKEND = "yolo26_sem_ade20k"
```

## SAM3（可选，需自行授权下载）

1. 申请 https://huggingface.co/facebook/sam3 权限  
2. `huggingface-cli login`  
3. 需要较新 PyTorch（transformers 新版通常要求 torch>=2.6）  
4. 下载到本目录的 `sam3/` 子目录：

```bash
# 在已登录 HF 且 torch 满足要求的环境下执行
huggingface-cli download facebook/sam3 --local-dir ./sam3
```

然后：

```python
WATER_MASK_BACKEND = "sam3"
SAM3_LOCAL_DIR = ".../制造目标数据/weights/sam3"
```

## 重新下载 YOLO 权重

```bash
bash download_weights.sh
```
