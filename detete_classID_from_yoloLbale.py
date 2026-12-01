import os
from pathlib import Path


def remove_classes_from_yolo(file_path, classes_to_remove, inplace=False):
    """
    从单个 YOLO 标签文件中删除指定类别的标签行。

    Args:
        file_path (str | Path): YOLO 标签文件路径 (.txt)
        classes_to_remove (set | list | int): 要删除的类别 ID（支持单个 int 或集合/列表）
        inplace (bool): 是否原地修改文件。False 则返回过滤后的内容字符串。

    Returns:
        str | None: inplace=False 时返回过滤后的文本；inplace=True 时直接写文件，返回 None
    """
    # 统一转为 set，方便 O(1) 查找
    if isinstance(classes_to_remove, int):
        remove_set = {classes_to_remove}
    else:
        remove_set = set(classes_to_remove)
    if "classes.txt" in str(file_path):
        print(f"  [跳过] {file_path} | 因为它是类别列表文件")
        return None

    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    kept_lines = []
    removed_count = 0
    for line in lines:
        stripped = line.strip()
        if not stripped:
            # 保留空行（或根据需要跳过）
            kept_lines.append(line)
            continue
        class_id = int(stripped.split()[0])
        if class_id in remove_set:
            removed_count += 1
            continue  # 跳过该行，即删除
        kept_lines.append(line)

    if inplace:
        with open(file_path, 'w', encoding='utf-8') as f:
            f.writelines(kept_lines)
        print(f"  [文件] {file_path} | 删除 {removed_count} 个标签 | 剩余 {len(kept_lines)} 个标签")
        return None
    else:
        return ''.join(kept_lines)


def batch_remove_classes(label_dir, classes_to_remove, inplace=True):
    """
    批量处理一个目录下所有 .txt YOLO 标签文件。

    Args:
        label_dir (str | Path): 标签文件夹路径
        classes_to_remove (set | list | int): 要删除的类别 ID
        inplace (bool): 是否原地修改
    """
    label_dir = Path(label_dir)
    if not label_dir.exists():
        raise FileNotFoundError(f"标签目录不存在: {label_dir}")

    txt_files = sorted(label_dir.glob('*.txt'))
    print(f"找到 {len(txt_files)} 个标签文件，准备删除类别: {classes_to_remove}")

    for txt_file in txt_files:
        remove_classes_from_yolo(txt_file, classes_to_remove, inplace=inplace)

    print("处理完成！")


# ==================== 使用示例 ====================
if __name__ == '__main__':
    # ---------- 示例 1: 处理单个文件，删除类别 0 ----------
    # result = remove_classes_from_yolo('test.txt', classes_to_remove=0, inplace=False)
    # print(result)

    # ---------- 示例 2: 批量处理，删除类别 0 和 3 ----------
    batch_remove_classes(
        label_dir=fr'/home/gaoping/0workspace/01project/CSY2681(2526二期)/project-singleShip/dataset_RGBship20260607/RGBship_parts20260424/val/labels/',
        classes_to_remove=[4],
        inplace=True
    )

    # ---------- 示例 3: 原地修改单文件 ----------
    # remove_classes_from_yolo('test.txt', classes_to_remove={0, 2, 5}, inplace=True)
    pass
