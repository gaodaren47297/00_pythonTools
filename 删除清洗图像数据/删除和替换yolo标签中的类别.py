import os
import argparse


def process_yolo_labels(input_dir, output_dir):
    """
    处理YOLO标签文件：
    - 删除类别为0的框
    - 将类别为1的框改为类别0

    Args:
        input_dir: 输入标签文件目录
        output_dir: 输出标签文件目录
    """

    # 确保输出目录存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 处理每个标签文件
    for filename in os.listdir(input_dir):
        if filename.endswith('.txt'):
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)

            process_single_file(input_path, output_path)

    print(f"处理完成！输出文件保存在: {output_dir}")


def process_single_file(input_path, output_path):
    """
    处理单个YOLO标签文件
    """
    processed_lines = []

    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        for line in lines:
            line = line.strip()
            if not line:  # 跳过空行
                continue

            parts = line.split()
            if len(parts) < 5:
                continue  # 跳过格式不正确的行

            class_id = int(parts[0])

            # 删除类别为0的框
            if class_id == 0:
                continue

            # 将类别为1的框改为0
            if class_id == 1:
                parts[0] = '0'
                processed_line = ' '.join(parts)
                processed_lines.append(processed_line)

            # 其他类别保持不变（如果需要保留其他类别）
            # else:
            #     processed_lines.append(line)

        # 写入处理后的内容
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(processed_lines))

    except Exception as e:
        print(f"处理文件 {input_path} 时出错: {e}")


def main():
    parser = argparse.ArgumentParser(description='处理YOLO标签文件：删除类别0，将类别1改为0')
    parser.add_argument('--input_dir', type=str, required=True, help='输入标签文件目录')
    parser.add_argument('--output_dir', type=str, required=True, help='输出标签文件目录')

    args = parser.parse_args()

    process_yolo_labels(args.input_dir, args.output_dir)


# 如果直接运行脚本，使用示例
if __name__ == "__main__":
    # 使用方法1：通过命令行参数
    # python script.py --input_dir /path/to/input --output_dir /path/to/output

    # 使用方法2：直接指定路径
    input_directory = "/home/gaoping/0workspace/01project/Nei_meng_20250925_171203_yolo/labels"  # 修改为您的输入目录
    output_directory = "/home/gaoping/0workspace/01project/Nei_meng_20250925_171203_yolo/new"  # 修改为您的输出目录

    process_yolo_labels(input_directory, output_directory)