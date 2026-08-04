import os

import onnx
from onnx import helper, checker
import numpy as np


def add_unsqueeze_to_outputs(model_path, output_path, axes=[1]):
    """
    在ONNX模型的每个输出后添加Unsqueeze节点

    Args:
        model_path: 输入ONNX模型路径
        output_path: 输出ONNX模型路径
        axes: unsqueeze的维度，默认在维度1上添加
    """
    # 加载模型
    model = onnx.load(model_path)

    # 创建新的节点列表
    new_nodes = list(model.graph.node)

    # 获取所有输出
    outputs = list(model.graph.output)

    # 为每个输出创建unsqueeze节点
    for i, output in enumerate(outputs):
        # 创建中间值的名称
        intermediate_name = f"{output.name}_intermediate"
        unsqueezed_name = f"{output.name}_unsqueezed"

        # 创建中间值的信息（复制原输出的类型信息）
        intermediate_value_info = helper.make_tensor_value_info(
            intermediate_name,
            output.type.tensor_type.elem_type,
            None  # shape保持不变
        )

        # # 创建Unsqueeze节点
        # unsqueeze_node = helper.make_node(
        #     'Unsqueeze',
        #     inputs=[intermediate_name],
        #     outputs=[unsqueezed_name],
        #     name=f"Unsqueeze_{i}",
        #     axes=axes
        # )

        # 创建axes常量张量
        axes_tensor = helper.make_tensor(
            name=f"axes_{i}",
            data_type=onnx.TensorProto.INT64,
            dims=[len(axes)],
            vals=axes
        )

        # 添加到初始化器
        model.graph.initializer.append(axes_tensor)

        # 创建Unsqueeze节点，使用两个输入
        unsqueeze_node = helper.make_node(
            'Unsqueeze',
            inputs=[intermediate_name, f"axes_{i}"],  # 两个输入
            outputs=[unsqueezed_name],
            name=f"Unsqueeze_{i}"
        )

        # 获取原输出的shape信息（如果有）
        original_shape = []
        if output.type.tensor_type.shape.dim:
            original_shape = [dim.dim_value for dim in output.type.tensor_type.shape.dim]
            # 计算新shape
            new_shape = original_shape.copy()
            for axis in sorted(axes):
                if axis <= len(new_shape):
                    new_shape.insert(axis, 1)
                else:
                    new_shape.append(1)
        else:
            new_shape = None

        # 创建新的输出信息
        new_output = helper.make_tensor_value_info(
            unsqueezed_name,
            output.type.tensor_type.elem_type,
            new_shape
        )

        # 在原始节点后插入中间值和unsqueeze节点
        # 找到所有使用该输出的节点
        for j, node in enumerate(model.graph.node):
            for k, node_output in enumerate(node.output):
                if node_output == output.name:
                    # 将原始输出改为中间值
                    node.output[k] = intermediate_name

        # 添加中间值和unsqueeze节点
        model.graph.value_info.append(intermediate_value_info)
        new_nodes.append(unsqueeze_node)

        # 替换输出
        model.graph.output.remove(output)
        model.graph.output.append(new_output)

    # 更新图的节点
    model.graph.ClearField('node')
    model.graph.node.extend(new_nodes)

    # 验证模型
    checker.check_model(model)

    # 保存新模型
    onnx.save(model, output_path)
    print(f"模型已保存到: {output_path}")

    return model


# 使用示例：把模型的输出增加一个维度
if __name__ == "__main__":
    onnx_file = "runs/detect/A0_640_newData/weights/person_drone_balloon_target.onnx"  # 替换为你的 ONNX 模型文件路径
    file_name = os.path.basename(onnx_file).split(".")[0]
    onnx_file = onnx_file.replace(file_name, file_name + "_Mul")



    file_name = os.path.basename(onnx_file).split(".")[0]
    onnx_save_file = onnx_file.replace(file_name, file_name + "_Unsqueeze")

    # 在维度0上添加unsqueeze，最后维度使用[-1],多个维度使用[0,  -1]
    model = add_unsqueeze_to_outputs(onnx_file, onnx_save_file, axes=[0])

    # 打印新模型的输出信息
    print("\n新模型的输出信息：")
    for output in model.graph.output:
        print(f"名称: {output.name}")
        shape = [dim.dim_value for dim in output.type.tensor_type.shape.dim]
        print(f"形状: {shape}")
        print()