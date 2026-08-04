import os

import onnx
from onnx import helper, checker
from onnx import TensorProto
import numpy as np


def insert_mul_node_after_specified_node(model_path, target_node_name, output_path,constant_value=1000.0,):
    """
    在指定节点后面插入一个Mul节点

    Args:
        model_path: 原始ONNX模型路径
        target_node_name: 目标节点名称，将在这个节点后面插入Mul节点
        output_path: 修改后的模型保存路径

    Returns:
        修改后的ONNX模型
    """
    # 加载ONNX模型
    model = onnx.load(model_path)

    # 获取计算图
    graph = model.graph

    # 查找目标节点及其索引
    target_node_index = -1
    target_node = None
    for i, node in enumerate(graph.node):
        if node.name == target_node_name:
            target_node_index = i
            target_node = node
            break

    if target_node_index == -1:
        raise ValueError(f"未找到名称为 '{target_node_name}' 的节点")

    print(f"找到目标节点: {target_node.name}, 索引: {target_node_index}")

    # 获取目标节点的输出
    target_output = target_node.output[0]  # 假设节点有单个输出

    # 找到目标节点的下一个节点
    next_node = None
    next_node_index = -1
    for i, node in enumerate(graph.node):
        if i > target_node_index:
            # 检查节点的输入是否包含目标节点的输出
            if target_output in node.input:
                next_node = node
                next_node_index = i
                break

    if next_node is None:
        print("警告: 未找到使用目标节点输出的后续节点，将在图末尾添加新节点")

    # 创建新的中间张量名称
    intermediate_tensor_name = f"{target_node_name}_mul_output"

    # 创建Mul节点的常量输入（标量值，例如2.0）
    constant_tensor_name = f"{target_node_name}_mul_constant"

    # 创建常量节点
    constant_node = helper.make_node(
        'Constant',
        inputs=[],
        outputs=[constant_tensor_name],
        name=f"{target_node_name}_constant",
        value=helper.make_tensor(
            name=constant_tensor_name + '_value',
            data_type=TensorProto.FLOAT,
            dims=[1],
            vals=np.array([constant_value], dtype=np.float32)
        )
    )

    # 创建Mul节点
    mul_node = helper.make_node(
        'Mul',
        inputs=[target_output, constant_tensor_name],  # 输入：原始输出和常量
        outputs=[intermediate_tensor_name],
        name=f"{target_node_name}_mul"
    )

    # 更新图
    # 如果找到了下一个节点，更新其输入
    if next_node:
        print(f"找到后续节点: {next_node.name}")

        # 替换下一个节点中的输入
        new_inputs = []
        for input_name in next_node.input:
            if input_name == target_output:
                new_inputs.append(intermediate_tensor_name)  # 替换为Mul节点的输出
            else:
                new_inputs.append(input_name)

        # 更新下一个节点的输入
        next_node.input[:] = new_inputs

        # 在目标节点之后插入新节点
        # 先插入常量节点，再插入Mul节点
        graph.node.insert(target_node_index + 1, constant_node)
        graph.node.insert(target_node_index + 2, mul_node)
    else:
        # 如果没有找到后续节点，在末尾添加
        graph.node.extend([constant_node, mul_node])

        # 将Mul节点的输出添加到图的输出中
        new_output = helper.make_tensor_value_info(
            intermediate_tensor_name,
            TensorProto.FLOAT,
            None  # 形状未知，可以从原始输出推断
        )
        graph.output.append(new_output)

    # 更新图的价值信息（可选但推荐）
    update_value_info(graph, target_output, intermediate_tensor_name)

    # 验证模型
    try:
        checker.check_model(model)
        print("模型验证通过")
    except Exception as e:
        print(f"模型验证失败: {e}")
        # 即使验证失败，我们仍然返回模型，可能某些情况下验证会出错

    # 保存修改后的模型
    onnx.save(model, output_path)
    print(f"修改后的模型已保存到: {output_path}")

    return model


def update_value_info(graph, original_output_name, new_output_name):
    """
    更新图的值信息，复制原始输出的值信息到新的输出
    """
    # 查找原始输出的值信息
    original_value_info = None
    for value_info in graph.value_info:
        if value_info.name == original_output_name:
            original_value_info = value_info
            break

    # 如果找到了，为新的输出创建类似的值信息
    if original_value_info:
        new_value_info = helper.make_tensor_value_info(
            new_output_name,
            original_value_info.type.tensor_type.elem_type,
            [dim.dim_value for dim in original_value_info.type.tensor_type.shape.dim]
        )
        graph.value_info.append(new_value_info)



# 使用示例
if __name__ == "__main__":
    # 示例1：使用完整函数
    onnx_file = "runs/detect/A0_640_newData/weights/person_drone_balloon_target.onnx"  # 替换为你的 ONNX 模型文件路径
    file_name = os.path.basename(onnx_file).split(".")[0]
    onnx_save_file = onnx_file.replace(file_name, file_name + "_Mul")

    try:
        model = insert_mul_node_after_specified_node(
            model_path=onnx_file,  # 替换为您的模型路径
            target_node_name="/model.23/Sigmoid",  # 替换为您想要插入的节点名称
            output_path=onnx_save_file,
            constant_value=1000.0  # 可以修改为需要的值
        )
    except Exception as e:
        print(f"执行出错: {e}")

    print("完成！")