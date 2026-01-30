import os
import numpy as np
import torch
from torch_geometric.data import Data
import traceback


def integrate_pssm_features(graph_path, pssm_path, output_path):
    """
    将PSSM特征整合到蛋白质图的节点特征中

    参数:
        graph_path (str): 图数据文件路径
        pssm_path (str): PSSM特征文件路径
        output_path (str): 输出文件路径

    返回:
        bool: 处理是否成功
        str: 错误信息（成功时为None）
    """
    try:
        # 提取蛋白质ID用于错误报告
        protein_id = os.path.basename(graph_path).split('_data.pt')[0]

        # 加载原始图数据
        if not os.path.exists(graph_path):
            return False, f"图文件不存在: {graph_path}"

        graph_data = torch.load(graph_path, weights_only=False)

        # 加载PSSM特征
        if not os.path.exists(pssm_path):
            return False, f"PSSM文件不存在: {pssm_path}"

        pssm_features = np.load(pssm_path)

        # 验证序列长度一致性
        num_nodes = graph_data.x.size(0)
        if num_nodes != pssm_features.shape[0]:
            return False, (f"序列长度不匹配: 图节点数={num_nodes}, "
                           f"PSSM特征数={pssm_features.shape[0]}")

        # 转换PSSM为PyTorch张量并标准化
        pssm_tensor = torch.tensor(pssm_features, dtype=torch.float32)
        pssm_tensor = (pssm_tensor - pssm_tensor.mean(dim=0)) / (pssm_tensor.std(dim=0) + 1e-8)

        # 拼接原始特征和PSSM特征
        updated_x = torch.cat([graph_data.x, pssm_tensor], dim=1)

        # 创建新的图数据对象
        updated_graph = Data(
            x=updated_x,
            edge_index=graph_data.edge_index,
            edge_attr=graph_data.edge_attr
        )

        # 确保输出目录存在
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # 保存更新后的图数据
        torch.save(updated_graph, output_path)

        return True, None

    except Exception as e:
        error_msg = f"处理 {protein_id} 时出错: {str(e)}\n{traceback.format_exc()}"
        return False, error_msg


def process_all_proteins(graph_dir, pssm_dir, output_dir):
    """
    处理目录下所有蛋白质数据

    参数:
        graph_dir (str): 图数据文件目录
        pssm_dir (str): PSSM特征文件目录
        output_dir (str): 输出文件目录
    """
    # 统计变量
    processed_count = 0
    error_count = 0
    skipped_count = 0

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    print(f"开始处理蛋白质图数据...")
    print(f"图数据目录: {graph_dir}")
    print(f"PSSM目录: {pssm_dir}")
    print(f"输出目录: {output_dir}")
    print("-" * 60)

    # 遍历图数据目录中的所有文件
    for filename in os.listdir(graph_dir):
        if filename.endswith("_data.pt"):
            # 提取蛋白质ID
            protein_id = filename.replace("_data.pt", "")

            # 构建文件路径
            graph_path = os.path.join(graph_dir, filename)
            pssm_path = os.path.join(pssm_dir, f"{protein_id}_pssm.npy")
            output_path = os.path.join(output_dir, filename)  # 保持相同文件名

            # 检查PSSM文件是否存在
            if not os.path.exists(pssm_path):
                print(f"跳过 {protein_id}: PSSM文件不存在")
                skipped_count += 1
                continue

            # 处理当前蛋白质
            success, error_msg = integrate_pssm_features(
                graph_path, pssm_path, output_path
            )

            if success:
                # 验证新特征维度
                updated_graph = torch.load(output_path, weights_only=False)
                new_dim = updated_graph.x.size(1)
                print(f"成功处理 {protein_id}: 新特征维度={new_dim}")
                processed_count += 1
            else:
                print(f"处理失败 {protein_id}: {error_msg.splitlines()[0]}")  # 只打印第一行错误
                error_count += 1

    # 打印汇总报告
    print("\n" + "=" * 60)
    print("处理完成! 汇总报告:")
    print(f"成功处理: {processed_count} 个蛋白质")
    print(f"处理失败: {error_count} 个蛋白质")
    print(f"跳过处理: {skipped_count} 个 (缺少PSSM文件)")
    print(f"输出目录: {output_dir}")
    print("=" * 60)


# 使用示例
if __name__ == "__main__":
    # 配置目录路径
    GRAPH_DATA_DIR = "./features/protein_graph-feature"  # 原始图数据目录
    PSSM_FEATURES_DIR = "./PSSM/features/RNA-495_Train"  # PSSM特征目录
    OUTPUT_DIR = "./features/graph-feature_with_pssm"  # 整合后的输出目录

    # 执行处理
    process_all_proteins(
        graph_dir=GRAPH_DATA_DIR,
        pssm_dir=PSSM_FEATURES_DIR,
        output_dir=OUTPUT_DIR
    )