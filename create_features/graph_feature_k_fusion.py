import os
import glob
import torch
from tqdm import tqdm
import argparse


def parse_protein_records(txt_file):
    """解析蛋白质记录文件，返回蛋白质ID和标签的字典"""
    protein_data = {}
    with open(txt_file, 'r') as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        if lines[i].startswith('>'):
            protein_id = lines[i].strip()[1:]  # 去掉">"符号
            sequence = lines[i + 1].strip()
            labels = lines[i + 2].strip()

            # 将标签字符串转换为整数张量
            label_tensor = torch.tensor([int(char) for char in labels], dtype=torch.long)

            # 存储数据
            protein_data[protein_id] = {
                'sequence': sequence,
                'labels': label_tensor,
                'length': len(sequence)
            }

            i += 3  # 移动到下一个记录
        else:
            i += 1  # 跳过空行或格式错误的行

    return protein_data


def k_neighbor_feature_fusion(data: torch.Tensor, edge_index: torch.Tensor,
                              edge_attr: torch.Tensor, k: int, protein_id: str = ""):
    """
    对蛋白质图进行k近邻特征融合，处理无边的情况

    参数:
        data: 节点特征 [num_nodes, feature_dim]
        edge_index: 边索引 [2, num_edges] 或 [0]
        edge_attr: 边权重 [num_edges] 或 [0]
        k: 邻居数量(包含自身)
        protein_id: 蛋白质ID (用于调试)

    返回:
        融合后的新节点特征 [num_nodes, feature_dim]
    """
    num_nodes = data.size(0)
    if num_nodes == 0:
        return data

    # 创建新的特征矩阵
    new_x = torch.zeros_like(data)

    # 检查是否有边
    has_edges = False
    if edge_index is not None:
        # 检查不同形状的edge_index
        if edge_index.dim() == 2 and edge_index.size(1) > 0:  # 标准格式 [2, num_edges]
            has_edges = True
        elif edge_index.dim() == 1 and edge_index.size(0) > 0:  # 非常规格式但可能有边
            has_edges = True

    # 构建邻接字典 {节点: [(邻居, 权重)]} - 只在有边时使用
    adj_dict = {}
    for i in range(num_nodes):
        adj_dict[i] = []

    if has_edges:
        # 确保edge_index是2维的
        if edge_index.dim() == 1:
            # 转换1维边索引为2维
            edge_index = edge_index.view(2, -1)

        # 填充邻接字典 (考虑无向图)
        for idx in range(edge_index.size(1)):
            src = edge_index[0, idx].item()
            dst = edge_index[1, idx].item()

            # 处理边权重
            if edge_attr is not None and idx < edge_attr.size(0):
                weight = edge_attr[idx].item()
            else:
                weight = 1.0  # 默认权重

            # 添加到源节点的邻居
            if dst not in [n for n, _ in adj_dict[src]]:
                adj_dict[src].append((dst, weight))

            # 添加到目标节点的邻居 (无向图)
            if src not in [n for n, _ in adj_dict[dst]]:
                adj_dict[dst].append((src, weight))

    # 对每个节点进行处理
    for node in range(num_nodes):
        # 1. 获取当前节点特征
        node_feature = data[node]

        # 2. 初始化邻居列表
        selected_nodes = []

        # 3. 如果有边，优先选择图邻居
        if has_edges:
            neighbors = adj_dict.get(node, [])
            sorted_neighbors = sorted(neighbors, key=lambda x: x[1], reverse=True)

            # 选择邻居节点 (排除自身)
            for neighbor, _ in sorted_neighbors:
                if len(selected_nodes) >= k - 1:
                    break
                if neighbor != node:
                    selected_nodes.append(neighbor)

        # 4. 补充序列邻居 (无边或邻居不足)
        if len(selected_nodes) < k - 1:
            need_more = (k - 1) - len(selected_nodes)
            selected_set = set(selected_nodes)

            # 边界处理策略：
            if node == 0:  # 最左节点：只能向右取
                # 从最近的右边节点开始
                right = node + 1
                while need_more > 0 and right < num_nodes:
                    if right != node and right not in selected_set:
                        selected_nodes.append(right)
                        selected_set.add(right)
                        need_more -= 1
                    right += 1

            elif node == num_nodes - 1:  # 最右节点：只能向左取
                # 从最近的左边节点开始
                left = node - 1
                while need_more > 0 and left >= 0:
                    if left != node and left not in selected_set:
                        selected_nodes.append(left)
                        selected_set.add(left)
                        need_more -= 1
                    left -= 1

            else:  # 中间节点：先左后右交替
                # 从最近的邻居开始
                distance = 1
                while need_more > 0 and (node - distance >= 0 or node + distance < num_nodes):
                    # 左边节点
                    if node - distance >= 0:
                        left = node - distance
                        if left != node and left not in selected_set:
                            selected_nodes.append(left)
                            selected_set.add(left)
                            need_more -= 1
                            if need_more == 0: break

                    # 右边节点
                    if need_more > 0 and node + distance < num_nodes:
                        right = node + distance
                        if right != node and right not in selected_set:
                            selected_nodes.append(right)
                            selected_set.add(right)
                            need_more -= 1
                            if need_more == 0: break

                    distance += 1

        # 5. 特征融合 (包含自身)
        all_nodes = [node] + selected_nodes[:k - 1]  # 确保不超过k-1个邻居

        # 特殊情况处理：如果没有任何邻居，直接使用当前节点
        if len(all_nodes) == 1:
            new_feature = node_feature.clone()
        else:
            features = data[all_nodes]
            new_feature = torch.mean(features, dim=0)

        # 6. 存储新特征
        new_x[node] = new_feature

    return new_x


def process_protein_files(graph_dir: str, output_dir: str, protein_data: dict, k: int):
    """处理所有蛋白质图文件，包括无边的情况"""
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)

    # 获取所有.pt文件
    pt_files = glob.glob(os.path.join(graph_dir, "*.pt"))

    print(f"找到 {len(pt_files)} 个蛋白质图文件")
    print(f"开始特征融合 (k={k})...")

    processed_count = 0
    skipped_count = 0
    no_edge_count = 0  # 记录无边蛋白质的数量

    # 处理每个文件
    for pt_file in tqdm(pt_files, desc="处理蛋白质图"):
        # 从文件名中提取蛋白质ID
        protein_id = os.path.basename(pt_file).replace("_data.pt", "")

        # 检查是否有对应的蛋白质记录
        if protein_id not in protein_data:
            skipped_count += 1
            continue

        # 加载图数据
        try:
            graph = torch.load(pt_file, weights_only=False)
        except Exception as e:
            print(f"错误加载文件 {pt_file}: {e}")
            skipped_count += 1
            continue

        # 提取图数据组件
        x = graph.x if hasattr(graph, 'x') else None
        edge_index = graph.edge_index if hasattr(graph, 'edge_index') else None
        edge_attr = graph.edge_attr if hasattr(graph, 'edge_attr') else None

        # 验证数据完整性
        if x is None:
            print(f"文件 {pt_file} 缺少节点特征，跳过")
            skipped_count += 1
            continue

        # 处理不同形状的edge_index
        has_edges = False
        if edge_index is None:
            # 没有边索引，创建空的
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        else:
            # 检查维度
            if edge_index.dim() == 2:
                # 标准格式 [2, num_edges]
                has_edges = edge_index.size(1) > 0
            elif edge_index.dim() == 1:
                # 非常规格式 [0] 或 [num_edges * 2]
                if edge_index.size(0) == 0:
                    # 转换为标准格式 [2, 0]
                    edge_index = torch.zeros((2, 0), dtype=torch.long)
                else:
                    # 尝试转换为标准格式
                    if edge_index.size(0) % 2 == 0:
                        edge_index = edge_index.view(2, -1)
                        has_edges = edge_index.size(1) > 0
                    else:
                        print(f"警告: 蛋白质 {protein_id} 的边索引格式异常，跳过")
                        skipped_count += 1
                        continue
            else:
                print(f"警告: 蛋白质 {protein_id} 的边索引维度异常，跳过")
                skipped_count += 1
                continue

        # 处理边属性
        if edge_attr is None or edge_attr.numel() == 0:
            # 创建默认边属性
            if has_edges:
                edge_attr = torch.ones(edge_index.size(1))
            else:
                edge_attr = torch.zeros(0)

        # 验证节点数量与序列长度匹配
        protein_info = protein_data[protein_id]
        if x.size(0) != protein_info['length']:
            print(f"警告: 蛋白质 {protein_id} 节点数({x.size(0)})与序列长度({protein_info['length']})不匹配")
            skipped_count += 1
            continue

        # 应用特征融合
        try:
            new_x = k_neighbor_feature_fusion(x, edge_index, edge_attr, k, protein_id)
        except Exception as e:
            print(f"处理蛋白质 {protein_id} 时出错: {e}")
            skipped_count += 1
            continue

        # 创建新的图数据对象
        new_graph = type(graph)()
        new_graph.x = new_x

        # 关键修改：使用处理后的边信息，而不是原始边信息
        new_graph.edge_index = edge_index
        new_graph.edge_attr = edge_attr

        # 添加标签
        if hasattr(graph, 'y'):
            new_graph.y = graph.y
        else:  # 从文本文件添加标签
            new_graph.y = protein_data[protein_id]['labels']

        # 保存处理后的图
        output_path = os.path.join(output_dir, f"{protein_id}_data.pt")
        torch.save(new_graph, output_path)
        processed_count += 1

        # 更新无边计数
        if not has_edges:
            no_edge_count += 1

    print(f"\n处理完成!")
    print(f"成功处理: {processed_count} 个蛋白质")
    print(f"无边蛋白质: {no_edge_count} 个")
    print(f"跳过: {skipped_count} 个蛋白质")
    print(f"输出目录: {output_dir}")


def main():
    # 设置命令行参数
    parser = argparse.ArgumentParser(description='蛋白质图特征融合工具')
    parser.add_argument('--graph_dir', type=str, required=True,
                        help='包含蛋白质图(.pt文件)的目录')
    parser.add_argument('--label_file', type=str, required=True,
                        help='包含蛋白质序列和标签的文本文件')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='输出处理后的蛋白质图的目录')
    parser.add_argument('--k', type=int, required=True,
                        help='邻居数量(包含自身节点)')

    args = parser.parse_args()

    # 解析蛋白质记录文件
    print(f"解析标签文件: {args.label_file}")
    protein_data = parse_protein_records(args.label_file)
    print(f"找到 {len(protein_data)} 个蛋白质记录")

    # 处理所有蛋白质图文件
    process_protein_files(args.graph_dir, args.output_dir, protein_data, args.k)


if __name__ == "__main__":
    main()