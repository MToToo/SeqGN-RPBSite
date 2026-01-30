import torch
import esm
import os
import numpy as np
import sys
from tqdm import tqdm
import urllib.request
import torch.hub


def download_with_progress(url, fname):
    """
    下载文件并显示进度条
    """
    # 确保目标目录存在
    os.makedirs(os.path.dirname(fname), exist_ok=True)

    def reporthook(blocknum, blocksize, totalsize):
        readsofar = blocknum * blocksize
        if totalsize > 0:
            percent = readsofar * 1e2 / totalsize
            bar.update(readsofar - bar.n)  # 更新进度条
        else:
            bar.total = readsofar
            bar.update(blocksize)

    with tqdm(total=100, desc=f"下载模型: {os.path.basename(fname)}", unit="B", unit_scale=True , ascii=True) as bar:
        urllib.request.urlretrieve(url, fname, reporthook)


def custom_load_state_dict_from_url(url, *args, **kwargs):
    """
    包装 torch.hub.load_state_dict_from_url，添加进度条并支持自定义模型目录
    """
    # 获取缓存目录
    cache_dir = torch.hub.get_dir()  # 使用 torch.hub.set_dir 设置的目录
    fname = os.path.join(cache_dir, url.split("/")[-1])

    # 检查文件是否已存在
    if not os.path.exists(fname):
        print(f"模型尚未缓存，正在从 {url} 下载到 {fname}...")
        download_with_progress(url, fname)
    else:
        print(f"使用缓存的模型: {fname}")

    # 调用原始的 load_state_dict_from_url
    return original_load_state_dict_from_url(url, *args, **kwargs)


# 保存原始函数并替换
original_load_state_dict_from_url = torch.hub.load_state_dict_from_url
torch.hub.load_state_dict_from_url = custom_load_state_dict_from_url


def read_fasta(filename):
    """
    解析包含蛋白质序列和标签的 .txt 文件。
    支持两种格式：
    1. 名称 + 序列 + 标签1 + 标签2（4行）
    2. 名称 + 序列 + 标签1（3行）
    返回：字典，键为序列名称，值为 (序列, 标签1, 标签2) 的元组，标签2为None（单标签格式）
    """
    with open(filename, 'r') as file:
        sequences = {}
        name = None
        seq = ""
        label1 = ""
        label2 = None
        state = 0  # 0: 等待名称, 1: 读取序列, 2: 读取标签1, 3: 读取标签2

        for line in file:
            line = line.strip()
            if line.startswith('>'):
                # 保存上一条记录（如果存在）
                if name is not None and seq and label1:
                    sequences[name] = (seq, label1, label2)
                name = line[1:]  # 移除 '>' 符号
                seq = ""
                label1 = ""
                label2 = None
                state = 1  # 切换到读取序列
            elif state == 1:
                seq += line
                state = 2  # 切换到读取标签1
            elif state == 2:
                label1 += line
                state = 3  # 切换到读取标签2（可能不存在）
            elif state == 3:
                label2 = line
                state = 0  # 完成一条记录，等待新名称

        # 保存最后一条记录
        if name is not None and seq and label1:
            sequences[name] = (seq, label1, label2)

        # 验证序列和标签长度
        for name, (seq, lbl1, lbl2) in sequences.items():
            if len(seq) != len(lbl1):
                raise ValueError(f"Sequence and label1 length mismatch for {name}: "
                                 f"seq_len={len(seq)}, label1_len={len(lbl1)}")
            if lbl2 is not None and len(seq) != len(lbl2):
                raise ValueError(f"Sequence and label2 length mismatch for {name}: "
                                 f"seq_len={len(seq)}, label2_len={len(lbl2)}")

        return sequences


def main():
    # 检查命令行参数
    if len(sys.argv) < 2:
        print("Usage: python ESM2_Protein_RNA_Binding_Site_Prediction.py <protein_seq_txt_file> [device_index] [window_size] [stride] [model_dir]")
        sys.exit(1)

    # 获取命令行参数
    fasta_file = sys.argv[1]
    device_index = sys.argv[2] if len(sys.argv) > 2 else '0'
    device = torch.device(f"cuda:{device_index}" if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    window_size = int(sys.argv[3]) if len(sys.argv) > 3 else 1000  # 默认窗口大小 1000
    stride = int(sys.argv[4]) if len(sys.argv) > 4 else 500  # 默认步幅 500
    model_dir = sys.argv[5] if len(sys.argv) > 5 else os.path.join(os.getcwd(), "esm2models")  # 默认模型目录
    print(f"窗口大小: {window_size}, 步幅: {stride}, 模型目录: {model_dir}")

    # 设置 torch.hub 的缓存目录
    os.makedirs(model_dir, exist_ok=True)
    torch.hub.set_dir(model_dir)

    # 读取蛋白质序列和标签
    sequences = read_fasta(fasta_file)

    # 基础输出目录
    base_output_dir = os.path.splitext(os.path.basename(fasta_file))[0]
    output_dir = f"./ESM-2/esm2-{base_output_dir}_w{window_size}_s{stride}"

    representation_dir = os.path.join(output_dir, "representations")
    contact_map_dir = os.path.join(output_dir, "contact_maps")
    label_dir = os.path.join(output_dir, "labels")  # 标签输出目录

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(representation_dir, exist_ok=True)
    os.makedirs(contact_map_dir, exist_ok=True)
    os.makedirs(label_dir, exist_ok=True)

    # 加载 ESM-2 模型
    print("开始加载 ESM-2 模型...")
    model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()  # 移除 model_dir 参数
    batch_converter = alphabet.get_batch_converter()
    model.eval()
    model.to(device)
    print("模型加载完成。")

    # 分割蛋白质序列为子序列
    def split_sequence(seq, window_size, stride):
        subseqs = []
        seq_len = len(seq)

        # 强制覆盖开头部分
        subseqs.append(seq[:window_size])

        # 滑动窗口分割
        for start in range(0, seq_len - window_size, stride):
            subseqs.append(seq[start:start + window_size])

        # 强制覆盖结尾部分
        if seq_len > window_size:
            subseqs.append(seq[-window_size:])

        return subseqs

    # 存储跳过的蛋白质序列名称
    skipped_sequences = []

    # 处理每个蛋白质序列
    for name, (seq, label1, label2) in tqdm(sequences.items(), desc="Process each protein sequence", ascii=True):
        try:
            seq_len = len(seq)

            # 保存标签
            label1_array = np.array([int(c) for c in label1], dtype=np.int8)
            save_dict = {"label1": label1_array}
            if label2 is not None:
                label2_array = np.array([int(c) for c in label2], dtype=np.int8)
                save_dict["label2"] = label2_array
            label_file = os.path.join(label_dir, f"{name}_labels.npz")
            np.savez(label_file, **save_dict)

            if seq_len <= window_size:
                subseqs = [seq]
            else:
                subseqs = split_sequence(seq, window_size=window_size, stride=stride)

            # 初始化完整的接触图和表示
            full_contact_map = np.zeros((seq_len, seq_len))
            full_representation = np.zeros((seq_len, 1280))
            count_map = np.zeros(seq_len)

            start_idx = 0

            # 为每个分割的子序列进行预测
            for i, subseq in enumerate(subseqs):
                batch_data = [(name, subseq)]
                batch_labels, batch_strs, batch_tokens = batch_converter(batch_data)
                batch_tokens = batch_tokens.to(device)
                batch_lens = (batch_tokens != alphabet.padding_idx).sum(1)

                # 使用模型进行推理
                with torch.no_grad():
                    results = model(batch_tokens, repr_layers=[33], return_contacts=True)

                token_representations = results["representations"][33].cpu()
                contact_map = results["contacts"][0, :batch_lens[0], :batch_lens[0]].cpu().numpy()

                # 提取序列表示，移除开头和结尾的特殊标记
                sequence_representation = token_representations[0, 1:batch_lens[0] - 1].numpy()

                # 处理开头和结尾部分以避免重叠
                end_idx = min(start_idx + sequence_representation.shape[0], seq_len)

                if i == 0:
                    # 处理开头部分：直接放置
                    full_representation[start_idx:end_idx] = sequence_representation[:end_idx - start_idx]
                elif i == len(subseqs) - 1:
                    # 处理结尾部分：直接放置
                    full_representation[start_idx:] = sequence_representation[:seq_len - start_idx]
                else:
                    # 处理中间部分：取非重叠部分
                    overlap_start = stride
                    full_representation[start_idx + overlap_start:end_idx] = sequence_representation[
                                                                             overlap_start:end_idx - start_idx]

                # 合并接触图到完整接触图
                full_contact_map[start_idx:end_idx, start_idx:end_idx] += contact_map[:end_idx - start_idx,
                                                                          :end_idx - start_idx]

                count_map[start_idx:end_idx] += 1

                start_idx += stride

                del batch_tokens
                del results
                torch.cuda.empty_cache()

            # 平均重叠区域
            for i in range(seq_len):
                if count_map[i] > 0:
                    full_contact_map[i, :] /= count_map[i]
                    full_contact_map[:, i] /= count_map[i]

            # 检查是否填充完整
            zero_rows = np.where(np.sum(full_contact_map, axis=1) == 0)[0]
            if len(zero_rows) > 0:
                print(
                    f"警告: 序列 '{name}' 的接触图有 {len(zero_rows)} 行全为零。索引: {zero_rows}")

            # 保存表示和接触图
            representation_file = os.path.join(representation_dir, f"{name}_representations.npy")
            np.save(representation_file, full_representation)

            contact_map_file = os.path.join(contact_map_dir, f"{name}_contact_map.npy")
            np.save(contact_map_file, full_contact_map)

        except torch.cuda.OutOfMemoryError:
            skipped_sequences.append(name)
            print(f"序列 '{name}' 因 CUDA 内存不足被跳过。")

    # 打印因 CUDA 内存不足跳过的蛋白 PDB 序列
    if not skipped_sequences:
        print("所有蛋白质序列已成功处理。")
        print(f"接触图文件、表示文件和标签文件已保存至 {output_dir}")
    else:
        print("因 CUDA 内存不足跳过的蛋白 PDB 序列：")
        for skipped_seq in skipped_sequences:
            print(skipped_seq)
        print("其余蛋白质序列已处理完成")


if __name__ == "__main__":
    main()