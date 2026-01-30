import os
import subprocess
import numpy as np
import re
from tqdm import tqdm
from Bio import SeqIO
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord

# 配置参数
INPUT_FILE = "./datasets/RNA-495_Train.txt"
DB_PATH = "./PSSM/pssm_project/uniprot_db"
FASTA_DIR = "./PSSM/split_fasta/RNA-495_Train"
PSSM_DIR = "./PSSM/pssm_output/RNA-495_Train"
FEATURE_DIR = "./PSSM/features/RNA-495_Train"
NUM_ITERATIONS = 3
NUM_THREADS = 8  # 根据服务器核心数调整
MAX_RETRIES = 2  # 失败重试次数

# 创建目录
os.makedirs(FASTA_DIR, exist_ok=True)
os.makedirs(PSSM_DIR, exist_ok=True)
os.makedirs(FEATURE_DIR, exist_ok=True)

def parse_protein_file(filename):
    """解析蛋白质文件"""
    proteins = []
    current_id = None

    with open(filename, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('>'):
                current_id = re.sub(r'\W+', '_', line[1:])
                proteins.append({'id': current_id, 'seq': None, 'labels': None})
            elif current_id:
                if proteins[-1]['seq'] is None:
                    proteins[-1]['seq'] = line
                else:
                    proteins[-1]['labels'] = line
    return proteins

def create_fasta_files(proteins):
    """生成FASTA文件"""
    for protein in proteins:
        fasta_path = f"{FASTA_DIR}/{protein['id']}.fasta"
        if not os.path.exists(fasta_path):
            with open(fasta_path, 'w') as f:
                f.write(f">{protein['id']}\n{protein['seq']}\n")
    return [f"{FASTA_DIR}/{p['id']}.fasta" for p in proteins]

def run_psiblast(fasta_path):
    """运行PSI-BLAST生成PSSM"""
    protein_id = os.path.basename(fasta_path).split('.')[0]
    pssm_path = f"{PSSM_DIR}/{protein_id}.pssm"

    if not os.path.exists(pssm_path):
        cmd = [
            "psiblast",
            "-query", fasta_path,
            "-db", DB_PATH,
            "-num_iterations", str(NUM_ITERATIONS),
            "-out_ascii_pssm", pssm_path,
            "-num_threads", str(NUM_THREADS),
            "-comp_based_stats", "1",
            "-inclusion_ethresh", "0.002"
        ]

        for attempt in range(MAX_RETRIES):
            try:
                result = subprocess.run(
                    cmd,
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True
                )
                # 检查是否有错误信息
                if result.stderr:
                    print(f"PSI-BLAST警告: {result.stderr.strip()}")
                return pssm_path
            except subprocess.CalledProcessError as e:
                print(f"尝试 {attempt+1}/{MAX_RETRIES} 失败: {e.stderr}")
                if attempt == MAX_RETRIES - 1:
                    print(f"无法处理 {protein_id}，跳过")
                    return None
    return pssm_path

def parse_pssm(pssm_path):
    """解析PSSM文件"""
    if not os.path.exists(pssm_path):
        print(f"错误: PSSM文件不存在 - {pssm_path}")
        return None

    pssm_matrix = []

    try:
        with open(pssm_path, 'r') as f:
            # 跳过前两行标题
            next(f)  # 跳过第一行标题
            next(f)  # 跳过第二行氨基酸标签

            for line in f:
                line = line.strip()
                if not line:
                    continue

                parts = line.split()

                # 检查是否有足够的列 (至少22列)
                if len(parts) < 22:
                    continue

                try:
                    # 提取PSSM分数 (第3-22列)
                    scores = list(map(int, parts[2:22]))
                    pssm_matrix.append(scores)
                except (ValueError, IndexError) as e:
                    # 如果转换失败，尝试跳过位置标识符
                    if len(parts) > 22:
                        try:
                            # 尝试从第3个元素开始转换
                            scores = list(map(int, parts[2:22]))
                            pssm_matrix.append(scores)
                        except:
                            continue
                    else:
                        continue

        if not pssm_matrix:
            print(f"警告: {pssm_path} 未解析出任何PSSM数据")
            return None

        return np.array(pssm_matrix)

    except Exception as e:
        print(f"解析 {pssm_path} 时发生异常: {str(e)}")
        return None

def main():
    print("解析蛋白质文件...")
    proteins = parse_protein_file(INPUT_FILE)
    print(f"找到 {len(proteins)} 个蛋白质")

    print("创建FASTA文件...")
    fasta_files = create_fasta_files(proteins)

    print("运行PSI-BLAST生成PSSM...")
    success_count = 0
    failed_ids = []

    for fasta in tqdm(fasta_files, desc="处理蛋白质"):
        pssm_path = run_psiblast(fasta)
        protein_id = os.path.basename(fasta).split('.')[0]

        if pssm_path and os.path.exists(pssm_path):
            pssm_matrix = parse_pssm(pssm_path)

            if pssm_matrix is not None:
                # 验证PSSM长度与序列长度匹配
                seq_length = None
                for protein in proteins:
                    if protein['id'] == protein_id:
                        seq_length = len(protein['seq'])
                        break

                if seq_length and pssm_matrix.shape[0] != seq_length:
                    print(f"警告: {protein_id} PSSM长度({pssm_matrix.shape[0]}) "
                          f"与序列长度({seq_length})不匹配")

                # 保存20维PSSM特征
                np.save(f"{FEATURE_DIR}/{protein_id}_pssm.npy", pssm_matrix)

                # 保存标签
                for protein in proteins:
                    if protein['id'] == protein_id:
                        labels = np.array(list(map(int, protein['labels'])))
                        np.save(f"{FEATURE_DIR}/{protein_id}_labels.npy", labels)
                        success_count += 1
                        break
            else:
                failed_ids.append(protein_id)
        else:
            failed_ids.append(protein_id)

    print(f"\n处理完成! 成功: {success_count}, 失败: {len(failed_ids)}")
    if failed_ids:
        print(f"失败的蛋白质数量: {len(failed_ids)}")
        print("失败的蛋白质ID:")
        for pid in failed_ids:
            print(pid)
    print(f"特征保存在: {FEATURE_DIR}")

if __name__ == "__main__":
    main()