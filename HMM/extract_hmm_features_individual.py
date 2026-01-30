#!/usr/bin/env python3
"""
从特定格式的文本文件中提取蛋白质序列，使用hh-suite生成HMM，并提取20维HMM特征
修改版：单独处理每个蛋白质序列
"""

import os
import sys
import subprocess
import numpy as np
import tempfile
import argparse
from pathlib import Path
import shutil
import re

def parse_input_file(input_file):
    """解析蛋白质文件"""
    proteins = []
    current_id = None
    
    with open(input_file, 'r') as f:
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

# def create_individual_fasta_files(proteins, output_dir):
#     """为每个蛋白质创建单独的FASTA文件"""
#     os.makedirs(output_dir, exist_ok=True)
#     fasta_files = {}
#
#     for protein_id, sequence in proteins.items():
#         # 清理蛋白质ID，确保可以用于文件名
#         safe_id = "".join(c if c.isalnum() else "_" for c in protein_id)
#         fasta_path = os.path.join(output_dir, f"{safe_id}.fasta")
#
#         with open(fasta_path, 'w') as f:
#             f.write(f">{protein_id}\n{sequence}\n")
#
#         fasta_files[protein_id] = fasta_path
#
#     return fasta_files

def create_individual_fasta_files(proteins, output_dir):
    """为每个蛋白质创建单独的FASTA文件"""
    os.makedirs(output_dir, exist_ok=True)
    fasta_files = {}

    for protein in proteins:  # 修改：迭代列表中的每个字典
        protein_id = protein['id']  # 从字典中提取 'id'
        sequence = protein['seq']  # 从字典中提取 'seq'

        # 清理蛋白质ID，确保可以用于文件名
        safe_id = "".join(c if c.isalnum() else "_" for c in protein_id)
        fasta_path = os.path.join(output_dir, f"{safe_id}.fasta")

        with open(fasta_path, 'w') as f:
            f.write(f">{protein_id}\n{sequence}\n")

        fasta_files[protein_id] = fasta_path

    return fasta_files

def run_hhblits_single(fasta_file, database_path, output_hhm, cpu=4):
    """对单个蛋白质序列运行hhblits生成HMM文件"""
    cmd = [
        "hhblits",
        "-i", fasta_file,
        "-d", database_path,
        "-ohhm", output_hhm,
        "-n", "3",  # 迭代次数
        "-cpu", str(cpu)
    ]
    
    print(f"运行命令: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"hhblits错误: {result.stderr}")
        return False
    
    print("hhblits运行成功")
    return True


def parse_hhm_file(hhm_file):
    """
    解析HHM文件，提取每个残基的20维发射概率特征
    """
    features = []
    in_hmm_section = False

    with open(hhm_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line == '#':
                in_hmm_section = True
                continue
            if not in_hmm_section or not line or line.startswith('//'):
                continue

            parts = line.split()
            # 跳过头部行和转移行
            if len(parts) < 23 or parts[0] in ['NULL', 'HMM', 'M->M'] or parts[0].isdigit():
                continue

            # 现在应该是发射行：parts[0] 是氨基酸字母，parts[1] 是位置，parts[2:22] 是20个分数
            try:
                aa_probs = []
                for val in parts[2:22]:
                    if val == '*':
                        prob = 0.0
                    else:
                        prob = 2 ** (-float(val) / 1000.0)
                    aa_probs.append(prob)

                # 归一化概率
                total = sum(aa_probs)
                if total > 0:
                    aa_probs = [p / total for p in aa_probs]
                else:
                    aa_probs = [0.0] * 20

                features.append(aa_probs)
            except ValueError:
                # 如果转换失败，跳过该行
                continue

    if not features:
        raise ValueError(f"No features extracted from {hhm_file}")

    return np.array(features)

def main():
    parser = argparse.ArgumentParser(description='从文本文件提取蛋白质序列并生成HMM特征')
    parser.add_argument('input_file', help='输入文本文件路径')
    parser.add_argument('database_path', help='UniClust30数据库路径')
    parser.add_argument('--output_dir', default='./hmm_features', help='输出目录')
    parser.add_argument('--cpu', type=int, default=4, help='使用的CPU核心数')
    parser.add_argument('--keep_temp', action='store_true', help='保留临时文件')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 创建临时目录
    temp_dir = os.path.join(args.output_dir, "temp")
    os.makedirs(temp_dir, exist_ok=True)
    datasets_name = os.path.splitext(os.path.basename(args.input_file))[0]
    
    # 步骤1: 解析输入文件
    print("解析输入文件...")
    proteins = parse_input_file(args.input_file)
    print(f"找到 {len(proteins)} 个蛋白质")
    
    # 步骤2: 为每个蛋白质创建单独的FASTA文件
    print("创建单独的FASTA文件...")
    fasta_files = create_individual_fasta_files(proteins, temp_dir)
    
    # 步骤3: 对每个蛋白质单独运行hhblits
    print("对每个蛋白质运行hhblits...")
    all_features = {}
    
    for i, (protein_id, fasta_path) in enumerate(fasta_files.items()):
        print(f"处理蛋白质 {i+1}/{len(fasta_files)}: {protein_id}")
        
        # 创建蛋白质特定的输出目录
        # protein_output_dir = os.path.join(args.output_dir, protein_id)
        protein_output_dir = os.path.join(args.output_dir, datasets_name)
        # protein_output_dir = args.output_dir
        os.makedirs(protein_output_dir, exist_ok=True)
        
        # 运行hhblits
        hhm_path = os.path.join(protein_output_dir, f"{protein_id}.hhm")
        success = run_hhblits_single(fasta_path, args.database_path, hhm_path, args.cpu)
        
        if not success:
            print(f"hhblits处理 {protein_id} 失败，跳过")
            continue
        
        # 解析HMM文件并提取特征
        features = parse_hhm_file(hhm_path)
        all_features[protein_id] = features
        
        # 保存特征为npy文件
        output_path = os.path.join(protein_output_dir, f"{protein_id}_hmm_features.npy")
        np.save(output_path, features)
        print(f"保存 {protein_id} 的特征: {features.shape}")
    
    # 步骤4: 清理临时文件
    if not args.keep_temp:
        print("清理临时文件...")
        shutil.rmtree(temp_dir)
    
    # 步骤5: 创建所有特征的汇总文件
    print("创建所有特征的汇总文件...")
    all_features_path = os.path.join(args.output_dir, "all_features.npz")
    np.savez(all_features_path, **all_features)
    
    print("处理完成!")
    return 0

if __name__ == "__main__":
    sys.exit(main())