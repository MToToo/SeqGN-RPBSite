import torch
import numpy as np
import os
import time
from torch_geometric.loader import DataLoader
from utils.data_loader import ProteinRNADataset
from models import create_model
from configs.base_config import BaseConfig as CFG
from utils.metrics3 import calculate_metrics
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.model_selection import KFold
from torch.utils.data import Subset

class EarlyStopping:
    """早停机制类，支持多种监控指标"""
    def __init__(self, patience=10, delta=0, mode='max', verbose=True):
        self.patience = patience
        self.delta = delta
        self.mode = mode
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_metric = -np.inf if mode == 'max' else np.inf

    def __call__(self, current_metric, model, model_path):
        if self.mode == 'min':
            score = -current_metric
            improvement = current_metric < (self.best_metric - self.delta)
        else:
            score = current_metric
            improvement = current_metric > (self.best_metric + self.delta)

        if self.best_score is None:
            self.best_score = score
            self.best_metric = current_metric
            self.save_checkpoint(model, model_path)
        elif improvement:
            self.best_score = score
            self.best_metric = current_metric
            self.save_checkpoint(model, model_path)
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

    def save_checkpoint(self, model, model_path):
        torch.save(model.state_dict(), model_path)

def validate(model, val_loader, device, cfg):
    """在验证集上评估模型，返回损失和指标"""
    model.eval()
    val_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []

    pos_weight = torch.tensor([cfg.POS_WEIGHT]).to(device)
    criterion = nn.BCELoss(weight=pos_weight)

    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            outputs = model(batch)
            loss = criterion(outputs, batch.y)
            val_loss += loss.item()
            
            all_probs.append(outputs.cpu())
            all_preds.append((outputs > 0.5).float().cpu())
            all_labels.append(batch.y.cpu())

    # 计算平均损失
    avg_val_loss = val_loss / len(val_loader)
    
    # 计算评估指标
    all_labels = torch.cat(all_labels).numpy()
    all_preds = torch.cat(all_preds).numpy()
    all_probs = torch.cat(all_probs).numpy()

    metrics = calculate_metrics(all_labels, all_preds, all_probs)
    return avg_val_loss, metrics

def get_monitor_value(val_metrics, monitor_metric):
    """根据监控指标名称获取对应的值"""
    if monitor_metric.upper() == 'LOSS':
        # 对于损失，我们直接返回验证损失
        return val_metrics.get('Loss', np.inf)
    else:
        # 对于其他指标，从指标字典中获取
        return val_metrics.get(monitor_metric.upper(), -np.inf if monitor_metric.upper() in ['AUC', 'AUPR', 'ACC', 'F1', 'MCC', 'SEN', 'REC', 'PRE', 'SPE'] else np.inf)

def get_monitor_mode(monitor_metric):
    """根据监控指标确定模式（min或max）"""
    # 损失越小越好，其他指标越大越好
    if monitor_metric.upper() == 'LOSS':
        return 'min'
    else:
        return 'max'

def train_fold(fold_idx, train_indices, val_indices, full_dataset, cfg):
    """训练单个折"""
    device = torch.device(cfg.DEVICE)
    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices)
    
    train_loader = DataLoader(train_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False)
    
    print(f"Fold {fold_idx + 1}/{cfg.K_FOLDS}: Training on {len(train_dataset)} proteins, validating on {len(val_dataset)} proteins")
    
    # 初始化模型
    sample_data = full_dataset[0]
    input_dim = cfg.INPUT_DIM
    model = create_model(input_dim=input_dim, output_dim=cfg.NUM_CLASSES, cfg=cfg)
    model.to(device)
    
    # 损失函数和优化器
    pos_weight = torch.tensor([cfg.POS_WEIGHT]).to(device)
    criterion = nn.BCELoss(weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
    
    # 确定监控模式和值获取函数
    monitor_mode = get_monitor_mode(cfg.EARLY_STOP_MONITOR)
    
    # 学习率调度器
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode=monitor_mode,
        factor=cfg.LR_FACTOR,
        patience=cfg.LR_PATIENCE,
        min_lr=cfg.MIN_LR
    )
    
    # 初始化早停
    early_stopping = EarlyStopping(
        patience=cfg.EARLY_STOP_PATIENCE,
        delta=cfg.EARLY_STOP_DELTA,
        mode=monitor_mode,
        verbose=True
    )
    
    # 确保折模型目录存在
    os.makedirs(cfg.FOLD_MODEL_DIR, exist_ok=True)
    best_model_path = os.path.join(cfg.FOLD_MODEL_DIR, f'{cfg.MODEL_ARCH}_fold_{fold_idx+1}_best.pth')
    
    # 训练循环
    best_val_metric = -np.inf if monitor_mode == 'max' else np.inf
    best_metrics = {}
    
    for epoch in range(cfg.EPOCHS):
        model.train()
        total_loss = 0
        
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            outputs = model(batch)
            loss = criterion(outputs, batch.y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
            optimizer.step()
            total_loss += loss.item()
        
        # 在验证集上评估
        val_loss, val_metrics = validate(model, val_loader, device, cfg)
        
        # 添加损失到指标字典
        val_metrics['Loss'] = val_loss
        
        # 获取监控指标值
        monitor_value = get_monitor_value(val_metrics, cfg.EARLY_STOP_MONITOR)
        
        # 更新学习率
        scheduler.step(monitor_value)
        
        # 检查是否当前最佳模型
        if ((monitor_mode == 'max' and monitor_value > best_val_metric) or
                (monitor_mode == 'min' and monitor_value < best_val_metric)):
            best_val_metric = monitor_value
            best_metrics = val_metrics
            torch.save(model.state_dict(), best_model_path)
            print(f'Fold {fold_idx+1} Epoch {epoch+1}: Best model saved with Val {cfg.EARLY_STOP_MONITOR.upper()}: {best_val_metric:.4f}')
        
        # 检查早停
        early_stopping(monitor_value, model, best_model_path)
        if early_stopping.early_stop:
            print(f'Fold {fold_idx+1}: Early stopping at epoch {epoch+1}')
            break
    
    # 返回最佳验证指标
    return best_val_metric, best_metrics, best_model_path

def train():
    # 加载完整数据集
    full_dataset = ProteinRNADataset(
        os.path.join(CFG.DATA_ROOT, CFG.TRAIN_TXT),
        os.path.join(CFG.DATA_ROOT, CFG.TRAIN_GRAPH_FEATURE_DIR)
    )
    
    # 验证监控指标是否有效
    valid_metrics = ['LOSS', 'ACC', 'MCC', 'SPE', 'PRE', 'F1', 'AUPR', 'AUC', 'SEN', 'REC']
    if CFG.EARLY_STOP_MONITOR.upper() not in valid_metrics:
        print(f"Error: Invalid early stop monitor '{CFG.EARLY_STOP_MONITOR}'. Valid options are: {valid_metrics}")
        return
    
    # 记录结果
    fold_metrics = []
    fold_model_paths = []
    all_best_metrics = []
    
    # 创建KFold分割
    kfold = KFold(n_splits=CFG.K_FOLDS, shuffle=True, random_state=42)
    
    # 记录开始时间
    start_time = time.time()
    
    # 打印标题
    print("\n" + "="*70)
    print(f"Starting {CFG.K_FOLDS}-Fold Cross Validation for {CFG.MODEL_ARCH}")
    print(f"Early stop monitor: {CFG.EARLY_STOP_MONITOR.upper()}")
    print("="*70)
    
    # 进行K折交叉验证
    for fold_idx, (train_indices, val_indices) in enumerate(kfold.split(full_dataset)):
        print("\n" + "-"*60)
        print(f"Training Fold {fold_idx+1}/{CFG.K_FOLDS}")
        print("-"*60)
        
        # 训练当前折
        best_val_metric, best_metrics, model_path = train_fold(
            fold_idx, train_indices, val_indices, full_dataset, CFG
        )
        
        fold_metrics.append(best_val_metric)
        fold_model_paths.append(model_path)
        all_best_metrics.append(best_metrics)
        
        # 打印当前折的最佳指标
        print(f"\nFold {fold_idx+1} Best Metrics:")
        for metric, value in best_metrics.items():
            print(f"{metric}: {value:.4f}")
    
    # 计算平均验证指标
    avg_metric = np.mean(fold_metrics)
    
    # 打印摘要
    print("\n" + "="*70)
    print(f"{CFG.K_FOLDS}-Fold Cross Validation Summary")
    print("="*70)
    
    # 打印每折结果
    for i, (metric, metrics_dict) in enumerate(zip(fold_metrics, all_best_metrics)):
        print(f"\nFold {i+1} Results:")
        print(f"Best Val {CFG.EARLY_STOP_MONITOR.upper()}: {metric:.4f}")
        for k, v in metrics_dict.items():
            print(f"{k}: {v:.4f}")
    
    # 计算平均指标
    avg_metrics = {}
    for metric_name in all_best_metrics[0].keys():
        values = [m[metric_name] for m in all_best_metrics]
        avg_value = np.mean(values)
        std_value = np.std(values)
        avg_metrics[metric_name] = (avg_value, std_value)
    
    # 打印平均结果
    print("\nAverage Metrics:")
    for metric, (avg, std) in avg_metrics.items():
        print(f"{metric}: {avg:.4f} ± {std:.4f}")
    
    # 创建可序列化的配置字典
    config_dict = {}
    for key in dir(CFG):
        if not key.startswith("__") and not callable(getattr(CFG, key)):
            value = getattr(CFG, key)
            # 只保存可序列化的类型
            if isinstance(value, (int, float, str, bool, list, tuple, dict, type(None))):
                config_dict[key] = value

    # 保存模型路径信息
    model_info = {
        'fold_metrics': fold_metrics,
        'model_paths': fold_model_paths,
        'all_best_metrics': all_best_metrics,
        'avg_metrics': avg_metrics,
        'config': config_dict  # 使用可序列化的字典
    }
    torch.save(model_info, os.path.join(CFG.MODEL_SAVE_DIR, f'{CFG.MODEL_ARCH}_fold_info.pth'))
    
    # 计算总时间
    total_time = time.time() - start_time
    hours, remainder = divmod(total_time, 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"\nTotal training time: {int(hours)}h {int(minutes)}m {int(seconds)}s")
    print("Cross validation training completed!")

if __name__ == '__main__':
    train()