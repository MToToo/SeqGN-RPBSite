import torch
import numpy as np
import os
from torch_geometric.loader import DataLoader
from utils.data_loader import ProteinRNADataset
from models import create_model
from configs.base_config import BaseConfig as CFG
from utils.metrics3 import calculate_metrics


def evaluate_ensemble(model_paths, test_loader, device, cfg):
    """使用模型集合进行评估"""
    models = []

    # 加载所有模型
    for path in model_paths:
        sample_data = test_loader.dataset[0]
        input_dim = sample_data.x.size(1)
        model = create_model(input_dim=input_dim, output_dim=cfg.NUM_CLASSES, cfg=cfg)
        model.load_state_dict(torch.load(path))
        model.to(device)
        model.eval()
        models.append(model)

    all_fold_probs = []
    all_labels = []

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            labels = batch.y.cpu().numpy()
            all_labels.append(labels)

            # 存储每个模型的预测概率
            fold_probs = [model(batch).cpu().numpy() for model in models]
            all_fold_probs.append(fold_probs)

    # 转换为完整数组
    all_labels = np.concatenate(all_labels)

    # 计算每个模型的指标
    fold_metrics = []
    for i in range(len(models)):
        # 收集当前模型的所有预测
        model_probs = np.concatenate([fold_probs[i] for fold_probs in all_fold_probs])
        model_preds = (model_probs > 0.5).astype(float)

        # 计算指标
        metrics = calculate_metrics(all_labels, model_preds, model_probs)
        fold_metrics.append(metrics)

    # 计算集成模型的指标
    ensemble_probs = np.mean([np.concatenate([fold_probs[i] for fold_probs in all_fold_probs])
                              for i in range(len(models))], axis=0)
    ensemble_preds = (ensemble_probs > 0.5).astype(float)
    ensemble_metrics = calculate_metrics(all_labels, ensemble_preds, ensemble_probs)

    return fold_metrics, ensemble_metrics


def evaluate():
    device = torch.device(CFG.DEVICE)

    # 加载测试数据
    test_dataset = ProteinRNADataset(
        os.path.join(CFG.DATA_ROOT, CFG.TEST_TXT),
        os.path.join(CFG.DATA_ROOT, CFG.TEST_GRAPH_FEATURE_DIR)
    )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    # 加载模型路径信息
    model_info_path = os.path.join(CFG.MODEL_SAVE_DIR, f'{CFG.MODEL_ARCH}_fold_info.pth')
    if not os.path.exists(model_info_path):
        print("Error: Fold info not found. Please train models first.")
        return

    model_info = torch.load(model_info_path, weights_only=False)
    fold_model_paths = model_info['model_paths']
    # 访问配置
    config_dict = model_info.get('config', {})
    print(f"Model architecture: {config_dict.get('MODEL_ARCH', 'unknown')}")

    print(f"\nEvaluating with {len(fold_model_paths)} fold models on test set")
    print(f"Test set size: {len(test_dataset)} proteins")

    # 评估集成模型
    fold_metrics, ensemble_metrics = evaluate_ensemble(
        fold_model_paths, test_loader, device, CFG
    )

    # 打印每折结果
    print("\n" + "=" * 70)
    print("Individual Fold Test Results")
    print("=" * 70)
    for i, metrics in enumerate(fold_metrics):
        print(f"\nFold {i + 1} Results:")
        for k, v in metrics.items():
            print(f"{k}: {v:.4f}")

    # 计算并打印平均结果
    avg_metrics = {}
    print("\n" + "=" * 70)
    print("Average Fold Test Results")
    print("=" * 70)
    for metric_name in fold_metrics[0].keys():
        values = [m[metric_name] for m in fold_metrics]
        avg_value = np.mean(values)
        std_value = np.std(values)
        avg_metrics[metric_name] = (avg_value, std_value)
        print(f"{metric_name}: {avg_value:.4f} ± {std_value:.4f}")

    # 打印集成模型结果
    print("\n" + "=" * 70)
    print("Ensemble Model Test Results")
    print("=" * 70)
    for k, v in ensemble_metrics.items():
        print(f"{k}: {v:.4f}")

    # 保存结果
    results = {
        'fold_results': fold_metrics,
        'average_results': avg_metrics,
        'ensemble_results': ensemble_metrics
    }
    torch.save(results, os.path.join(CFG.MODEL_SAVE_DIR, f'{CFG.MODEL_ARCH}_test_results.pth'))
    print("\nResults saved to test_results.pth")


if __name__ == '__main__':
    evaluate()