"""PyTorch MLP教学版：训练、验证早停、保存；不访问测试集。"""
import copy
import hashlib
import json
import platform
import random
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
SEED = 42
MAX_EPOCHS = 200
PATIENCE = 20
BATCH_SIZE = 128
LEARNING_RATE = 0.001


class SolubilityMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(8, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.layers(x).squeeze(-1)  # (B, 1) → (B,)，与标签一致


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data():
    scaled = ROOT / 'data' / 'scaled_features'
    feature_path = ROOT / 'data' / 'features' / 'feature_report.json'
    splits = ROOT / 'data' / 'splits'
    config = json.loads((scaled / 'scaling_report.json').read_text())
    if digest(feature_path) != config['feature_report_sha256']:
        raise ValueError('特征记录与标准化记录不一致')
    features = json.loads(feature_path.read_text())
    if digest(splits / 'split_report.json') != features['split_report_sha256']:
        raise ValueError('划分记录已改变')
    split_config = json.loads((splits / 'split_report.json').read_text())
    names = config['features_in_order']
    if len(names) != 8:
        raise ValueError('本网络要求8个特征')
    data = {}
    for split in ['train', 'valid']:
        x_path, y_path = scaled / f'{split}_scaled.csv', splits / f'{split}.csv'
        if digest(x_path) != config['scaled_file_sha256'][split]:
            raise ValueError(f'{split}标准化特征校验失败')
        if digest(y_path) != split_config['split_sha256'][split]:
            raise ValueError(f'{split}标签文件校验失败')
        x_frame, frame = pd.read_csv(x_path), pd.read_csv(y_path)
        if not x_frame['ID'].equals(frame['ID']):
            raise ValueError('特征与标签顺序不一致')
        x = torch.tensor(x_frame[names].to_numpy(), dtype=torch.float32)
        y = torch.tensor(frame['logS'].to_numpy(), dtype=torch.float32)
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError('输入存在非有限值')
        data[split] = (x, y, frame)
    return data, names, features['rdkit_version']


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    prediction = model(x).numpy()
    truth = y.numpy()
    if not np.isfinite(prediction).all():
        raise ValueError('预测出现非有限数值')
    return {
        'RMSE': float(np.sqrt(mean_squared_error(truth, prediction))),
        'MAE': float(mean_absolute_error(truth, prediction)),
        'R2': float(r2_score(truth, prediction)),
    }, prediction


def main():
    output = ROOT / 'results' / 'mlp_pytorch_v1'
    if output.exists():
        raise SystemExit('results/mlp_pytorch_v1 已存在，停止以保护已有记录。')
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    data, names, rdkit_version = load_data()
    train_x, train_y, _ = data['train']
    valid_x, valid_y, _ = data['valid']
    loader = DataLoader(
        TensorDataset(train_x, train_y), batch_size=BATCH_SIZE, shuffle=True,
        num_workers=0, generator=torch.Generator().manual_seed(SEED),
    )
    model = SolubilityMLP()  # 本版本明确在CPU运行
    loss_function = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    print('PyTorch:', torch.__version__, '设备: CPU', flush=True)
    print(model)
    print('训练输入/标签:', tuple(train_x.shape), tuple(train_y.shape))
    print('网络参数量:', sum(p.numel() for p in model.parameters()))
    print('优化器: Adam，无额外权重衰减；与sklearn版并非逐项等价。')

    best_rmse, best_epoch, best_state = float('inf'), 0, None
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch_index, (x_batch, y_batch) in enumerate(loader):
            optimizer.zero_grad()
            prediction = model(x_batch)       # 1. 前向预测
            loss = loss_function(prediction, y_batch)  # 2. 计算误差
            if not torch.isfinite(loss):
                raise ValueError('训练loss出现非有限值')
            loss.backward()                   # 3. 计算梯度
            optimizer.step()                  # 4. 更新参数
            total_loss += loss.item() * len(x_batch)
            if epoch == 1 and batch_index == 0:
                print('首批输入/标签/预测:', tuple(x_batch.shape),
                      tuple(y_batch.shape), tuple(prediction.shape), flush=True)
        train_scores, _ = evaluate(model, train_x, train_y)
        valid_scores, _ = evaluate(model, valid_x, valid_y)
        history.append({
            'epoch': epoch, 'online_train_MSE': total_loss / len(train_x),
            'train_RMSE': train_scores['RMSE'], 'valid_RMSE': valid_scores['RMSE'],
        })
        if valid_scores['RMSE'] < best_rmse:
            best_rmse, best_epoch = valid_scores['RMSE'], epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch={epoch:3d} train_RMSE={train_scores['RMSE']:.4f} "
                  f"valid_RMSE={valid_scores['RMSE']:.4f}", flush=True)
        if epoch - best_epoch >= PATIENCE:
            print(f'连续{PATIENCE}轮未刷新最佳验证RMSE，停止。')
            break

    model.load_state_dict(best_state)
    report = {
        'architecture': [8, 64, 32, 1], 'activation': 'ReLU', 'loss': 'MSE',
        'optimizer': 'Adam', 'learning_rate': LEARNING_RATE, 'weight_decay': 0,
        'batch_size': BATCH_SIZE, 'seed': SEED, 'device': 'cpu',
        'max_epochs': MAX_EPOCHS, 'patience': PATIENCE,
        'best_epoch': best_epoch, 'epochs_run': epoch,
        'selection': 'minimum validation RMSE; restore best state_dict',
        'features': names, 'python': platform.python_version(),
        'versions': {p: version(p) for p in ['torch', 'numpy', 'pandas', 'scikit-learn', 'joblib', 'rdkit']},
        'split_report_sha256': digest(ROOT / 'data' / 'splits' / 'split_report.json'),
        'scaling_report_sha256': digest(ROOT / 'data' / 'scaled_features' / 'scaling_report.json'),
        'metrics': {}, 'test_evaluated': False,
    }
    print('\n恢复最佳验证轮次:', best_epoch)
    for split in ['train', 'valid']:
        result, prediction = evaluate(model, data[split][0], data[split][1])
        report['metrics'][split] = result
        print(f"PyTorch MLP {split}: RMSE={result['RMSE']:.4f} "
              f"MAE={result['MAE']:.4f} R2={result['R2']:.4f}")
        if split == 'valid':
            validation = data[split][2][['ID', 'canonical_smiles', 'logS']].copy()
            validation['mlp_prediction'] = prediction
    output.mkdir(parents=True)
    torch.save({'state_dict': model.state_dict(), 'architecture': [8, 64, 32, 1],
                'features': names, 'best_epoch': best_epoch,
                'rdkit_version': rdkit_version}, output / 'model.pt')
    joblib.dump(joblib.load(ROOT / 'data' / 'scaled_features' / 'scaler.joblib'),
                output / 'scaler.joblib')
    validation.to_csv(output / 'validation_predictions.csv', index=False)
    pd.DataFrame(history).to_csv(output / 'learning_history.csv', index=False)
    (output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    print('已保存权重、标准化器、指标和训练历史:', output)
    print('未读取测试集。固定种子不保证跨框架、跨版本数值完全一致。')


if __name__ == '__main__':
    main()
