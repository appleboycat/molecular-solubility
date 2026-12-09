"""小型MLP：训练集更新参数，验证集早停；不访问测试集。"""
import copy
import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor

ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scores(y, prediction):
    return {'RMSE': float(np.sqrt(mean_squared_error(y, prediction))),
            'MAE': float(mean_absolute_error(y, prediction)),
            'R2': float(r2_score(y, prediction))}


def main():
    scaled = ROOT / 'data' / 'scaled_features'
    features = ROOT / 'data' / 'features'
    splits = ROOT / 'data' / 'splits'
    config = json.loads((scaled / 'scaling_report.json').read_text())
    if digest(features / 'feature_report.json') != config['feature_report_sha256']:
        raise ValueError('特征记录与标准化记录不一致')
    feature_config = json.loads((features / 'feature_report.json').read_text())
    if digest(splits / 'split_report.json') != feature_config['split_report_sha256']:
        raise ValueError('划分记录已改变')
    split_config = json.loads((splits / 'split_report.json').read_text())
    names = config['features_in_order']
    data = {}
    for split in ['train', 'valid']:
        x_path, y_path = scaled / f'{split}_scaled.csv', splits / f'{split}.csv'
        if digest(x_path) != config['scaled_file_sha256'][split] or digest(y_path) != split_config['split_sha256'][split]:
            raise ValueError(f'{split}文件校验失败')
        x, y = pd.read_csv(x_path), pd.read_csv(y_path)
        if not x['ID'].equals(y['ID']):
            raise ValueError('特征与标签顺序不一致')
        data[split] = (x[names].to_numpy(), y['logS'].to_numpy(), y)
    output = ROOT / 'results' / 'mlp_v1'
    if output.exists():
        raise SystemExit('results/mlp_v1 已存在，停止以保护实验记录。')
    model = MLPRegressor(hidden_layer_sizes=(64, 32), activation='relu',
                         solver='adam', alpha=0.0001, batch_size=128,
                         learning_rate_init=0.001, shuffle=True,
                         early_stopping=False, random_state=42)
    max_epochs, patience = 200, 20
    best_rmse, best_epoch, best_model = float('inf'), 0, None
    history = []
    print('网络: 8 → 64(ReLU) → 32(ReLU) → 1；Adam；CPU', flush=True)
    for epoch in range(1, max_epochs + 1):
        # partial_fit每次完成一轮训练，保留参数和Adam状态。
        model.partial_fit(data['train'][0], data['train'][1])
        train_scores = scores(data['train'][1], model.predict(data['train'][0]))
        valid_scores = scores(data['valid'][1], model.predict(data['valid'][0]))
        history.append({'epoch': epoch, 'train_RMSE': train_scores['RMSE'],
                        'valid_RMSE': valid_scores['RMSE']})
        if valid_scores['RMSE'] < best_rmse:
            best_rmse, best_epoch, best_model = valid_scores['RMSE'], epoch, copy.deepcopy(model)
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch={epoch:3d} train_RMSE={train_scores['RMSE']:.4f} "
                  f"valid_RMSE={valid_scores['RMSE']:.4f}", flush=True)
        if epoch - best_epoch >= patience:
            print(f'连续{patience}轮未刷新最佳验证RMSE，停止。')
            break
    report = {
        'architecture': [8, 64, 32, 1], 'parameters': model.get_params(),
        'max_epochs': max_epochs, 'patience': patience,
        'selection': 'minimum validation RMSE; restore that epoch',
        'best_epoch': best_epoch, 'epochs_run': epoch, 'features': names,
        'python': platform.python_version(),
        'versions': {p: version(p) for p in ['numpy', 'pandas', 'scikit-learn', 'joblib']},
        'scaling_report_sha256': digest(scaled / 'scaling_report.json'),
        'split_report_sha256': digest(splits / 'split_report.json'),
        'test_evaluated': False, 'metrics': {},
    }
    print('\n最佳验证轮次:', best_epoch)
    for split in ['train', 'valid']:
        x, y, _ = data[split]
        result = scores(y, best_model.predict(x))
        report['metrics'][split] = result
        print(f"MLP {split}: RMSE={result['RMSE']:.4f} MAE={result['MAE']:.4f} R2={result['R2']:.4f}")
    baseline = json.loads((ROOT / 'results' / 'baseline_v1' / 'metrics.json').read_text())
    if baseline['split_report_sha256'] != report['split_report_sha256']:
        raise ValueError('随机森林与MLP的划分不同，不能直接比较')
    print('随机森林 valid:', baseline['metrics']['random_forest']['valid'])
    output.mkdir(parents=True)
    (output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    pd.DataFrame(history).to_csv(output / 'learning_history.csv', index=False)
    predictions = data['valid'][2][['ID', 'canonical_smiles', 'logS']].copy()
    predictions['mlp_prediction'] = best_model.predict(data['valid'][0])
    predictions.to_csv(output / 'validation_predictions.csv', index=False)
    joblib.dump({'model': best_model, 'scaler': joblib.load(scaled / 'scaler.joblib'),
                 'features': names, 'rdkit_version': feature_config['rdkit_version']},
                output / 'mlp.joblib')
    print('已保存模型（含标准化器）、训练历史和验证结果:', output)
    print('未访问测试集；验证分数用于选轮次，不能当作最终测试分数。')


if __name__ == '__main__':
    main()
