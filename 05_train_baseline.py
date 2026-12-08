"""固定配置的随机森林与均值基线；仅使用train/valid，不访问test。"""
import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
PARAMS = dict(n_estimators=200, max_depth=None, min_samples_leaf=2,
              max_features=1.0, random_state=42, n_jobs=2)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(y, prediction):
    return {'RMSE': float(np.sqrt(mean_squared_error(y, prediction))),
            'MAE': float(mean_absolute_error(y, prediction)),
            'R2': float(r2_score(y, prediction))}


def main():
    feature_dir = ROOT / 'data' / 'features'
    split_dir = ROOT / 'data' / 'splits'
    config = json.loads((feature_dir / 'feature_report.json').read_text())
    split_report_path = split_dir / 'split_report.json'
    if sha256(split_report_path) != config['split_report_sha256']:
        raise ValueError('划分记录与特征生成时不一致')
    split_report = json.loads(split_report_path.read_text())
    names = config['features_in_order']
    datasets = {}
    for name in ['train', 'valid']:
        split_path = split_dir / f'{name}.csv'
        feature_path = feature_dir / f'{name}_features.csv'
        if sha256(split_path) != split_report['split_sha256'][name]:
            raise ValueError(f'{name}划分文件校验失败')
        if sha256(feature_path) != config['feature_file_sha256'][name]:
            raise ValueError(f'{name}特征文件校验失败')
        data, features = pd.read_csv(split_path), pd.read_csv(feature_path)
        if not data['ID'].equals(features['ID']):
            raise ValueError('特征与标签的ID顺序不一致')
        x, y = features[names], data['logS']
        if not np.isfinite(x.to_numpy()).all() or not np.isfinite(y.to_numpy()).all():
            raise ValueError('特征或标签含非有限值')
        datasets[name] = (x, y, data)

    out = ROOT / 'results' / 'baseline_v1'
    if out.exists():
        raise SystemExit('results/baseline_v1 已存在，停止以保护已有实验记录。')
    models = {'mean_baseline': DummyRegressor(strategy='mean'),
              'random_forest': RandomForestRegressor(**PARAMS)}
    report = {
        'seed': 42, 'features': names, 'rf_parameters': PARAMS,
        'python': platform.python_version(),
        'versions': {p: version(p) for p in ['numpy', 'pandas', 'scikit-learn', 'joblib', 'rdkit']},
        'split_report_sha256': sha256(split_report_path),
        'feature_report_sha256': sha256(feature_dir / 'feature_report.json'),
        'metrics': {}, 'fit_seconds': {}, 'test_evaluated': False,
    }
    predictions = datasets['valid'][2][['ID', 'canonical_smiles', 'logS']].copy()
    for name, model in models.items():
        print(f'正在训练 {name}……', flush=True)
        start = time.perf_counter()
        model.fit(datasets['train'][0], datasets['train'][1])
        report['fit_seconds'][name] = time.perf_counter() - start
        report['metrics'][name] = {}
        for split in ['train', 'valid']:
            x, y, _ = datasets[split]
            prediction = model.predict(x)
            scores = metrics(y, prediction)
            report['metrics'][name][split] = scores
            print(f"{name:14s} {split:5s} | RMSE={scores['RMSE']:.4f} "
                  f"MAE={scores['MAE']:.4f} R2={scores['R2']:.4f}")
            if split == 'valid':
                predictions[f'{name}_prediction'] = prediction
    out.mkdir(parents=True)
    (out / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    predictions.to_csv(out / 'validation_predictions.csv', index=False)
    joblib.dump({'model': models['random_forest'], 'features': names,
                 'rdkit_version': config['rdkit_version']}, out / 'random_forest.joblib')
    print('\n结果目录:', out)
    print('已保存指标、验证集预测和随机森林模型；未读取或评估测试集。')


if __name__ == '__main__':
    main()
