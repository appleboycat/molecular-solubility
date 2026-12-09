"""神经网络输入准备：仅在训练集拟合标准化参数。"""
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent


def main():
    source = ROOT / 'data' / 'features'
    config_path = source / 'feature_report.json'
    config = json.loads(config_path.read_text())
    names = config['features_in_order']
    frames = {}
    for split in ['train', 'valid']:
        path = source / f'{split}_features.csv'
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != config['feature_file_sha256'][split]:
            raise ValueError(f'{split}特征文件校验失败')
        frames[split] = pd.read_csv(path)
        if not np.isfinite(frames[split][names].to_numpy()).all():
            raise ValueError(f'{split}特征存在非有限值')
    destination = ROOT / 'data' / 'scaled_features'
    if destination.exists():
        raise SystemExit('scaled_features 已存在，停止以保护已有标准化记录。')

    scaler = StandardScaler()
    scaler.fit(frames['train'][names])  # 只从训练特征学习，绝不fit验证集
    results = {split: scaler.transform(frame[names]) for split, frame in frames.items()}
    if not all(np.isfinite(array).all() for array in results.values()):
        raise ValueError('标准化结果存在非有限值')
    destination.mkdir(parents=True)
    hashes = {}
    for split, values in results.items():
        output = pd.DataFrame(values, columns=names)
        output.insert(0, 'ID', frames[split]['ID'].to_numpy())
        path = destination / f'{split}_scaled.csv'
        output.to_csv(path, index=False)
        hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(f'{split} 标准化特征形状: {values.shape}')
    joblib.dump(scaler, destination / 'scaler.joblib')
    report = {
        'method': 'StandardScaler', 'fitted_on': 'train only',
        'features_in_order': names, 'mean': scaler.mean_.tolist(),
        'scale': scaler.scale_.tolist(), 'variance': scaler.var_.tolist(),
        'feature_report_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest(),
        'scaled_file_sha256': hashes, 'scikit-learn': version('scikit-learn'),
        'labels_transformed': False, 'test_read': False,
    }
    (destination / 'scaling_report.json').write_text(json.dumps(report, indent=2) + '\n')
    statistics = pd.DataFrame({
        'feature': names, 'train_mean_before': scaler.mean_,
        'train_std_before': np.sqrt(scaler.var_),
        'train_mean_after': results['train'].mean(axis=0),
        'train_std_after': results['train'].std(axis=0),
    })
    print('\n训练集标准化前后（标准差使用ddof=0）：')
    print(statistics.round(4).to_string(index=False))
    print('\n训练集第一条标准化特征：')
    print(pd.Series(results['train'][0], index=names).round(4).to_string())
    print('\n保存目录:', destination)
    print('验证集使用训练集的参数，因此验证集均值不一定为0，标准差不一定为1。')
    print('标签logS未改变；随机森林未改变；未训练网络，未访问测试集。')


if __name__ == '__main__':
    main()
