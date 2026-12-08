"""固定80/10/10随机划分；不训练、不查看测试集标签分布。"""
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import sys

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
SEED = 42


def main():
    source = ROOT / 'data' / 'processed' / 'clean.csv'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    out = ROOT / 'data' / 'splits'
    if out.exists():
        raise SystemExit('data/splits 已存在。为避免误改固定划分，本脚本停止；不要删除重分以追求更好分数。')
    df = pd.read_csv(source)
    if df['canonical_smiles'].isna().any() or df['canonical_smiles'].duplicated().any():
        raise ValueError('规范结构缺失或重复，请先检查清洗结果')
    if df['ID'].isna().any() or df['ID'].duplicated().any():
        raise ValueError('样本ID缺失或重复')
    train, holdout = train_test_split(df, test_size=0.2, random_state=SEED)
    valid, test = train_test_split(holdout, test_size=0.5, random_state=SEED)
    parts = {'train': train, 'valid': valid, 'test': test}
    names = list(parts)
    for i, name in enumerate(names):
        for other in names[i + 1:]:
            for column in ['ID', 'canonical_smiles']:
                if set(parts[name][column]) & set(parts[other][column]):
                    raise ValueError(f'{name}/{other} 的 {column} 存在交集')
    if sum(map(len, parts.values())) != len(df):
        raise ValueError('样本数量不守恒')
    out.mkdir(parents=True)
    hashes = {}
    for name, frame in parts.items():
        path = out / f'{name}.csv'
        frame.to_csv(path, index=False)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = pd.concat([
        frame[['ID', 'canonical_smiles']].assign(split=name)
        for name, frame in parts.items()
    ], ignore_index=True)
    manifest.to_csv(out / 'split_manifest.csv', index=False)
    report = {
        'method': 'random split after canonical-isomeric-SMILES deduplication',
        'seed': SEED, 'fractions': {'train': 0.8, 'valid': 0.1, 'test': 0.1},
        'counts': {k: len(v) for k, v in parts.items()},
        'source_sha256': digest, 'split_sha256': hashes,
        'python': sys.version.split()[0],
        'pandas': version('pandas'), 'scikit-learn': version('scikit-learn'),
        'limitations': 'Similar molecules/scaffolds may occur across sets; canonical SMILES does not unify all chemically equivalent forms.',
        'test_policy': 'Do not use test labels to choose models, preprocessing or hyperparameters.',
    }
    (out / 'split_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('划分方式: 随机划分 80% / 10% / 10%')
    print('固定随机种子:', SEED)
    for name, frame in parts.items():
        print(f'{name}: {len(frame)} 条')
    print('检查通过: ID和规范SMILES在三个集合间均无交集，样本数量守恒。')
    print('保存目录:', out)
    print('已保存三个CSV、split_manifest.csv、split_report.json。')
    print('没有训练模型，也没有查看测试集标签分布。')


if __name__ == '__main__':
    main()
