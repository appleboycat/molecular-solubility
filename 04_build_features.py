"""从结构计算固定的8个描述符；不拟合变换，不读取测试集。"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors

ROOT = Path(__file__).resolve().parent
FEATURES = {
    'MolWt': Descriptors.MolWt,
    'MolLogP': Descriptors.MolLogP,
    'TPSA': rdMolDescriptors.CalcTPSA,
    'HBD': Lipinski.NumHDonors,
    'HBA': Lipinski.NumHAcceptors,
    'RotatableBonds': Lipinski.NumRotatableBonds,
    'RingCount': rdMolDescriptors.CalcNumRings,
    'HeavyAtomCount': Lipinski.HeavyAtomCount,
}


def make_features(smiles_list):
    rows = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f'无法解析已清洗结构: {smiles}')
        rows.append({name: function(mol) for name, function in FEATURES.items()})
    frame = pd.DataFrame(rows, columns=list(FEATURES))
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError('描述符含非有限值，停止；不静默删除或填充')
    return frame


def main():
    splits = ROOT / 'data' / 'splits'
    report = json.loads((splits / 'split_report.json').read_text())
    out = ROOT / 'data' / 'features'
    out.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in ['train', 'valid']:
        path = splits / f'{name}.csv'
        if hashlib.sha256(path.read_bytes()).hexdigest() != report['split_sha256'][name]:
            raise ValueError(f'{name}文件与固定划分记录不一致')
        data = pd.read_csv(path)
        features = make_features(data['canonical_smiles'])
        if len(features) != len(data):
            raise ValueError('特征行数与样本不一致')
        destination = out / f'{name}_features.csv'
        pd.concat([data[['ID']].reset_index(drop=True), features], axis=1).to_csv(destination, index=False)
        hashes[name] = hashlib.sha256(destination.read_bytes()).hexdigest()
        print(f'{name} 特征形状: {features.shape}（不含ID列）')
        if name == 'train':
            print('\n训练集前3条特征:')
            print(features.head(3).round(3).to_string(index=False))
    metadata = {
        'features_in_order': list(FEATURES), 'rdkit_version': rdBase.rdkitVersion,
        'split_report_sha256': hashlib.sha256((splits / 'split_report.json').read_bytes()).hexdigest(),
        'feature_file_sha256': hashes,
        'policy': 'Computed from full canonical structure including all fragments; no labels, fitting, scaling or imputation; test set not processed.',
    }
    (out / 'feature_report.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print('\n特征均为有限数值，样本数量不变。')
    print('输出目录:', out)
    print('仅计算训练集和验证集；没有读取测试集，没有训练。')


if __name__ == '__main__':
    main()
