"""检查验证集大误差与训练集结构近邻；只诊断，不调整模型。"""
import hashlib
import json
from pathlib import Path

import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import Draw, rdFingerprintGenerator

ROOT = Path(__file__).resolve().parent


def main():
    folder = ROOT / 'results' / 'baseline_v1'
    split_dir = ROOT / 'data' / 'splits'
    feature_dir = ROOT / 'data' / 'features'
    split_report = json.loads((split_dir / 'split_report.json').read_text())
    feature_report = json.loads((feature_dir / 'feature_report.json').read_text())
    for name in ['train', 'valid']:
        path = split_dir / f'{name}.csv'
        if hashlib.sha256(path.read_bytes()).hexdigest() != split_report['split_sha256'][name]:
            raise ValueError(f'{name}划分校验失败')
        path = feature_dir / f'{name}_features.csv'
        if hashlib.sha256(path.read_bytes()).hexdigest() != feature_report['feature_file_sha256'][name]:
            raise ValueError(f'{name}特征校验失败')
    train = pd.read_csv(split_dir / 'train.csv')
    valid = pd.read_csv(split_dir / 'valid.csv')
    predictions = pd.read_csv(folder / 'validation_predictions.csv')
    if not predictions['ID'].equals(valid['ID']):
        raise ValueError('验证预测的ID顺序不匹配')
    model_report = json.loads((folder / 'metrics.json').read_text())
    if model_report['split_report_sha256'] != feature_report['split_report_sha256']:
        raise ValueError('模型与当前划分不一致')
    predictions['error'] = predictions['random_forest_prediction'] - predictions['logS']
    predictions['absolute_error'] = predictions['error'].abs()
    worst = predictions.sort_values('absolute_error', ascending=False).head(5)
    train_features = pd.read_csv(feature_dir / 'train_features.csv').set_index('ID')
    valid_features = pd.read_csv(feature_dir / 'valid_features.csv').set_index('ID')

    # 指纹只用于诊断结构相似度，不是此前随机森林的8个输入特征。
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    molecules = [Chem.MolFromSmiles(s) for s in train['canonical_smiles']]
    if any(m is None for m in molecules):
        raise ValueError('训练结构解析失败')
    fingerprints = [generator.GetFingerprint(m) for m in molecules]
    rows, descriptors = [], []
    image_mols, legends = [], []
    for case in worst.itertuples(index=False):
        mol = Chem.MolFromSmiles(case.canonical_smiles)
        if mol is None:
            raise ValueError(f'验证结构解析失败: {case.ID}')
        similarities = DataStructs.BulkTanimotoSimilarity(generator.GetFingerprint(mol), fingerprints)
        # 相似度相同按训练行顺序排序，保证诊断结果可复现。
        nearest = sorted(range(len(train)), key=lambda i: (-similarities[i], i))[:3]
        print(f'\n验证分子 {case.ID}: 真实={case.logS:.3f}, '
              f'预测={case.random_forest_prediction:.3f}, 误差={case.error:+.3f}')
        print('SMILES:', case.canonical_smiles)
        image_mols.append(mol)
        legends.append(f'{case.ID} (validation)\ntrue={case.logS:.2f}; pred={case.random_forest_prediction:.2f}')
        descriptors.append({'query_ID': case.ID, 'role': 'validation', 'ID': case.ID,
                            **valid_features.loc[case.ID].to_dict()})
        for rank, i in enumerate(nearest, start=1):
            neighbor = train.iloc[i]
            similarity = similarities[i]
            print(f"  近邻{rank}: {neighbor['ID']}, 相似度={similarity:.3f}, 真实logS={neighbor['logS']:.3f}")
            rows.append({
                'validation_ID': case.ID, 'validation_smiles': case.canonical_smiles,
                'validation_logS': case.logS, 'prediction': case.random_forest_prediction,
                'error': case.error, 'neighbor_rank': rank,
                'train_ID': neighbor['ID'], 'train_smiles': neighbor['canonical_smiles'],
                'train_logS': neighbor['logS'], 'tanimoto': similarity,
            })
            descriptors.append({'query_ID': case.ID, 'role': f'train_neighbor_{rank}',
                                'ID': neighbor['ID'], **train_features.loc[neighbor['ID']].to_dict()})
            image_mols.append(molecules[i])
            legends.append(f"{neighbor['ID']} (train)\ntrue={neighbor['logS']:.2f}; sim={similarity:.2f}")
    out = folder / 'error_cases'
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / 'nearest_training_molecules.csv', index=False)
    pd.DataFrame(descriptors).to_csv(out / 'descriptor_comparison.csv', index=False)
    image = Draw.MolsToGridImage(image_mols, molsPerRow=4, subImgSize=(320, 260),
                                legends=legends, useSVG=False)
    image.save(str(out / 'structures.png'))
    (out / 'method.json').write_text(json.dumps({
        'fingerprint': 'RDKit Morgan bit fingerprint', 'radius': 2, 'bits': 2048,
        'similarity': 'Tanimoto', 'rdkit': rdBase.rdkitVersion,
        'queries': '5 largest absolute validation errors', 'search_pool': 'training only',
        'limitations': 'Fingerprint similarity is not proof of equal solubility or model uncertainty; nearest structures are not necessarily nearest in the 8 model descriptors.',
    }, indent=2) + '\n')
    print('\n输出目录:', out)
    print('结构图每行：验证分子 + 3个训练近邻。另存结构近邻、描述符对照和方法记录。')
    print('相似结构不保证相同溶解度；这些结果不能据以认定实验标签错误。')
    print('未修改数据或模型，未访问测试集。')


if __name__ == '__main__':
    main()
