"""结构检查、规范SMILES和去重；不划分数据，不拟合任何模型。"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase

ROOT = Path(__file__).resolve().parent


def main():
    raw = ROOT / 'data' / 'raw' / 'aqsoldb.csv'
    source = json.loads(raw.with_name('source.json').read_text())
    if hashlib.sha256(raw.read_bytes()).hexdigest() != source['sha256']:
        raise ValueError('原始CSV与下载校验值不一致。请先确认是否误编辑了原始文件。')
    df = pd.read_csv(raw)
    df['logS'] = pd.to_numeric(df['Solubility'], errors='coerce')
    structures, reasons, fragments = [], [], []
    for smiles, label in zip(df['SMILES'], df['logS']):
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) and smiles.strip() else None
        if mol is None or mol.GetNumAtoms() == 0:
            structures.append(None)
            fragments.append(0)
            reasons.append('invalid_or_empty_structure')
        else:
            structures.append(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
            fragments.append(len(Chem.GetMolFrags(mol)))
            reasons.append('' if np.isfinite(label) else 'nonfinite_label')
    df['canonical_smiles'] = structures
    df['fragment_count'] = fragments
    df['removal_reason'] = reasons
    valid = df['removal_reason'].eq('')
    # 同一规范结构若有多个不同标签，保守排除整组，不根据标签挑选有利记录。
    unique_labels = df.loc[valid].groupby('canonical_smiles')['logS'].nunique()
    conflicts = unique_labels.index[unique_labels.gt(1)]
    df.loc[valid & df['canonical_smiles'].isin(conflicts), 'removal_reason'] = 'conflicting_labels_same_structure'
    # 完全相同的结构和标签只保留首次记录，避免之后跨集合重复。
    remaining = df['removal_reason'].eq('')
    duplicate_indices = df.loc[remaining].index[
        df.loc[remaining].duplicated('canonical_smiles', keep='first')
    ]
    df.loc[duplicate_indices, 'removal_reason'] = 'duplicate_structure_same_label'
    clean = df.loc[df['removal_reason'].eq(''),
                   ['ID', 'SMILES', 'canonical_smiles', 'logS', 'fragment_count']].copy()
    removed = df.loc[df['removal_reason'].ne(''),
                     ['ID', 'SMILES', 'canonical_smiles', 'Solubility', 'removal_reason']]
    if clean.empty or clean['canonical_smiles'].duplicated().any():
        raise ValueError('清洗结果为空或仍有重复结构')
    out = ROOT / 'data' / 'processed'
    out.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out / 'clean.csv', index=False)
    removed.to_csv(out / 'removed.csv', index=False)
    report = {
        'raw_sha256': source['sha256'], 'rdkit_version': rdBase.rdkitVersion,
        'input_rows': len(df), 'retained_rows': len(clean),
        'removed_rows': len(removed),
        'removal_counts': removed['removal_reason'].value_counts().to_dict(),
        'conflicting_structure_groups': len(conflicts),
        'retained_multifragment_rows': int(clean['fragment_count'].gt(1).sum()),
        'policy': 'Canonical isomeric SMILES; retain charge, stereochemistry and all fragments; no tautomer normalization; exclude conflicting duplicate groups; keep first identical-label duplicate; no target outlier filtering.',
    }
    (out / 'cleaning_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('输入记录数:', len(df))
    print('保留记录数:', len(clean))
    print('删除记录数:', len(removed))
    print('删除原因:', report['removal_counts'])
    print('标签冲突的结构组数:', len(conflicts))
    print('保留的多片段结构数:', report['retained_multifragment_rows'])
    print('\n清洗后前三条:')
    print(clean.head(3).to_string(index=False))
    print('\n结果目录:', out)
    print('已保存 clean.csv、removed.csv、cleaning_report.json；未划分、未训练。')


if __name__ == '__main__':
    main()
