"""检查项目 Python 环境、依赖版本和 RDKit 基本功能。"""
import sys
from importlib.metadata import version

from rdkit import Chem
from rdkit.Chem import Descriptors


def main():
    print("Python:", sys.version.split()[0])
    print("解释器:", sys.executable)
    print("虚拟环境:", sys.prefix != sys.base_prefix)

    for package in ["numpy", "pandas", "scikit-learn", "matplotlib", "rdkit"]:
        print(f"{package}: {version(package)}")

    mol = Chem.MolFromSmiles("CCO")
    if mol is None:
        raise RuntimeError("RDKit 无法解析示例分子")

    print("\n示例 SMILES: CCO（乙醇）")
    print("重原子数:", mol.GetNumHeavyAtoms())
    print("分子量:", round(Descriptors.MolWt(mol), 3))


if __name__ == "__main__":
    main()
