"""下载原始 AqSolDB 并查看字段；不清洗、不划分、不训练。"""
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import pandas as pd

ROOT = Path(__file__).resolve().parent
URL = 'https://dataverse.harvard.edu/api/access/datafile/3407241?format=original'


def download():
    # 某些服务器会拒绝 urllib 默认的 Python-urllib User-Agent。
    request = Request(URL, headers={'User-Agent': 'Mozilla/5.0', 'Accept': '*/*'})
    try:
        with urlopen(request, timeout=90) as response:
            return response.read(), 'urllib with explicit User-Agent'
    except HTTPError as exc:
        if exc.code != 403 or shutil.which('curl') is None:
            raise
        print('服务器返回403，尝试用 curl 请求同一官方文件……', flush=True)
        result = subprocess.run(
            ['curl', '--fail', '--location', '--silent', '--show-error',
             '--connect-timeout', '15', '--max-time', '120', URL],
            capture_output=True, check=False,
        )
        if result.returncode:
            raise RuntimeError(
                '官方文件仍无法下载。请贴出本信息：\n'
                + result.stderr.decode(errors='replace')
            ) from exc
        return result.stdout, 'curl (fallback after HTTP 403)'


def main():
    raw_dir = ROOT / 'data' / 'raw'
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / 'aqsoldb.csv'
    if not path.exists():
        print('正在下载 AqSolDB 原始 CSV……', flush=True)
        content, method = download()
        temp = path.with_suffix('.csv.part')
        temp.write_bytes(content)
        candidate = pd.read_csv(temp)
        if not {'ID', 'SMILES', 'Solubility'}.issubset(candidate.columns):
            raise ValueError('下载文件缺少预期字段，请勿继续建模')
        temp.replace(path)
        metadata = {
            'dataset': 'AqSolDB', 'version': '1.0',
            'doi': '10.7910/DVN/OVHAW8', 'download_url': URL,
            'download_method': method,
            'downloaded_at_utc': datetime.now(timezone.utc).isoformat(),
            'license': 'CC0-1.0 (original Harvard Dataverse record)',
            'sha256': hashlib.sha256(content).hexdigest(),
            'target': 'Solubility = log10(S / (mol/L))',
        }
        (raw_dir / 'source.json').write_text(json.dumps(metadata, indent=2) + '\n')
    else:
        print('使用已有原始文件，不重复下载。')

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    source = raw_dir / 'source.json'
    if source.exists() and json.loads(source.read_text())['sha256'] != digest:
        raise ValueError('原始文件校验失败：文件与下载记录不一致')
    df = pd.read_csv(path)
    print('文件:', path)
    print('SHA256:', digest)
    print('行数、列数:', df.shape)
    print('全部字段:', df.columns.tolist())
    print('\n前三条记录：')
    print(df[['ID', 'SMILES', 'Solubility']].head(3).to_string(index=False))
    print('\n关键字段缺失数：')
    print(df[['SMILES', 'Solubility']].isna().sum().to_string())
    print('\n标签概况（logS）：')
    print(df['Solubility'].describe().to_string())
    print('\n当前仅检查原始数据，尚未做结构有效性检查、清洗或建模。')


if __name__ == '__main__':
    main()
