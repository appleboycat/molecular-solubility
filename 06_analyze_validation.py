"""只分析已有验证集预测，不训练、不调参、不访问测试集。"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def main():
    folder = ROOT / 'results' / 'baseline_v1'
    df = pd.read_csv(folder / 'validation_predictions.csv')
    truth = df['logS']
    prediction = df['random_forest_prediction']
    if not np.isfinite(df[['logS', 'random_forest_prediction']].to_numpy()).all():
        raise ValueError('标签或预测中有非有限值')
    df['error'] = prediction - truth
    df['absolute_error'] = df['error'].abs()
    # 固定、预先说明的标签区间；只分析验证误差，不据此改变测试划分。
    df['logS_range'] = pd.cut(truth, [-np.inf, -6, -4, -2, 0, np.inf], right=False)
    by_range = df.groupby('logS_range', observed=True).agg(
        count=('error', 'size'), MAE=('absolute_error', 'mean'),
        mean_error=('error', 'mean'),
    )
    worst = df.sort_values('absolute_error', ascending=False).head(10)
    df.to_csv(folder / 'validation_errors.csv', index=False)
    worst.to_csv(folder / 'validation_worst10.csv', index=False)
    by_range.to_csv(folder / 'validation_error_by_range.csv')

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    low = float(min(truth.min(), prediction.min()))
    high = float(max(truth.max(), prediction.max()))
    axes[0].scatter(truth, prediction, s=12, alpha=0.35)
    axes[0].plot([low, high], [low, high], 'k--', linewidth=1)
    axes[0].set(xlabel='Measured logS', ylabel='Predicted logS',
                title='Validation: prediction vs measurement')
    axes[1].scatter(truth, df['error'], s=12, alpha=0.35)
    axes[1].axhline(0, color='black', linestyle='--', linewidth=1)
    axes[1].set(xlabel='Measured logS', ylabel='Prediction - measurement',
                title='Validation: signed prediction error')
    fig.tight_layout()
    plot = folder / 'validation_diagnostics.png'
    fig.savefig(plot, dpi=160)
    plt.close(fig)
    print('验证样本数:', len(df))
    print(f"平均有符号误差: {df['error'].mean():.4f} logS（正=高估，负=低估）")
    print('\n按真实logS区间统计（区间含左端，不含右端）：')
    print(by_range.round(4).to_string())
    print('\n误差最大的前5条：')
    print(worst[['ID', 'logS', 'random_forest_prediction', 'error']].head(5).round(4).to_string(index=False))
    print('\n诊断图:', plot)
    print('另存了全部验证误差、最差10条和分区间统计CSV。')
    print('未读取测试集，未修改模型；误差大不等于标签一定错误。')


if __name__ == '__main__':
    main()
