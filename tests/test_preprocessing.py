"""
自包含测试脚本：
- 生成模拟数据（data/raw/simulated/region_1.xlsx），4 个 sheet（structure, quality, service, drivers）
- 每个 sheet 各自有若干指标，总计 30 个指标（按需求）
- 用 src.data_loader.read_folder 读取合并 DataFrame
- 用 src.preprocessing.impute_df 填补缺失，并 assert 无 NaN
- fit scalers -> transform -> inverse_transform -> assert 恢复误差很小
- sliding_windows: 检查 windows 数量和 shape
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path

# 请确保被测模块在 Python path 中（如果你是从仓库根目录运行此脚本，下面导入路径应可用）
from src.data_loader import read_folder
from src.preprocessing import impute_df, fit_scalers, transform_with_scalers, inverse_transform_with_scalers, sliding_windows

def generate_simulated_excel(out_folder: str, region_name: str = "region_sim", start_year: int = 1990, n_years: int = 35, total_indicators: int = 30):
    """
    生成一个 excel，4 个 sheet，每个 sheet 分配大约 total_indicators/4 个指标，
    每个 sheet 的第一列为 '年份'，之后为指标列名 '指标1','指标2',...
    部分值设置为 NaN 以测试插值
    """
    Path(out_folder).mkdir(parents=True, exist_ok=True)
    years = np.arange(start_year, start_year + n_years)
    sheet_names = ["structure", "quality", "service", "drivers"]
    # 分配指标数
    base = total_indicators // len(sheet_names)
    counts = [base] * len(sheet_names)
    remainder = total_indicators - base * len(sheet_names)
    for i in range(remainder):
        counts[i] += 1
    writer_path = os.path.join(out_folder, f"{region_name}.xlsx")
    with pd.ExcelWriter(writer_path, engine='openpyxl') as writer:
        col_idx = 0
        for s, cnt in zip(sheet_names, counts):
            data = {}
            data['年份'] = years
            for j in range(cnt):
                col_idx += 1
                # 生成带趋势的随机数据
                trend = (np.linspace(0, 1, n_years) * np.random.uniform(0.5, 2.0))
                noise = np.random.randn(n_years) * np.random.uniform(0.01, 0.2)
                series = 0.5 * trend + noise + np.random.uniform(-0.2, 0.2)
                # 随机插入 NaN（约 10%）
                mask = np.random.rand(n_years) < 0.1
                series[mask] = np.nan
                data[f"指标{col_idx}"] = series
            df = pd.DataFrame(data)
            df.to_excel(writer, sheet_name=s, index=False)
    print(f"已生成模拟 Excel: {writer_path}")
    return writer_path

def run_tests():
    # 1) 生成模拟数据
    out_dir = "../data/raw/simulated"  # 修改为相对根目录的路径
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    excel_path = generate_simulated_excel(out_dir, region_name="region1", start_year=1990, n_years=35, total_indicators=30)

    # 2) 读取目录
    df = read_folder(out_dir, year_col="年份")
    print("读取 DataFrame shape:", df.shape)
    assert not df.empty, "读取失败，DataFrame 为空"

    # 3) 插值填补
    df_imputed = impute_df(df, method='linear')
    # 检查是否还有 NaN
    n_na = df_imputed.isna().sum().sum()
    print("插值后 NaN 数量:", n_na)
    assert n_na == 0, "插值后仍然存在 NaN，检查插值逻辑"

    # 4) scaler fit/transform/inverse -> 误差小
    scalers = fit_scalers(df_imputed, scaler_type='standard')
    df_scaled = transform_with_scalers(df_imputed, scalers)
    df_rec = inverse_transform_with_scalers(df_scaled, scalers)
    # 允许数值上的微小误差
    max_abs_err = (df_rec - df_imputed).abs().max().max()
    print("最大重建误差:", max_abs_err)
    assert max_abs_err < 1e-6 or np.isclose(max_abs_err, 0, atol=1e-6), "反标准化误差超出容忍范围"

    # 5) sliding windows
    window_len = 10
    X, ts = sliding_windows(df_scaled, window_len=window_len, step=1)
    expected_n_windows = df_scaled.shape[0] - window_len + 1
    print("窗口数量:", X.shape[0], "期望:", expected_n_windows)
    assert X.shape[0] == expected_n_windows, "滑窗数量不对"
    assert X.shape[1] == window_len and X.shape[2] == df_scaled.shape[1], "滑窗 shape 不对"

    print("所有测试通过 ✅")

if __name__ == "__main__":
    run_tests()