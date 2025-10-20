# src/data_loader.py
"""
数据读取模块
支持：
- 单个Excel文件(多sheet，每个sheet是一个指标类，第一i列为年份'年份')
- 多个Excel / CSV文件按列合并(每个文件代表一个观测区)
输出：pandas.DataFrame，索引为DatatimeIndex（每年以'YYYY-01-01'表示）
"""

import os
import pandas as pd
from typing import Dict, List, Optional

def _year_col_to_datetime(df: pd.DataFrame, year_col: str = '年份') -> pd.Series:
    """
    将年份列(整数或字符串)转换为DatetimeIndex(以当年1月1日为时间点)
    """
    if year_col not in df.columns:
        raise ValueError(f"找不到年份列 '{year_col}'")
    years = df[year_col].astype(str).str.strip()
    # 支持 "1990", "1990-1992" 等（取第一个年份）
    years = years.str.split(r'\D+', expand=True)[0]
    datas = pd.to_datetime(years + "-01-01", format="%Y-%m-%d", errors='coerce')
    return datas


def read_excel_file(path: str, sheet_names: Optional[List[str]] = None,
                    year_col: str = "年份", prefix: Optional[str] = None) -> pd.DataFrame:
    """
    读取一个 excel 文件（可能含多个 sheet）。返回合并后的 DataFrame（index=DatetimeIndex）。
    参数:
      - path: excel 文件路径
      - sheet_names: None（读取所有 sheet）或 sheet 名称列表
      - year_col: sheet 中代表年份的列名
      - prefix: 若不为 None，则在列名前加上 prefix + '::' 以标识地域/文件来源
    每个 sheet 的第一列应包含年份并命名为 year_col（例如 '年份'）。
    """
    xls = pd.ExcelFile(path)
    sheets = sheet_names if sheet_names is not None else xls.sheet_names
    df_list = []
    for s in sheets:
        df = pd.read_excel(xls, sheet_name=s)
        dates = _year_col_to_datetime(df, year_col)
        # drop rows without valid date
        df = df.loc[dates.notna()].copy()
        df.index = dates.loc[dates.notna()]
        # drop the original year_col column from features
        if year_col in df.columns:
            df = df.drop(columns=[year_col])
        # prefix columns to avoid重名： e.g., "Region1::structure::soil_moisture"
        if prefix:
            new_cols = [f"{prefix}::{s}::{c}" for c in df.columns]
            df.columns = new_cols
        else:
            # add sheet name prefix to avoid collision across sheets
            new_cols = [f"{s}::{c}" for c in df.columns]
            df.columns = new_cols
        df_list.append(df)
    if not df_list:
        return pd.DataFrame()
    # outer join on index (years)
    merged = pd.concat(df_list, axis=1, join='outer').sort_index()
    return merged


def read_csv_file(path: str, year_col: str = "年份", prefix: Optional[str] = None) -> pd.DataFrame:
    """
    读取 csv 并把年份列转为 DatetimeIndex，prefix 表示来源标识
    """
    df = pd.read_csv(path)
    dates = _year_col_to_datetime(df, year_col)
    df = df.loc[dates.notna()].copy()
    df.index = dates.loc[dates.notna()]
    if year_col in df.columns:
        df = df.drop(columns=[year_col])
    if prefix:
        df.columns = [f"{prefix}::csv::{c}" for c in df.columns]
    return df.sort_index()


def read_folder(folder: str, sheet_names: Optional[List[str]] = None,
                year_col: str = "年份", file_pattern: Optional[List[str]] = None) -> pd.DataFrame:
    """
    读取文件夹中所有 Excel / CSV，按列合并成一个 DataFrame。
    - folder: 目录路径
    - sheet_names: 若为 None 则对每个 excel 读取所有 sheet
    - year_col: 年份列名
    - file_pattern: 可选后缀筛选，eg. ['.xlsx','.csv']
    返回 DataFrame（index=DatetimeIndex），列名会包含文件名与 sheet 以避免冲突
    """
    files = sorted(os.listdir(folder))
    dfs = []
    for fn in files:
        low = fn.lower()
        path = os.path.join(folder, fn)
        if file_pattern and not any(low.endswith(p.lower()) for p in file_pattern):
            continue
        if low.endswith('.xlsx') or low.endswith('.xls'):
            prefix = os.path.splitext(fn)[0]
            df = read_excel_file(path, sheet_names=sheet_names, year_col=year_col, prefix=prefix)
            dfs.append(df)
        elif low.endswith('.csv'):
            prefix = os.path.splitext(fn)[0]
            df = read_csv_file(path, year_col=year_col, prefix=prefix)
            dfs.append(df)
        else:
            continue
    if not dfs:
        return pd.DataFrame()
    merged = pd.concat(dfs, axis=1, join='outer').sort_index()
    return merged


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", default="../data/raw/simulated")
    args = parser.parse_args()
    df = read_folder(args.folder)
    print("读取合并后 DataFrame shape:", df.shape)
    print(df.head())