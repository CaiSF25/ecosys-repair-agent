"""
预处理模块：
- 插值 / 填充 (时间序列插值优先)
- 标准差(每列单独 fit StandardScaler 或 MinMaxScaler)
- 反标准化 (inverse transform)
- 滑窗生成 (sliding windows)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from typing import Tuple, Dict, Any

def impute_df(df: pd.DataFrame, method: str = "linear") -> pd.DataFrame:
    """
    time-based interpolation -> ffill -> bfill
    :param method: 'linear'（默认）, 'ffill', 'mean'
    返回填补后的 DataFrame
    """
    if method == "linear":
        out = df.copy()
        # pandas interpolate requires datetime-like index for method='time'
        try:
            out = out.interpolate(method='time', limit_direction='both')
        except Exception:
            # fallback to linear along index
            out = out.interpolate(method='linear', limit_direction='both')
        out = out.ffill().bfill()
        return out
    elif method == "ffill":
        return df.ffill().bfill()
    elif method == "mean":
        return df.fillna(df.mean())
    else:
        raise ValueError("unsupported impute method: " + str(method))


def fit_scalers(df: pd.DataFrame, scaler_type: str = "standard") -> Dict[str, Any]:
    """
    对 DataFrame 中的每列分别 fit StandardScaler 或 MinMaxScaler。
    :param df: 输入 DataFrame
    :param scaler_type: 'standard'（默认）或 'minmax'
    :return: 包含每个列名对应 scaler 的字典
    """
    scalers = {}
    for c in df.columns:
        col = df[[c]].astype(float).values    # shape (n, 1)
        if scaler_type == "standard":
            s = StandardScaler()
        elif scaler_type == "minmax":
            s = MinMaxScaler()
        else:
            raise ValueError("scaler_type must be 'standard' or 'minmax'")
        s.fit(col)
        scalers[c] = s
    return scalers


def transform_with_scalers(df: pd.DataFrame, scalers: Dict[str, Any]) -> pd.DataFrame:
    """
    使用给定的 scalers 对 DataFrame 每列进行 transform, 返回新的 DataFrame
    :param df:
    :param scalers:
    :return:
    """
    out = pd.DataFrame(index=df.index)
    for c in df.columns:
        if c not in scalers:
            raise KeyError(f"Scalers 未包含列 {c}")
        arr = scalers[c].transform(df[[c]].astype(float).values)
        out[c] = arr.flatten()
    # 修复：使用正确的索引设置
    out.index = df.index
    return out


def inverse_transform_with_scalers(scaled_df: pd.DataFrame, scalers: Dict[str, Any]) -> pd.DataFrame:
    out = pd.DataFrame(index=scaled_df.index)
    for c in scaled_df.columns:
        if c not in scalers:
            raise KeyError(f"Scalers 未包含列 {c}")
        arr = scalers[c].inverse_transform(scaled_df[[c]].astype(float).values)
        out[c] = arr.flatten()
    # 修复：使用正确的索引设置
    out.index = scaled_df.index
    return out


def sliding_windows(df: pd.DataFrame, window_len: int, step: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """
    将 DataFrame (n_time, n_features) 切成滑动窗口
    返回:
      - X_windows: np.ndarray shape (n_windows, window_len, n_features)
      - timestamps: np.ndarray of length n_windows，表示每个窗口的结束时间（Datetime64）
    注意：若 df 的时间索引不是等间隔（例如年份缺项），窗口按行数切分（需要保证时间连续性由用户保证）
    """
    values = df.values  # (n_time, n_features)
    n_time, n_features = values.shape
    if window_len > n_time:
        raise ValueError("window_len must be <= number of time steps")
    windows = []
    ts = []
    for start in range(0, n_time - window_len + 1, step):
        end = start + window_len
        windows.append(values[start:end])
        # 默认把 timestamp 定为窗口的最后一个时间点
        ts.append(df.index[end - 1])
    X = np.stack(windows)  # (n_windows, window_len, n_features)
    timestamps = np.array(ts, dtype='datetime64[ns]')
    return X, timestamps


if __name__ == "__main__":
    # 简单自测
    import numpy as np
    idx = pd.date_range("2000-01-01", periods=10, freq='Y')
    df = pd.DataFrame(np.random.randn(10,3), index=idx, columns=['a','b','c'])
    print("原始 shape:", df.shape)
    X, ts = sliding_windows(df, window_len=5)
    print("windows shape:", X.shape, "timestamps:", ts[:3])