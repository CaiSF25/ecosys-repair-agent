import os
import pandas as pd
from typing import Dict, List

def read_excels_to_df(folder: str, sheet_name=None, time_col=None, parse_datas=True) -> pd.DataFrame:
    """
    Reads all .xlsx/ .xls/ .csv files in 'folder' and merges them by time index.
    Expects each file has a time column (or index) and one or more metric columns.
    Returns combined DataFrame with DatatimeIndex.
    """