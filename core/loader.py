import pandas as pd

def load_csv_file(path: str) -> pd.DataFrame:
    return pd.read_csv(path)
