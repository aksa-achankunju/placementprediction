import os
import pandas as pd


DATA_PATH = r"C:\Users\aksaa\OneDrive\Desktop\ML\placement_predict_50K Dataset.csv"


def load_data(path: str = DATA_PATH) -> pd.DataFrame:

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at: {path}"
        )

    df = pd.read_csv(path)

    return df


def get_duplicate_count(path: str = DATA_PATH) -> int:

    df = load_data(path)

    return int(df.duplicated().sum())


def get_data_summary(path: str = DATA_PATH) -> dict:

    df = load_data(path)

    summary = {
        "n_rows": int(df.shape[0]),

        "n_cols": int(df.shape[1]),

        "columns": list(df.columns),

        "dtypes": {
            col: str(dtype)
            for col, dtype in df.dtypes.items()
        },

        "missing_counts": {
            col: int(df[col].isna().sum())
            for col in df.columns
        },

        "preview": df.head(10).to_dict(
            orient="records"
        )
    }

    return summary


if __name__ == "__main__":

    data = load_data()

    print("\n===================================")
    print("       DATASET INFORMATION")
    print("===================================")

    print("Rows:", data.shape[0])
    print("Columns:", data.shape[1])

    print("\nCOLUMN NAMES:")

    for i, column in enumerate(
        data.columns,
        start=1
    ):
        print(
            f"{i} -> {column}"
        )

    print("\nDATA TYPES:")

    print(data.dtypes)

    print("\nMISSING VALUES:")

    print(data.isnull().sum())

    print("\nDUPLICATE ROWS:")

    print(data.duplicated().sum())

    print("\nFIRST 5 ROWS:")

    print(data.head())