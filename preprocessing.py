import pandas as pd

from load_data import load_data


# =========================================================
# LOAD RAW DATA
# =========================================================

def get_raw_data():

    return load_data()


# =========================================================
# REMOVE DUPLICATES
# =========================================================

def remove_duplicates(df):

    before = len(df)

    df = df.drop_duplicates().copy()

    after = len(df)

    removed = before - after

    return df, removed


# =========================================================
# HANDLE MISSING VALUES
# =========================================================

def handle_missing_values(df):

    df = df.copy()

    numerical_columns = df.select_dtypes(
        include=["number"]
    ).columns

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns

    for column in numerical_columns:

        if df[column].isnull().sum() > 0:

            median_value = df[column].median()

            if pd.isna(median_value):
                median_value = 0

            df[column] = df[column].fillna(
                median_value
            )

    for column in categorical_columns:

        if df[column].isnull().sum() > 0:

            mode = df[column].mode()

            if len(mode) > 0:

                df[column] = df[column].fillna(
                    mode.iloc[0]
                )

            else:

                df[column] = df[column].fillna(
                    "Unknown"
                )

    return df


# =========================================================
# COMPLETE PREPROCESSING
# =========================================================

def preprocess_data():

    df = get_raw_data()

    original_rows = len(df)

    original_columns = len(df.columns)

    original_missing = int(
        df.isnull().sum().sum()
    )

    # Remove duplicates
    df, duplicates_removed = (
        remove_duplicates(df)
    )

    # Handle missing values
    df = handle_missing_values(df)

    final_missing = int(
        df.isnull().sum().sum()
    )

    categorical_columns = list(
        df.select_dtypes(
            include=[
                "object",
                "category",
                "bool"
            ]
        ).columns
    )

    numerical_columns = list(
        df.select_dtypes(
            include=["number"]
        ).columns
    )

    summary = {

        "original_rows":
            original_rows,

        "original_columns":
            original_columns,

        "final_rows":
            len(df),

        "final_columns":
            len(df.columns),

        "duplicates_removed":
            duplicates_removed,

        "original_missing_values":
            original_missing,

        "missing_values_remaining":
            final_missing,

        "categorical_columns_encoded":
            len(categorical_columns),

        "categorical_columns":
            categorical_columns,

        "numerical_columns":
            numerical_columns
    }

    return df, summary


# =========================================================
# TEST
# =========================================================

if __name__ == "__main__":

    try:

        df, summary = preprocess_data()

        print("\n======================================")
        print("       PREPROCESSING COMPLETED")
        print("======================================")

        print(
            "\nOriginal Rows:",
            summary["original_rows"]
        )

        print(
            "Original Columns:",
            summary["original_columns"]
        )

        print(
            "Duplicates Removed:",
            summary["duplicates_removed"]
        )

        print(
            "Original Missing Values:",
            summary["original_missing_values"]
        )

        print(
            "Missing Values Remaining:",
            summary["missing_values_remaining"]
        )

        print(
            "Categorical Columns:",
            summary["categorical_columns_encoded"]
        )

        print(
            "\nFinal Dataset Shape:",
            df.shape
        )

    except Exception as e:

        print("\nPREPROCESSING ERROR:")
        print(e)