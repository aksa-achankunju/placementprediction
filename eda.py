import pandas as pd

from load_data import load_data


# =========================================================
# LOAD DATA
# =========================================================

def get_data():

    return load_data()


# =========================================================
# NUMERICAL COLUMNS
# =========================================================

def get_numerical_columns():

    df = get_data()

    return list(
        df.select_dtypes(
            include=["number"]
        ).columns
    )


# =========================================================
# CATEGORICAL COLUMNS
# =========================================================

def get_categorical_columns():

    df = get_data()

    return list(
        df.select_dtypes(
            include=[
                "object",
                "category",
                "bool"
            ]
        ).columns
    )


# =========================================================
# DESCRIPTIVE STATISTICS
# =========================================================

def get_descriptive_statistics():

    df = get_data()

    numerical_df = df.select_dtypes(
        include=["number"]
    )

    if numerical_df.empty:

        return []

    statistics = (
        numerical_df
        .describe()
        .round(2)
        .reset_index()
    )

    return statistics.to_dict(
        orient="records"
    )


# =========================================================
# UNIQUE VALUE INFORMATION
# =========================================================

def get_unique_value_information():

    df = get_data()

    information = []

    for column in df.columns:

        information.append({

            "column":
                column,

            "unique_values":
                int(df[column].nunique()),

            "missing_values":
                int(df[column].isnull().sum())

        })

    return information


# =========================================================
# CORRELATION
# =========================================================

def get_correlation_matrix():

    df = get_data()

    numerical_df = df.select_dtypes(
        include=["number"]
    )

    if numerical_df.empty:

        return {
            "columns": [],
            "values": []
        }

    correlation = (
        numerical_df
        .corr()
        .round(2)
    )

    return {

        "columns":
            list(correlation.columns),

        "values":
            correlation.values.tolist()
    }


# =========================================================
# EDA SUMMARY
# =========================================================

def get_eda_summary():

    df = get_data()

    numerical_columns = (
        get_numerical_columns()
    )

    categorical_columns = (
        get_categorical_columns()
    )

    return {

        "rows":
            int(df.shape[0]),

        "columns":
            int(df.shape[1]),

        "numerical_count":
            len(numerical_columns),

        "categorical_count":
            len(categorical_columns),

        "numerical_columns":
            numerical_columns,

        "categorical_columns":
            categorical_columns,

        "duplicate_count":
            int(df.duplicated().sum()),

        "missing_count":
            int(df.isnull().sum().sum())
    }


# =========================================================
# COMPLETE EDA
# =========================================================

def perform_eda():

    return {

        "summary":
            get_eda_summary(),

        "numerical_columns":
            get_numerical_columns(),

        "categorical_columns":
            get_categorical_columns(),

        "statistics":
            get_descriptive_statistics(),

        "unique_information":
            get_unique_value_information(),

        "correlation":
            get_correlation_matrix()
    }


# =========================================================
# TEST
# =========================================================

if __name__ == "__main__":

    result = perform_eda()

    print("\n======================================")
    print("       EXPLORATORY DATA ANALYSIS")
    print("======================================")

    print(
        "\nRows:",
        result["summary"]["rows"]
    )

    print(
        "Columns:",
        result["summary"]["columns"]
    )

    print(
        "Numerical Columns:",
        result["summary"]["numerical_count"]
    )

    print(
        "Categorical Columns:",
        result["summary"]["categorical_count"]
    )

    print(
        "Duplicate Rows:",
        result["summary"]["duplicate_count"]
    )

    print(
        "Missing Values:",
        result["summary"]["missing_count"]
    )

    print("\n======================================")
    print("             EDA COMPLETED")
    print("======================================")