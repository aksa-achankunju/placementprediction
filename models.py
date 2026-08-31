import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from load_data import load_data


# =========================================================
# CONFIGURATION
# =========================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "saved_model"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "placement_model.pkl"
)

METADATA_PATH = os.path.join(
    MODEL_DIR,
    "metadata.pkl"
)


# =========================================================
# FIND TARGET COLUMN
# =========================================================

def find_target_column(df):

    columns = list(df.columns)

    # Most likely placement target names
    target_keywords = [
        "placement",
        "placed",
        "placementstatus",
        "placement_status",
        "placementresult",
        "placement_result",
        "hired",
        "selected",
        "employed",
        "jobstatus",
        "job_status"
    ]

    # First look for exact matches
    for column in columns:

        normalized = (
            str(column)
            .lower()
            .replace(" ", "")
            .replace("_", "")
            .replace("-", "")
        )

        if normalized in target_keywords:

            return column

    # Then look for partial matches
    for column in columns:

        normalized = (
            str(column)
            .lower()
            .replace(" ", "")
            .replace("_", "")
            .replace("-", "")
        )

        if (
            "placement" in normalized
            or "placed" in normalized
        ):

            return column

    # Safe fallback:
    # use the last column
    return columns[-1]


# =========================================================
# PREPARE TRAINING DATA
# =========================================================

def prepare_training_data():

    df = load_data()

    target_column = find_target_column(df)

    X = df.drop(
        columns=[target_column]
    ).copy()

    y = df[target_column].copy()

    # -----------------------------------------------------
    # Remove duplicate rows
    # -----------------------------------------------------

    combined = pd.concat(
        [X, y],
        axis=1
    )

    combined = combined.drop_duplicates()

    X = combined.drop(
        columns=[target_column]
    )

    y = combined[target_column]

    # -----------------------------------------------------
    # Identify ID columns
    # -----------------------------------------------------

    id_columns = []

    for column in X.columns:

        name = (
            str(column)
            .lower()
            .replace("_", "")
            .replace(" ", "")
        )

        if (
            name == "id"
            or name.endswith("id")
            or "studentid" in name
        ):

            id_columns.append(column)

    if id_columns:

        X = X.drop(
            columns=id_columns
        )

    # -----------------------------------------------------
    # Separate feature types
    # -----------------------------------------------------

    categorical_columns = list(
        X.select_dtypes(
            include=[
                "object",
                "category",
                "bool"
            ]
        ).columns
    )

    numerical_columns = list(
        X.select_dtypes(
            include=["number"]
        ).columns
    )

    # -----------------------------------------------------
    # Missing values
    # -----------------------------------------------------

    numeric_fill_values = {}

    for column in numerical_columns:

        median = X[column].median()

        if pd.isna(median):
            median = 0

        numeric_fill_values[column] = float(
            median
        )

        X[column] = X[column].fillna(
            median
        )

    categorical_fill_values = {}

    for column in categorical_columns:

        mode = X[column].mode()

        if len(mode) > 0:

            value = str(mode.iloc[0])

        else:

            value = "Unknown"

        categorical_fill_values[column] = value

        X[column] = X[column].fillna(
            value
        )

    # -----------------------------------------------------
    # Encode categorical features
    # -----------------------------------------------------

    encoders = {}

    for column in categorical_columns:

        encoder = LabelEncoder()

        X[column] = encoder.fit_transform(
            X[column].astype(str)
        )

        encoders[column] = encoder

    # -----------------------------------------------------
    # Encode target
    # -----------------------------------------------------

    target_encoder = None

    if (
        y.dtype == "object"
        or str(y.dtype) == "category"
        or y.dtype == "bool"
    ):

        target_encoder = LabelEncoder()

        y = target_encoder.fit_transform(
            y.astype(str)
        )

    else:

        y = y.fillna(
            y.mode().iloc[0]
            if len(y.mode()) > 0
            else 0
        )

    metadata = {

        "target_column":
            target_column,

        "feature_columns":
            list(X.columns),

        "categorical_columns":
            categorical_columns,

        "numerical_columns":
            numerical_columns,

        "id_columns":
            id_columns,

        "encoders":
            encoders,

        "target_encoder":
            target_encoder,

        "numeric_fill_values":
            numeric_fill_values,

        "categorical_fill_values":
            categorical_fill_values
    }

    return X, y, metadata


# =========================================================
# TRAIN MODEL
# =========================================================

def train_model():

    X, y, metadata = (
        prepare_training_data()
    )

    # -----------------------------------------------------
    # Train / test split
    # -----------------------------------------------------

    try:

        X_train, X_test, y_train, y_test = (
            train_test_split(
                X,
                y,
                test_size=TEST_SIZE,
                random_state=RANDOM_STATE,
                stratify=y
            )
        )

    except ValueError:

        X_train, X_test, y_train, y_test = (
            train_test_split(
                X,
                y,
                test_size=TEST_SIZE,
                random_state=RANDOM_STATE
            )
        )

    # -----------------------------------------------------
    # Random Forest
    # -----------------------------------------------------

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(
        X_train,
        y_train
    )

    # -----------------------------------------------------
    # Predictions
    # -----------------------------------------------------

    y_pred = model.predict(
        X_test
    )

    # -----------------------------------------------------
    # Metrics
    # -----------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )

    # -----------------------------------------------------
    # Save
    # -----------------------------------------------------

    os.makedirs(
        MODEL_DIR,
        exist_ok=True
    )

    joblib.dump(
        model,
        MODEL_PATH
    )

    joblib.dump(
        metadata,
        METADATA_PATH
    )

    result = {

        "model_name":
            "Random Forest Classifier",

        "target_column":
            metadata["target_column"],

        "total_rows":
            len(X),

        "training_rows":
            len(X_train),

        "testing_rows":
            len(X_test),

        "feature_count":
            len(X.columns),

        "accuracy":
            round(
                accuracy * 100,
                2
            ),

        "precision":
            round(
                precision * 100,
                2
            ),

        "recall":
            round(
                recall * 100,
                2
            ),

        "f1_score":
            round(
                f1 * 100,
                2
            )
    }

    return result


# =========================================================
# LOAD TRAINED MODEL
# =========================================================

def load_model_components():

    if not os.path.exists(
        MODEL_PATH
    ):

        raise FileNotFoundError(
            "Trained model not found. "
            "Please open Model Training "
            "and train the model first."
        )

    if not os.path.exists(
        METADATA_PATH
    ):

        raise FileNotFoundError(
            "Model metadata not found. "
            "Please retrain the model."
        )

    model = joblib.load(
        MODEL_PATH
    )

    metadata = joblib.load(
        METADATA_PATH
    )

    return model, metadata


# =========================================================
# GET PREDICTION FORM INFORMATION
# =========================================================

def get_prediction_fields():

    model, metadata = (
        load_model_components()
    )

    fields = []

    for column in metadata[
        "feature_columns"
    ]:

        if column in metadata[
            "categorical_columns"
        ]:

            encoder = metadata[
                "encoders"
            ][column]

            classes = [
                str(value)
                for value in encoder.classes_
            ]

            # Select box for small categories
            # Text input for very large categories
            if len(classes) <= 20:

                fields.append({

                    "name":
                        column,

                    "type":
                        "select",

                    "options":
                        classes

                })

            else:

                fields.append({

                    "name":
                        column,

                    "type":
                        "text",

                    "options":
                        classes[:20]

                })

        else:

            default_value = metadata[
                "numeric_fill_values"
            ].get(
                column,
                0
            )

            fields.append({

                "name":
                    column,

                "type":
                    "number",

                "default":
                    default_value

            })

    return fields


# =========================================================
# MAKE PREDICTION
# =========================================================

def make_prediction(input_data):

    model, metadata = (
        load_model_components()
    )

    feature_columns = metadata[
        "feature_columns"
    ]

    df = pd.DataFrame(
        columns=feature_columns
    )

    # -----------------------------------------------------
    # Build one input row
    # -----------------------------------------------------

    row = {}

    for column in feature_columns:

        value = input_data.get(
            column,
            ""
        )

        row[column] = value

    df = pd.DataFrame(
        [row]
    )

    # -----------------------------------------------------
    # Process numerical columns
    # -----------------------------------------------------

    for column in metadata[
        "numerical_columns"
    ]:

        value = df[column].iloc[0]

        try:

            numeric_value = float(value)

        except (
            ValueError,
            TypeError
        ):

            numeric_value = metadata[
                "numeric_fill_values"
            ].get(
                column,
                0
            )

        df[column] = numeric_value

    # -----------------------------------------------------
    # Process categorical columns
    # -----------------------------------------------------

    for column in metadata[
        "categorical_columns"
    ]:

        encoder = metadata[
            "encoders"
        ][column]

        value = str(
            df[column].iloc[0]
        )

        if value in encoder.classes_:

            encoded = encoder.transform(
                [value]
            )[0]

        else:

            # Unknown category:
            # use first known category
            encoded = encoder.transform(
                [encoder.classes_[0]]
            )[0]

        df[column] = encoded

    # -----------------------------------------------------
    # Ensure correct feature order
    # -----------------------------------------------------

    df = df[
        feature_columns
    ]

    # -----------------------------------------------------
    # Prediction
    # -----------------------------------------------------

    prediction = model.predict(
        df
    )[0]

    # -----------------------------------------------------
    # Probability
    # -----------------------------------------------------

    probability = None

    if hasattr(
        model,
        "predict_proba"
    ):

        probabilities = (
            model.predict_proba(df)[0]
        )

        probability = max(
            probabilities
        ) * 100

    # -----------------------------------------------------
    # Decode target
    # -----------------------------------------------------

    target_encoder = metadata[
        "target_encoder"
    ]

    if target_encoder is not None:

        prediction_label = (
            target_encoder
            .inverse_transform(
                [prediction]
            )[0]
        )

    else:

        prediction_label = prediction

    return {

        "prediction":
            str(prediction_label),

        "probability":
            round(
                probability,
                2
            )
            if probability is not None
            else None
    }


# =========================================================
# TEST
# =========================================================

if __name__ == "__main__":

    try:

        print("\n======================================")
        print("          MODEL TRAINING")
        print("======================================")

        result = train_model()

        print(
            "\nModel:",
            result["model_name"]
        )

        print(
            "Target:",
            result["target_column"]
        )

        print(
            "Total Rows:",
            result["total_rows"]
        )

        print(
            "Training Rows:",
            result["training_rows"]
        )

        print(
            "Testing Rows:",
            result["testing_rows"]
        )

        print(
            "Features:",
            result["feature_count"]
        )

        print(
            "Accuracy:",
            str(result["accuracy"]) + "%"
        )

        print(
            "Precision:",
            str(result["precision"]) + "%"
        )

        print(
            "Recall:",
            str(result["recall"]) + "%"
        )

        print(
            "F1 Score:",
            str(result["f1_score"]) + "%"
        )

        print("\n======================================")
        print("       MODEL TRAINING COMPLETED")
        print("======================================")

    except Exception as e:

        print("\nMODEL TRAINING ERROR:")
        print(e)