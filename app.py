from flask import (
    Flask,
    render_template,
    request
)

from load_data import (
    get_data_summary,
    get_duplicate_count
)

from preprocessing import (
    preprocess_data
)

from eda import (
    perform_eda
)

from models import (
    train_model,
    make_prediction,
    get_prediction_fields
)


app = Flask(__name__)


# =========================================================
# DASHBOARD
# =========================================================

@app.route("/")
def index():

    return render_template(
        "index.html",
        active="none"
    )


# =========================================================
# DATA LOADING
# =========================================================

@app.route("/data-loading")
def data_loading():

    error = None

    summary = None

    duplicate_count = None

    try:

        summary = get_data_summary()

        duplicate_count = (
            get_duplicate_count()
        )

    except FileNotFoundError as e:

        error = str(e)

    except Exception as e:

        error = (
            f"Unexpected error: {e}"
        )

    return render_template(
        "index.html",

        active="data-loading",

        summary=summary,

        duplicate_count=
            duplicate_count,

        error=error
    )


# =========================================================
# PREPROCESSING
# =========================================================

@app.route("/preprocessing")
def preprocessing():

    error = None

    result = None

    try:

        processed_data, result = (
            preprocess_data()
        )

    except FileNotFoundError as e:

        error = str(e)

    except Exception as e:

        error = (
            f"Unexpected error: {e}"
        )

    return render_template(
        "index.html",

        active="preprocessing",

        preprocessing=result,

        error=error
    )


# =========================================================
# EDA
# =========================================================

@app.route("/eda")
def eda():

    error = None

    result = None

    try:

        result = perform_eda()

    except FileNotFoundError as e:

        error = str(e)

    except Exception as e:

        error = (
            f"Unexpected error: {e}"
        )

    return render_template(
        "index.html",

        active="eda",

        eda=result,

        error=error
    )


# =========================================================
# MODEL TRAINING
# =========================================================

@app.route("/model-training")
def model_training():

    error = None

    training = None

    try:

        training = train_model()

    except FileNotFoundError as e:

        error = str(e)

    except Exception as e:

        error = (
            f"Model training error: {e}"
        )

    return render_template(
        "index.html",

        active="model-training",

        training=training,

        error=error
    )


# =========================================================
# PREDICTION
# =========================================================

@app.route(
    "/prediction",
    methods=["GET", "POST"]
)
def prediction():

    error = None

    result = None

    fields = None

    try:

        fields = get_prediction_fields()

        if request.method == "POST":

            input_data = {}

            for field in fields:

                name = field["name"]

                input_data[name] = (
                    request.form.get(
                        name,
                        ""
                    )
                )

            result = make_prediction(
                input_data
            )

    except FileNotFoundError as e:

        error = str(e)

    except Exception as e:

        error = (
            f"Prediction error: {e}"
        )

    return render_template(
        "index.html",

        active="prediction",

        prediction=result,

        prediction_fields=fields,

        error=error
    )


# =========================================================
# RUN APPLICATION
# =========================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )