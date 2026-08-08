from flask import Flask, request, render_template_string
import pandas as pd
import joblib
from pathlib import Path


# ============================================================
# 1. FLASK APP
# ============================================================

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent


# ============================================================
# 2. FILE PATHS
# ============================================================

MODEL_PATH = BASE_DIR / "models" / "lasso_house_price_model.pkl"
SCALER_PATH = BASE_DIR / "models" / "house_price_scaler.pkl"
COLUMNS_PATH = BASE_DIR / "models" / "model_columns.pkl"
DATA_PATH = BASE_DIR / "data" / "house_price.csv"


# ============================================================
# 3. LOAD MODEL, SCALER AND MODEL COLUMNS
# ============================================================

model = joblib.load(MODEL_PATH)

scaler = joblib.load(SCALER_PATH)

model_columns = joblib.load(COLUMNS_PATH)


# ============================================================
# 4. LOAD DATASET
# ============================================================

df = pd.read_csv(DATA_PATH)


# ============================================================
# 5. PREPARE REFERENCE DATA
# ============================================================

reference_data = df.drop(
    columns=["Order", "PID", "SalePrice"]
).copy()


# ============================================================
# 6. NUMERIC COLUMNS
# ============================================================

numeric_columns_to_convert = [
    "BsmtFin SF 1",
    "BsmtFin SF 2",
    "Bsmt Unf SF",
    "Total Bsmt SF",
    "Garage Yr Blt",
    "Bsmt Full Bath",
    "Bsmt Half Bath"
]


for column in numeric_columns_to_convert:

    reference_data[column] = pd.to_numeric(
        reference_data[column],
        errors="coerce"
    )


# ============================================================
# 7. CATEGORICAL COLUMNS
# ============================================================

categorical_columns = reference_data.select_dtypes(
    include=["object", "string", "category"]
).columns.tolist()


# ============================================================
# 8. FILL MISSING CATEGORICAL VALUES
#
# This is important because the training data contained
# categories such as Bsmt Qual_None.
# ============================================================

for column in categorical_columns:

    reference_data[column] = (
        reference_data[column]
        .fillna("None")
        .astype(str)
    )


# ============================================================
# 9. USER INPUT FIELDS
# ============================================================

user_fields = {

    "Overall Qual": {
        "label": "Overall Quality",
        "type": "number",
        "step": "1"
    },

    "Overall Cond": {
        "label": "Overall Condition",
        "type": "number",
        "step": "1"
    },

    "Year Built": {
        "label": "Year Built",
        "type": "number",
        "step": "1"
    },

    "Year Remod/Add": {
        "label": "Year Remodeled",
        "type": "number",
        "step": "1"
    },

    "Gr Liv Area": {
        "label": "Living Area (sq ft)",
        "type": "number",
        "step": "1"
    },

    "1st Flr SF": {
        "label": "1st Floor Area (sq ft)",
        "type": "number",
        "step": "1"
    },

    "2nd Flr SF": {
        "label": "2nd Floor Area (sq ft)",
        "type": "number",
        "step": "1"
    },

    "Total Bsmt SF": {
        "label": "Basement Area (sq ft)",
        "type": "number",
        "step": "1"
    },

    "Bedroom AbvGr": {
        "label": "Bedrooms",
        "type": "number",
        "step": "1"
    },

    "Full Bath": {
        "label": "Full Bathrooms",
        "type": "number",
        "step": "1"
    },

    "Half Bath": {
        "label": "Half Bathrooms",
        "type": "number",
        "step": "1"
    },

    "Fireplaces": {
        "label": "Fireplaces",
        "type": "number",
        "step": "1"
    },

    "Garage Cars": {
        "label": "Garage Cars",
        "type": "number",
        "step": "1"
    },

    "Garage Area": {
        "label": "Garage Area (sq ft)",
        "type": "number",
        "step": "1"
    },

    "Neighborhood": {
        "label": "Neighborhood",
        "type": "select"
    },

    "Kitchen Qual": {
        "label": "Kitchen Quality",
        "type": "select"
    },

    "Garage Type": {
        "label": "Garage Type",
        "type": "select"
    },

    "House Style": {
        "label": "House Style",
        "type": "select"
    }
}


# ============================================================
# 10. CATEGORICAL OPTIONS FOR DROPDOWNS
# ============================================================

categorical_options = {}


for column, information in user_fields.items():

    if information["type"] == "select":

        values = (
            reference_data[column]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        values.sort()

        categorical_options[column] = values


# ============================================================
# 11. DEFAULT VALUES FOR ALL ORIGINAL FEATURES
# ============================================================

defaults = {}


for column in reference_data.columns:

    if pd.api.types.is_numeric_dtype(reference_data[column]):

        median = reference_data[column].median()

        if pd.isna(median):
            median = 0

        defaults[column] = median

    else:

        mode = reference_data[column].mode()

        if len(mode) > 0:
            defaults[column] = mode.iloc[0]
        else:
            defaults[column] = "None"


# ============================================================
# 12. HTML
# ============================================================

HTML = """

<!DOCTYPE html>

<html>

<head>

    <meta charset="UTF-8">

    <title>House Price Prediction</title>

    <style>

        * {
            box-sizing: border-box;
        }

        body {

            margin: 0;

            padding: 40px 20px;

            font-family:
                Arial,
                Helvetica,
                sans-serif;

            background:
                linear-gradient(
                    135deg,
                    #eef2ff,
                    #f8fafc
                );

            color: #1e293b;
        }

        .container {

            max-width: 1000px;

            margin: auto;

            background: white;

            padding: 35px;

            border-radius: 16px;

            box-shadow:
                0 10px 30px
                rgba(0, 0, 0, 0.08);
        }

        .header {

            text-align: center;

            margin-bottom: 30px;
        }

        .header h1 {

            margin: 0;

            font-size: 32px;

            color: #1e3a8a;
        }

        .header p {

            margin-top: 8px;

            color: #64748b;

            font-size: 15px;
        }

        .section-title {

            margin-top: 25px;

            margin-bottom: 18px;

            padding-bottom: 8px;

            border-bottom:
                2px solid #e2e8f0;

            font-size: 19px;

            color: #334155;
        }

        .grid {

            display: grid;

            grid-template-columns:
                repeat(3, 1fr);

            gap: 18px;
        }

        .field {

            display: flex;

            flex-direction: column;
        }

        label {

            margin-bottom: 7px;

            font-size: 14px;

            font-weight: 600;

            color: #475569;
        }

        input,
        select {

            width: 100%;

            padding: 11px 12px;

            border:
                1px solid #cbd5e1;

            border-radius: 8px;

            background: white;

            font-size: 14px;

            outline: none;
        }

        input:focus,
        select:focus {

            border-color: #2563eb;

            box-shadow:
                0 0 0 2px
                rgba(37, 99, 235, 0.12);
        }

        .button-container {

            margin-top: 30px;
        }

        button {

            width: 100%;

            padding: 14px;

            border: none;

            border-radius: 9px;

            background: #2563eb;

            color: white;

            font-size: 17px;

            font-weight: bold;

            cursor: pointer;
        }

        button:hover {

            background: #1d4ed8;
        }

        .result {

            margin-top: 28px;

            padding: 24px;

            text-align: center;

            border-radius: 12px;

            background: #ecfdf5;

            border:
                1px solid #a7f3d0;
        }

        .result-title {

            font-size: 15px;

            color: #047857;

            margin-bottom: 8px;
        }

        .price {

            font-size: 32px;

            font-weight: bold;

            color: #065f46;
        }

        .error {

            margin-top: 25px;

            padding: 15px;

            border-radius: 8px;

            background: #fef2f2;

            border:
                1px solid #fecaca;

            color: #b91c1c;
        }

        @media (max-width: 800px) {

            .grid {

                grid-template-columns:
                    repeat(2, 1fr);
            }
        }

        @media (max-width: 550px) {

            .grid {

                grid-template-columns: 1fr;
            }

            .container {

                padding: 22px;
            }
        }

    </style>

</head>


<body>

<div class="container">

    <div class="header">

        <h1>🏠 House Price Prediction</h1>

        <p>
            Enter the property details to estimate
            the house sale price.
        </p>

    </div>


    <form method="POST">


        <div class="section-title">
            Property Information
        </div>


        <div class="grid">

            {% for column in user_fields %}

                {% if user_fields[column]["type"] == "number" %}

                <div class="field">

                    <label>
                        {{ user_fields[column]["label"] }}
                    </label>

                    <input
                        type="number"
                        name="{{ column }}"
                        step="{{ user_fields[column]['step'] }}"
                        value="{{ form_values.get(column, defaults[column]) }}"
                        required
                    >

                </div>

                {% endif %}

            {% endfor %}

        </div>


        <div class="section-title">
            Additional Information
        </div>


        <div class="grid">

            {% for column in user_fields %}

                {% if user_fields[column]["type"] == "select" %}

                <div class="field">

                    <label>
                        {{ user_fields[column]["label"] }}
                    </label>

                    <select
                        name="{{ column }}"
                        required
                    >

                        {% for value in categorical_options[column] %}

                        <option
                            value="{{ value }}"
                            {% if form_values.get(column, defaults[column]) == value %}
                            selected
                            {% endif %}
                        >

                            {{ value }}

                        </option>

                        {% endfor %}

                    </select>

                </div>

                {% endif %}

            {% endfor %}

        </div>


        <div class="button-container">

            <button type="submit">
                Predict House Price
            </button>

        </div>

    </form>


    {% if prediction is not none %}

    <div class="result">

        <div class="result-title">
            Estimated Sale Price
        </div>

        <div class="price">
            ${{ "{:,.2f}".format(prediction) }}
        </div>

    </div>

    {% endif %}


    {% if error %}

    <div class="error">

        <strong>Error:</strong>

        {{ error }}

    </div>

    {% endif %}


</div>

</body>

</html>

"""


# ============================================================
# 13. HOME ROUTE
# ============================================================

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None

    error = None

    form_values = {}


    if request.method == "POST":

        try:

            # ------------------------------------------------
            # Get user inputs
            # ------------------------------------------------

            for column in user_fields:

                form_values[column] = request.form.get(column)


            # ------------------------------------------------
            # Start with defaults for all 75 features
            # ------------------------------------------------

            new_house = defaults.copy()


            # ------------------------------------------------
            # Replace defaults with user values
            # ------------------------------------------------

            for column in user_fields:

                value = request.form.get(column)


                if user_fields[column]["type"] == "select":

                    new_house[column] = value

                else:

                    new_house[column] = float(value)


            # ------------------------------------------------
            # Convert to DataFrame
            # ------------------------------------------------

            new_house_df = pd.DataFrame(
                [new_house]
            )


            # ------------------------------------------------
            # Combine training reference + new house
            # ------------------------------------------------

            combined = pd.concat(
                [
                    reference_data,
                    new_house_df
                ],
                ignore_index=True
            )


            # ------------------------------------------------
            # One-hot encode
            # ------------------------------------------------

            combined_encoded = pd.get_dummies(
                combined,
                drop_first=True
            )


            # ------------------------------------------------
            # Take only new house
            # ------------------------------------------------

            new_house_encoded = (
                combined_encoded.iloc[[-1]]
            )


            # ------------------------------------------------
            # EXACTLY match training columns
            # ------------------------------------------------

            new_house_encoded = (
                new_house_encoded.reindex(
                    columns=model_columns,
                    fill_value=0
                )
            )


            # ------------------------------------------------
            # Fill missing values
            # ------------------------------------------------

            new_house_encoded = (
                new_house_encoded.fillna(0)
            )


            # ------------------------------------------------
            # Scale
            # ------------------------------------------------

            new_house_scaled = scaler.transform(
                new_house_encoded
            )


            # ------------------------------------------------
            # Predict
            # ------------------------------------------------

            predicted_price = model.predict(
                new_house_scaled
            )[0]


            prediction = round(
                float(predicted_price),
                2
            )


        except Exception as e:

            error = str(e)


    return render_template_string(

        HTML,

        user_fields=user_fields,

        categorical_options=categorical_options,

        defaults=defaults,

        form_values=form_values,

        prediction=prediction,

        error=error
    )


# ============================================================
# 14. RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    app.run(
        debug=True
    )