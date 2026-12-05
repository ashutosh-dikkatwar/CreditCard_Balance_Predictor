import os
import pickle
import logging

import numpy as np

from flask import Flask, request, render_template_string, jsonify

# --------------------------------------------------
# APP CONFIGURATION
# --------------------------------------------------

app = Flask(__name__)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "ANN_Reg.pkl")


# --------------------------------------------------
# MODEL FEATURES
# Exact order from your ANN Practice notebook
# --------------------------------------------------

FEATURES = [
    "Income",
    "Limit",
    "Rating",
    "Cards",
    "Age",
    "Gender",
    "Student",
    "Married",
    "Ethnicity"
]

CATEGORICAL_OPTIONS = {
    "Gender": {
        "Female": 0,
        "Male": 1
    },
    "Student": {
        "No": 0,
        "Yes": 1
    },
    "Married": {
        "No": 0,
        "Yes": 1
    },
    "Ethnicity": {
        "African American": 0,
        "Asian": 1,
        "Caucasian": 2
    }
}

NUMERIC_FEATURES = [
    "Income",
    "Limit",
    "Rating",
    "Cards",
    "Age"
]


# --------------------------------------------------
# LOAD TRAINED ANN MODEL
# --------------------------------------------------

model = None

try:
    with open(MODEL_PATH, "rb") as file:
        # Only load pickle files from trusted sources.
        model = pickle.load(file)

    logger.info("ANN_Reg model loaded successfully.")

except Exception:
    logger.exception("Unable to load ANN_Reg.pkl")


# --------------------------------------------------
# SAMPLE INPUT FROM YOUR NOTEBOOK
# --------------------------------------------------

SAMPLE_DATA = {
    "Income": "14.891",
    "Limit": "3606",
    "Rating": "283",
    "Cards": "2",
    "Age": "34",
    "Gender": "Male",
    "Student": "No",
    "Married": "Yes",
    "Ethnicity": "Caucasian"
}


# --------------------------------------------------
# HTML TEMPLATE
# --------------------------------------------------

HTML = r"""
<!DOCTYPE html>
<html lang="en">

<head>

<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>NeuralCast | Credit Balance Predictor</title>

<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>

<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap" rel="stylesheet">

<style>

:root {
    --bg: #f5f3ef;
    --surface: #fffefa;
    --surface2: #f0eee8;
    --text: #292b35;
    --muted: #85848c;
    --border: #e8e4dc;
    --accent: #8171a8;
    --accent-hover: #706092;
    --accent-soft: #eee9f6;
    --coral: #d58b78;
    --green: #648d7b;
    --danger: #c76c69;
    --shadow: 0 12px 40px rgba(47,43,58,.055);
}

[data-theme="dark"] {
    --bg: #191b22;
    --surface: #242630;
    --surface2: #2d303b;
    --text: #f0edf4;
    --muted: #a19eac;
    --border: #393b48;
    --accent: #b1a0d5;
    --accent-hover: #c2b3e1;
    --accent-soft: #363044;
    --coral: #e5a18d;
    --green: #8ab69f;
    --danger: #e28d88;
    --shadow: 0 12px 40px rgba(0,0,0,.18);
}

* {
    box-sizing: border-box;
    margin: 0;
    padding: 0;
}

body {
    background: var(--bg);
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
    min-height: 100vh;
    transition: background .25s, color .25s;
}

button, input, select {
    font: inherit;
}

button {
    cursor: pointer;
}

.container {
    width: min(1120px, 92%);
    margin: auto;
}

/* HEADER */

header {
    padding: 21px 0;
    border-bottom: 1px solid var(--border);
}

.nav {
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
}

.logo {
    width: 43px;
    height: 43px;
    display: grid;
    place-items: center;
    background: var(--accent-soft);
    color: var(--accent);
    border-radius: 14px;
    font-size: 21px;
    font-weight: 800;
}

.brand h2 {
    font-family: Manrope, sans-serif;
    font-size: 19px;
    font-weight: 800;
}

.brand small {
    color: var(--muted);
    font-size: 11px;
}

.theme-btn {
    background: var(--surface);
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 12px;
    padding: 10px 15px;
    font-size: 12px;
}

/* HERO */

.hero {
    padding: 48px 0 30px;
}

.eyebrow {
    display: inline-block;
    background: var(--accent-soft);
    color: var(--accent);
    border-radius: 30px;
    padding: 7px 13px;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1px;
    margin-bottom: 17px;
}

.hero h1 {
    font-family: Manrope, sans-serif;
    font-size: clamp(30px, 5vw, 43px);
    line-height: 1.2;
    letter-spacing: -1.6px;
    margin-bottom: 13px;
}

.hero h1 span {
    color: var(--accent);
}

.hero p {
    color: var(--muted);
    font-size: 14px;
    max-width: 610px;
    line-height: 1.8;
}

.status-row {
    display: flex;
    align-items: center;
    gap: 9px;
    margin-top: 21px;
    color: var(--muted);
    font-size: 12px;
}

.status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--green);
}

/* MAIN LAYOUT */

.layout {
    display: grid;
    grid-template-columns: 1.35fr .85fr;
    gap: 22px;
    align-items: start;
    padding-bottom: 50px;
}

.card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 25px;
    box-shadow: var(--shadow);
}

.card-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 24px;
}

.card-header h3 {
    font-family: Manrope, sans-serif;
    font-size: 17px;
}

.card-header p {
    color: var(--muted);
    font-size: 12px;
    margin-top: 5px;
}

.counter {
    color: var(--accent);
    background: var(--accent-soft);
    padding: 7px 10px;
    border-radius: 9px;
    font-size: 10px;
    font-weight: 800;
    white-space: nowrap;
}

/* INPUTS */

.input-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 19px;
}

.section-label {
    grid-column: 1 / -1;
    font-size: 11px;
    font-weight: 800;
    color: var(--accent);
    letter-spacing: .7px;
    padding-bottom: 3px;
    border-bottom: 1px solid var(--border);
}

.field label {
    display: block;
    font-size: 12px;
    font-weight: 700;
    margin-bottom: 8px;
}

.field input,
.field select {
    width: 100%;
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 13px 12px;
    outline: none;
    font-size: 13px;
    transition: .2s;
}

.field input:focus,
.field select:focus {
    border-color: var(--accent);
    box-shadow: 0 0 0 3px var(--accent-soft);
}

.field select option {
    background: var(--surface);
    color: var(--text);
}

.helper {
    color: var(--muted);
    font-size: 10px;
    margin-top: 6px;
}

/* BUTTONS */

.actions {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 27px;
}

.primary-btn {
    flex: 1;
    background: var(--accent);
    color: white;
    border: none;
    border-radius: 11px;
    padding: 14px 18px;
    font-size: 13px;
    font-weight: 800;
    transition: .2s;
}

.primary-btn:hover {
    background: var(--accent-hover);
    transform: translateY(-1px);
}

.primary-btn:disabled {
    opacity: .6;
    cursor: wait;
}

.secondary-btn {
    background: var(--surface2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 13px 15px;
    font-size: 12px;
    font-weight: 700;
}

/* RESULT */

.result-card {
    background: var(--accent-soft);
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 22px;
}

.result-icon {
    width: 43px;
    height: 43px;
    display: grid;
    place-items: center;
    background: var(--surface);
    border-radius: 13px;
    margin-bottom: 18px;
    font-size: 21px;
    color: var(--accent);
}

.result-label {
    font-size: 10px;
    font-weight: 800;
    color: var(--muted);
    letter-spacing: 1px;
    text-transform: uppercase;
}

.result-value {
    font-family: Manrope, sans-serif;
    font-size: clamp(29px, 4vw, 38px);
    font-weight: 800;
    margin: 10px 0;
    overflow-wrap: anywhere;
}

.result-description {
    font-size: 12px;
    color: var(--muted);
    line-height: 1.8;
}

.empty-result {
    color: var(--muted);
    font-size: 13px;
    line-height: 1.8;
    padding: 15px 0;
}

.error-box {
    color: var(--danger);
    background: var(--surface);
    border: 1px solid var(--danger);
    border-radius: 10px;
    padding: 12px;
    font-size: 12px;
    margin-top: 16px;
}

/* MODEL INFO */

.side-section {
    margin-top: 22px;
}

.side-section h4 {
    font-size: 13px;
    margin-bottom: 12px;
}

.info-item {
    display: flex;
    justify-content: space-between;
    gap: 10px;
    padding: 12px 0;
    border-bottom: 1px solid var(--border);
    font-size: 12px;
}

.info-item span:first-child {
    color: var(--muted);
}

.info-item span:last-child {
    font-weight: 700;
    text-align: right;
}

/* HISTORY */

.history-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    padding: 12px 0;
    border-bottom: 1px solid var(--border);
    font-size: 12px;
}

.history-item strong {
    color: var(--accent);
}

.history-empty {
    color: var(--muted);
    font-size: 12px;
    line-height: 1.7;
}

.clear-history {
    background: none;
    border: 0;
    color: var(--accent);
    font-size: 11px;
    font-weight: 700;
}

/* FOOTER */

footer {
    text-align: center;
    padding: 23px 0;
    border-top: 1px solid var(--border);
    color: var(--muted);
    font-size: 11px;
    line-height: 1.8;
}

@media(max-width: 760px) {
    .layout {
        grid-template-columns: 1fr;
    }

    .hero {
        padding-top: 35px;
    }
}

@media(max-width: 480px) {
    .input-grid {
        grid-template-columns: 1fr;
    }

    .card {
        padding: 19px;
    }

    .hero h1 {
        font-size: 31px;
    }

    .actions {
        flex-direction: column;
    }
}

</style>
</head>

<body>

<header>
    <div class="container nav">

        <div class="brand">
            <div class="logo">N</div>

            <div>
                <h2>NeuralCast</h2>
                <small>Credit intelligence studio</small>
            </div>
        </div>

        <button class="theme-btn" id="themeToggle">
            ◐ Dark mode
        </button>

    </div>
</header>


<main class="container">

    <section class="hero">

        <div class="eyebrow">
            ARTIFICIAL NEURAL NETWORK · REGRESSION
        </div>

        <h1>
            Understand your credit<br>
            <span>balance prediction.</span>
        </h1>

        <p>
            Enter your credit profile information and let the
            trained Artificial Neural Network estimate your
            credit card balance.
        </p>

        <div class="status-row">
            <span class="status-dot"></span>
            ANN Regression Model
            <span>•</span>
            9 Input Features
            <span>•</span>
            TensorFlow
        </div>

    </section>


    <div class="layout">

        <!-- INPUT SECTION -->

        <section class="card">

            <div class="card-header">

                <div>
                    <h3>Credit profile inputs</h3>
                    <p>Provide your information below.</p>
                </div>

                <span class="counter">09 FEATURES</span>

            </div>


            <form method="POST" id="predictionForm">

                <div class="input-grid">

                    <div class="section-label">
                        FINANCIAL INFORMATION
                    </div>

                    {% for feature in numeric_features %}

                    <div class="field">

                        <label for="{{ feature }}">
                            {{ feature }}
                        </label>

                        <input
                            type="number"
                            step="any"
                            min="0"
                            name="{{ feature }}"
                            id="{{ feature }}"
                            placeholder="Enter {{ feature }}"
                            value="{{ values.get(feature, '') }}"
                            required
                        >

                        <div class="helper">
                            Enter a valid numerical value
                        </div>

                    </div>

                    {% endfor %}


                    <div class="section-label">
                        PERSONAL INFORMATION
                    </div>


                    {% for feature, options in categorical_options.items() %}

                    <div class="field">

                        <label for="{{ feature }}">
                            {{ feature }}
                        </label>

                        <select
                            name="{{ feature }}"
                            id="{{ feature }}"
                            required
                        >

                            <option value="" disabled
                                {% if not values.get(feature) %}selected{% endif %}>
                                Select {{ feature }}
                            </option>

                            {% for option in options.keys() %}

                            <option
                                value="{{ option }}"
                                {% if values.get(feature) == option %}selected{% endif %}
                            >
                                {{ option }}
                            </option>

                            {% endfor %}

                        </select>

                        <div class="helper">
                            Select your {{ feature|lower }}
                        </div>

                    </div>

                    {% endfor %}

                </div>


                <div class="actions">

                    <button
                        type="submit"
                        class="primary-btn"
                        id="predictBtn"
                    >
                        <span id="btnText">
                            Generate prediction →
                        </span>
                    </button>

                    <button
                        type="button"
                        class="secondary-btn"
                        id="sampleBtn"
                    >
                        Use sample
                    </button>

                    <button
                        type="button"
                        class="secondary-btn"
                        id="resetBtn"
                    >
                        Reset
                    </button>

                </div>

            </form>


            {% if error %}

            <div class="error-box">
                {{ error }}
            </div>

            {% endif %}

        </section>


        <!-- RESULT SECTION -->

        <aside>

            <section class="card">

                <div class="card-header">

                    <div>
                        <h3>Prediction insight</h3>
                        <p>Your ANN model output.</p>
                    </div>

                </div>


                <div class="result-card">

                    <div class="result-icon">✦</div>

                    <div class="result-label">
                        Estimated credit balance
                    </div>


                    {% if prediction is not none %}

                    <div class="result-value">
                        {{ "%.2f"|format(prediction) }}
                    </div>

                    <p class="result-description">

                        Based on the credit profile you entered,
                        your trained ANN model estimates a
                        credit card balance of

                        <strong>
                            {{ "%.2f"|format(prediction) }}
                        </strong>.

                        This is a model-generated estimate,
                        not an actual account balance.

                    </p>

                    {% else %}

                    <div class="empty-result">

                        Your predicted credit balance will
                        appear here.

                        <br><br>

                        Complete all nine input fields
                        and click Generate Prediction.

                    </div>

                    {% endif %}

                </div>


                <div class="side-section">

                    <h4>Model information</h4>

                    <div class="info-item">
                        <span>Model architecture</span>
                        <span>ANN</span>
                    </div>

                    <div class="info-item">
                        <span>Hidden layers</span>
                        <span>10 + 12 neurons</span>
                    </div>

                    <div class="info-item">
                        <span>Output neurons</span>
                        <span>1</span>
                    </div>

                    <div class="info-item">
                        <span>Activation</span>
                        <span>ReLU / Linear</span>
                    </div>

                    <div class="info-item">
                        <span>Target variable</span>
                        <span>Balance</span>
                    </div>

                </div>

            </section>


            <!-- HISTORY -->

            <section class="card side-section">

                <div class="card-header">

                    <div>
                        <h3>Recent predictions</h3>
                        <p>Saved in your current browser.</p>
                    </div>

                    <button
                        class="clear-history"
                        id="clearHistory"
                        type="button"
                    >
                        Clear
                    </button>

                </div>

                <div class="history-list" id="historyList">

                    <p class="history-empty">
                        Your prediction history will
                        appear here.
                    </p>

                </div>

            </section>

        </aside>

    </div>

</main>


<footer>

    NeuralCast · Powered by Artificial Neural Networks

    <br>

    Predictions are estimates generated by your trained ANN model.

</footer>


<script>

// --------------------------------------------------
// THEME MANAGEMENT
// --------------------------------------------------

const themeToggle = document.getElementById("themeToggle");

const savedTheme =
    localStorage.getItem("neuralcast-theme") || "light";

document.documentElement.setAttribute(
    "data-theme",
    savedTheme
);

function updateThemeButton() {

    const theme =
        document.documentElement.getAttribute("data-theme");

    themeToggle.textContent =
        theme === "dark"
        ? "☀ Light mode"
        : "◐ Dark mode";
}

updateThemeButton();


themeToggle.addEventListener("click", () => {

    const current =
        document.documentElement.getAttribute("data-theme");

    const next =
        current === "dark" ? "light" : "dark";

    document.documentElement.setAttribute(
        "data-theme",
        next
    );

    localStorage.setItem("neuralcast-theme", next);

    updateThemeButton();

});


// --------------------------------------------------
// SAMPLE DATA
// --------------------------------------------------

const sampleData = {{ sample_data|tojson }};

document.getElementById("sampleBtn").addEventListener(
    "click",
    () => {

        Object.entries(sampleData).forEach(([key, value]) => {

            const input = document.getElementById(key);

            if (input) {
                input.value = value;
            }

        });

    }
);


// --------------------------------------------------
// RESET INPUTS
// --------------------------------------------------

document.getElementById("resetBtn").addEventListener(
    "click",
    () => {

        document.getElementById(
            "predictionForm"
        ).reset();

    }
);


// --------------------------------------------------
// FORM LOADING
// --------------------------------------------------

document.getElementById("predictionForm").addEventListener(
    "submit",
    (event) => {

        const form = event.currentTarget;

        if (!form.reportValidity()) {
            event.preventDefault();
            return;
        }

        const button =
            document.getElementById("predictBtn");

        const buttonText =
            document.getElementById("btnText");

        button.disabled = true;

        buttonText.textContent =
            "Analyzing credit profile...";

    }
);


// --------------------------------------------------
// PREDICTION HISTORY
// --------------------------------------------------

const historyList =
    document.getElementById("historyList");

const HISTORY_KEY = "neuralcast-credit-history";

function getHistory() {

    try {

        return JSON.parse(
            localStorage.getItem(HISTORY_KEY) || "[]"
        );

    } catch {

        return [];

    }

}


function renderHistory() {

    const history = getHistory();

    historyList.replaceChildren();

    if (!history.length) {

        const empty = document.createElement("p");

        empty.className = "history-empty";

        empty.textContent =
            "No predictions saved yet.";

        historyList.appendChild(empty);

        return;
    }

    history.slice(0, 5).forEach(item => {

        const row = document.createElement("div");

        row.className = "history-item";

        const time = document.createElement("span");

        time.textContent = item.time;

        const value = document.createElement("strong");

        value.textContent =
            Number(item.value).toFixed(2);

        row.append(time, value);

        historyList.appendChild(row);

    });

}


{% if prediction is not none %}

const newPrediction = {
    value: {{ prediction|tojson }},
    time: new Date().toLocaleString()
};

let currentHistory = getHistory();

const alreadySaved =
    sessionStorage.getItem("last-prediction") ===
    String(newPrediction.value);

if (!alreadySaved) {

    currentHistory.unshift(newPrediction);

    localStorage.setItem(
        HISTORY_KEY,
        JSON.stringify(currentHistory.slice(0, 20))
    );

    sessionStorage.setItem(
        "last-prediction",
        String(newPrediction.value)
    );

}

{% endif %}


document.getElementById("clearHistory").addEventListener(
    "click",
    () => {

        localStorage.removeItem(HISTORY_KEY);

        sessionStorage.removeItem("last-prediction");

        renderHistory();

    }
);

renderHistory();

</script>

</body>
</html>
"""


# --------------------------------------------------
# HOME ROUTE
# --------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    error = None

    values = {}

    if request.method == "POST":

        try:

            if model is None:
                raise RuntimeError(
                    "ANN model is not loaded. "
                    "Check ANN_Reg.pkl."
                )

            input_values = []

            # Numerical features
            for feature in NUMERIC_FEATURES:

                raw_value = request.form.get(
                    feature, ""
                ).strip()

                values[feature] = raw_value

                if not raw_value:
                    raise ValueError(
                        f"Please enter {feature}."
                    )

                number = float(raw_value)

                if not np.isfinite(number):
                    raise ValueError(
                        f"{feature} must be a valid finite number."
                    )

                if number < 0:
                    raise ValueError(
                        f"{feature} cannot be negative."
                    )

                input_values.append(number)


            # Categorical features
            for feature, mapping in CATEGORICAL_OPTIONS.items():

                category = request.form.get(
                    feature, ""
                ).strip()

                values[feature] = category

                if category not in mapping:
                    raise ValueError(
                        f"Please select a valid {feature}."
                    )

                input_values.append(
                    mapping[category]
                )


            # Preserve exact training feature order.
            input_array = np.asarray(
                [input_values],
                dtype=np.float32
            )

            if input_array.shape != (1, 9):
                raise ValueError(
                    "Invalid input shape. Expected 9 features."
                )


            # ANN PREDICTION
            result = model.predict(
                input_array,
                verbose=0
            )

            prediction = float(
                np.asarray(result).reshape(-1)[0]
            )

            if not np.isfinite(prediction):
                raise ValueError(
                    "The model generated an invalid result."
                )

            logger.info(
                "Credit balance prediction: %s",
                prediction
            )


        except ValueError as exc:

            error = str(exc)

        except Exception:

            logger.exception(
                "ANN prediction failed."
            )

            error = (
                "Unable to generate prediction. "
                "Please verify the model and try again."
            )


    return render_template_string(
        HTML,
        prediction=prediction,
        error=error,
        values=values,
        numeric_features=NUMERIC_FEATURES,
        categorical_options=CATEGORICAL_OPTIONS,
        sample_data=SAMPLE_DATA
    )


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.route("/health", methods=["GET"])
def health():

    return jsonify({

        "status": (
            "healthy" if model is not None else "model_error"
        ),

        "model_loaded": model is not None,

        "model_type": "ANN Regression",

        "input_features": FEATURES,

        "target": "Balance"

    }), 200 if model is not None else 503


# --------------------------------------------------
# RUN FLASK APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
