import os
import pickle
import logging

import numpy as np
from flask import Flask, request, render_template_string

# Set backend before loading Keras
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "ann-reg-secret-key")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "ANN_Reg.pkl")

# Replace these labels with your actual 9 dataset columns.
FEATURES = [
    "Feature 1",
    "Feature 2",
    "Feature 3",
    "Feature 4",
    "Feature 5",
    "Feature 6",
    "Feature 7",
    "Feature 8",
    "Feature 9"
]

# --------------------------------------------------
# LOAD ANN MODEL
# --------------------------------------------------

model = None

try:
    with open(MODEL_PATH, "rb") as file:
        # Only load pickle files from a trusted source.
        model = pickle.load(file)

    logger.info("ANN model loaded successfully.")

except Exception as error:
    logger.exception("Model loading failed: %s", error)


# --------------------------------------------------
# HTML + CSS + JAVASCRIPT
# --------------------------------------------------

HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>NeuralCast | ANN Predictor</title>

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
    --shadow: 0 12px 40px rgba(47, 43, 58, 0.055);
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

button, input {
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
    padding: 22px 0;
    border-bottom: 1px solid var(--border);
}

.nav {
    display: flex;
    align-items: center;
    justify-content: space-between;
}

.brand {
    display: flex;
    gap: 12px;
    align-items: center;
}

.logo {
    height: 42px;
    width: 42px;
    display: grid;
    place-items: center;
    border-radius: 14px;
    background: var(--accent-soft);
    color: var(--accent);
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
    font-size: 13px;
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
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1px;
    margin-bottom: 16px;
}

.hero h1 {
    font-family: Manrope, sans-serif;
    font-size: clamp(30px, 5vw, 43px);
    line-height: 1.2;
    letter-spacing: -1.6px;
    margin-bottom: 12px;
}

.hero h1 span {
    color: var(--accent);
}

.hero p {
    color: var(--muted);
    font-size: 14px;
    max-width: 590px;
    line-height: 1.8;
}

/* MODEL STATUS */

.status-row {
    display: flex;
    align-items: center;
    gap: 9px;
    margin-top: 21px;
    color: var(--muted);
    font-size: 12px;
}

.status-dot {
    height: 8px;
    width: 8px;
    border-radius: 50%;
    background: var(--green);
    box-shadow: 0 0 0 4px color-mix(in srgb, var(--green) 15%, transparent);
}

/* LAYOUT */

.layout {
    display: grid;
    grid-template-columns: 1.4fr .85fr;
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
    gap: 10px;
    margin-bottom: 23px;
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
    font-size: 11px;
    font-weight: 800;
}

/* INPUTS */

.input-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 19px;
}

.field label {
    display: block;
    font-size: 12px;
    font-weight: 700;
    margin-bottom: 8px;
}

.field input {
    width: 100%;
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 13px 12px;
    outline: none;
    font-size: 14px;
    transition: border .2s, box-shadow .2s;
}

.field input:focus {
    border-color: var(--accent);
    box-shadow: 0 0 0 3px var(--accent-soft);
}

.field input::placeholder {
    color: var(--muted);
}

.helper {
    color: var(--muted);
    font-size: 10px;
    margin-top: 6px;
}

.actions {
    display: flex;
    flex-wrap: wrap;
    gap: 11px;
    margin-top: 27px;
}

.primary-btn {
    background: var(--accent);
    color: white;
    border: none;
    border-radius: 11px;
    padding: 13px 22px;
    font-size: 13px;
    font-weight: 800;
    flex: 1;
    transition: .2s;
}

.primary-btn:hover {
    background: var(--accent-hover);
    transform: translateY(-1px);
}

.primary-btn:disabled {
    opacity: .6;
    cursor: wait;
    transform: none;
}

.secondary-btn {
    background: var(--surface2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 11px;
    padding: 13px 17px;
    font-size: 12px;
    font-weight: 700;
}

/* RESULT */

.result-card {
    position: relative;
    overflow: hidden;
    background: var(--accent-soft);
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 22px;
}

.result-label {
    font-size: 11px;
    font-weight: 800;
    color: var(--muted);
    letter-spacing: 1px;
    text-transform: uppercase;
}

.result-icon {
    width: 42px;
    height: 42px;
    display: grid;
    place-items: center;
    background: var(--surface);
    border-radius: 13px;
    margin-bottom: 19px;
    font-size: 20px;
}

.result-value {
    font-family: Manrope, sans-serif;
    font-size: clamp(27px, 4vw, 36px);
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
    margin-top: 15px;
}

/* SIDE DETAILS */

.side-section {
    margin-top: 22px;
}

.side-section h4 {
    font-size: 13px;
    margin-bottom: 13px;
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

.history-list {
    margin-top: 12px;
}

.history-item {
    display: flex;
    justify-content: space-between;
    gap: 10px;
    align-items: center;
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
    border: 0;
    background: none;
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

    .primary-btn {
        flex: auto;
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
                <small>Intelligent prediction studio</small>
            </div>
        </div>

        <button class="theme-btn" id="themeToggle">
            ◐ Dark mode
        </button>
    </div>
</header>

<main class="container">

    <section class="hero">
        <div class="eyebrow">ARTIFICIAL NEURAL NETWORK</div>

        <h1>Turn your data into<br>
            <span>meaningful predictions.</span>
        </h1>

        <p>
            Enter your model inputs and let the trained neural network
            generate an intelligent numerical prediction.
            Simple inputs, meaningful insights.
        </p>

        <div class="status-row">
            <span class="status-dot"></span>
            ANN Regression Model
            <span>•</span>
            9 Input Parameters
        </div>
    </section>

    <div class="layout">

        <!-- INPUT CARD -->

        <section class="card">
            <div class="card-header">
                <div>
                    <h3>Prediction inputs</h3>
                    <p>Enter all nine numerical parameters.</p>
                </div>

                <span class="counter">09 FEATURES</span>
            </div>

            <form method="POST" id="predictionForm">

                <div class="input-grid">

                    {% for feature in features %}
                    <div class="field">
                        <label for="feature{{ loop.index }}">
                            {{ loop.index }}. {{ feature }}
                        </label>

                        <input
                            type="number"
                            step="any"
                            name="feature{{ loop.index }}"
                            id="feature{{ loop.index }}"
                            placeholder="Enter {{ feature }}"
                            value="{{ values[loop.index0] }}"
                            required
                        >

                        <div class="helper">Numerical value required</div>
                    </div>
                    {% endfor %}

                </div>

                <div class="actions">
                    <button class="primary-btn" type="submit" id="predictBtn">
                        <span id="btnText">Generate prediction →</span>
                    </button>

                    <button class="secondary-btn" type="button" id="resetBtn">
                        Reset inputs
                    </button>
                </div>

            </form>

            {% if error %}
            <div class="error-box">{{ error }}</div>
            {% endif %}
        </section>

        <!-- RESULT CARD -->

        <aside>

            <section class="card">
                <div class="card-header">
                    <div>
                        <h3>Prediction insight</h3>
                        <p>Your model's latest output.</p>
                    </div>
                </div>

                <div class="result-card">

                    <div class="result-icon">✦</div>

                    <div class="result-label">Predicted value</div>

                    {% if prediction is not none %}

                    <div class="result-value">
                        {{ "%.4f"|format(prediction) }}
                    </div>

                    <p class="result-description">
                        Based on the values you entered, your
                        neural network estimates an output of
                        <strong>{{ "%.4f"|format(prediction) }}</strong>.
                        This is the model's predicted numerical result.
                    </p>

                    {% else %}

                    <div class="empty-result">
                        Your prediction will appear here after you
                        submit all nine input parameters.

                        <br><br>
                        Ready when you are.
                    </div>

                    {% endif %}

                </div>

                <div class="side-section">
                    <h4>Model information</h4>

                    <div class="info-item">
                        <span>Model type</span>
                        <span>ANN Regression</span>
                    </div>

                    <div class="info-item">
                        <span>Input features</span>
                        <span>9</span>
                    </div>

                    <div class="info-item">
                        <span>Output neurons</span>
                        <span>1</span>
                    </div>

                    <div class="info-item">
                        <span>Output activation</span>
                        <span>Linear</span>
                    </div>
                </div>
            </section>

            <!-- HISTORY -->

            <section class="card side-section">
                <div class="card-header">
                    <div>
                        <h3>Recent predictions</h3>
                        <p>History from this browser session.</p>
                    </div>

                    <button class="clear-history" id="clearHistory">
                        Clear
                    </button>
                </div>

                <div class="history-list" id="historyList">
                    <p class="history-empty">
                        Your prediction history will appear here.
                    </p>
                </div>
            </section>

        </aside>

    </div>

</main>

<footer>
    NeuralCast · Powered by Artificial Neural Networks
    <br><br>
    Predictions are estimates generated by a trained ML model.
</footer>

<script>

// ---------------- THEME ----------------

const themeToggle = document.getElementById("themeToggle");

const savedTheme = localStorage.getItem("neuralcast-theme")
    || "light";

document.documentElement.setAttribute("data-theme", savedTheme);

function updateThemeButton() {
    const theme = document.documentElement.getAttribute("data-theme");

    themeToggle.textContent =
        theme === "dark" ? "☀ Light mode" : "◐ Dark mode";
}

updateThemeButton();

themeToggle.addEventListener("click", () => {

    const current =
        document.documentElement.getAttribute("data-theme");

    const next = current === "dark" ? "light" : "dark";

    document.documentElement.setAttribute("data-theme", next);

    localStorage.setItem("neuralcast-theme", next);

    updateThemeButton();
});


// ---------------- RESET INPUTS ----------------

document.getElementById("resetBtn").addEventListener("click", () => {

    document.querySelectorAll(".field input").forEach(input => {
        input.value = "";
    });

});


// ---------------- LOADING STATE ----------------

const form = document.getElementById("predictionForm");

form.addEventListener("submit", () => {

    const button = document.getElementById("predictBtn");
    const buttonText = document.getElementById("btnText");

    if (!form.reportValidity()) {
        return;
    }

    button.disabled = true;
    buttonText.textContent = "Analyzing your data...";

});


// ---------------- PREDICTION HISTORY ----------------

const historyList = document.getElementById("historyList");

let history = [];

{% if prediction is not none %}
history.unshift({
    value: {{ prediction|tojson }},
    time: new Date().toLocaleTimeString()
});
{% endif %}

function renderHistory() {

    if (!history.length) {
        historyList.innerHTML =
            '<p class="history-empty">No predictions in this session yet.</p>';
        return;
    }

    historyList.innerHTML = history.slice(0, 5).map(item => `
        <div class="history-item">
            <span>${item.time}</span>
            <strong>${Number(item.value).toFixed(4)}</strong>
        </div>
    `).join("");

}

renderHistory();

document.getElementById("clearHistory").addEventListener("click", () => {
    history = [];
    renderHistory();
});

</script>

</body>
</html>
"""


# --------------------------------------------------
# FLASK ROUTES
# --------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def home():

    prediction = None
    error = None

    values = [""] * len(FEATURES)

    if request.method == "POST":

        try:

            if model is None:
                raise RuntimeError(
                    "Model could not be loaded. Please check ANN_Reg.pkl."
                )

            # Read the 9 input values
            input_values = []

            for i in range(1, 10):

                field_value = request.form.get(
                    f"feature{i}", ""
                ).strip()

                values[i - 1] = field_value

                if not field_value:
                    raise ValueError(
                        f"Please enter {FEATURES[i - 1]}."
                    )

                number = float(field_value)

                if not np.isfinite(number):
                    raise ValueError(
                        f"{FEATURES[i - 1]} must be a finite number."
                    )

                input_values.append(number)

            # ANN expects 9 input features
            input_array = np.array(
                [input_values],
                dtype=np.float32
            )

            # Generate prediction
            result = model.predict(
                input_array,
                verbose=0
            )

            prediction = float(np.asarray(result).reshape(-1)[0])

            if not np.isfinite(prediction):
                raise ValueError(
                    "The model returned an invalid prediction."
                )

            logger.info("Prediction generated: %s", prediction)

        except ValueError as error_message:

            error = str(error_message)

        except Exception:

            logger.exception("Prediction error")

            error = (
                "Unable to generate prediction. "
                "Please check the model and input configuration."
            )

    return render_template_string(
        HTML,
        features=FEATURES,
        values=values,
        prediction=prediction,
        error=error
    )


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.route("/health")
def health():

    return {
        "status": "healthy" if model is not None else "model_error",
        "model_loaded": model is not None,
        "model_type": "ANN Regression",
        "input_features": len(FEATURES)
    }, 200 if model is not None else 503


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
