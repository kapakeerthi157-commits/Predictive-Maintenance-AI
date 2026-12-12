
"use strict";

// Existing API endpoints — keep these paths unchanged.
const API = {
  health: "/health",
  modelInfo: "/api/model-info",
  predict: "/api/predict"
};

const $ = (id) => document.getElementById(id);

const form = $("prediction-form");
const message = $("message");
const button = $("submit-button");
const emptyState = $("empty-state");
const resultBox = $("result");
const errorBox = $("error-box");

function formatNumber(value) {
  if (value === null || value === undefined || value === "") return "—";
  const number = Number(value);
  return Number.isFinite(number) ? number.toLocaleString("en-IN") : "—";
}

function formatPercent(value) {
  if (value === null || value === undefined || value === "") return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return `${(number * 100).toFixed(2)}%`;
}

function setText(id, value) {
  const element = $(id);
  if (element) element.textContent = value;
}

async function getJson(url) {
  const response = await fetch(url, {
    headers: { "Accept": "application/json" }
  });

  let data;
  try {
    data = await response.json();
  } catch {
    throw new Error(`The server returned an invalid response for ${url}.`);
  }

  if (!response.ok) {
    throw new Error(data.detail || `Request failed (${response.status}).`);
  }

  return data;
}

// Navigation between the three frontend sections.
function setupNavigation() {
  const pageNames = {
    overview: "Overview",
    prediction: "New prediction",
    model: "Model information"
  };

  document.querySelectorAll("[data-page]").forEach((control) => {
    control.addEventListener("click", (event) => {
      event.preventDefault();

      const pageName = control.dataset.page;
      if (!pageNames[pageName]) return;

      document.querySelectorAll(".page").forEach((page) => {
        page.classList.toggle("active", page.id === `page-${pageName}`);
      });

      document.querySelectorAll(".nav-link").forEach((link) => {
        link.classList.toggle("active", link.dataset.page === pageName);
      });

      setText("page-heading", pageNames[pageName]);
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
  });
}

// Fetch backend health without changing its existing response contract.
async function checkStatus() {
  try {
    const data = await getJson(API.health);
    const trained = Boolean(data.model_trained ?? data.trained);

    const statusText = trained ? "Trained and ready" : "Model not trained";

    setText("message", `Model status: ${statusText}.`);
    setText("sidebar-status", statusText);
    setText("top-status", trained ? "API connected" : "Model unavailable");

    const dots = document.querySelectorAll(".connection-dot");
    dots.forEach((dot) => {
      dot.style.background = trained ? "#32a477" : "#e2a34b";
    });
  } catch (error) {
    setText("message", "Could not reach the API. Check that the backend is running.");
    setText("sidebar-status", "API unavailable");
    setText("top-status", "API unavailable");

    document.querySelectorAll(".connection-dot").forEach((dot) => {
      dot.style.background = "#d65353";
    });

    console.error("Health check failed:", error);
  }
}

// Fetch real model metadata from the existing backend.
async function loadModelInfo() {
  try {
    const data = await getJson(API.modelInfo);

    const accuracy = data.accuracy;
    const precision = data.precision_failure;
    const recall = data.recall_failure;
    const f1 = data.f1_failure;
    const f2 = data.f2_failure;
    const auc = data.roc_auc;
    const threshold = data.threshold ?? data.classification_threshold;

    // Overview cards
    setText("stat-rows", formatNumber(data.rows_used));
    setText("stat-accuracy", formatPercent(accuracy));
    setText("stat-recall", formatPercent(recall));
    setText("stat-auc", formatPercent(auc));

    // Detailed model information
    setText("model-accuracy", formatPercent(accuracy));
    setText("model-precision", formatPercent(precision));
    setText("model-recall", formatPercent(recall));
    setText("model-f1", formatPercent(f1));
    setText("model-f2", formatPercent(f2));
    setText("model-auc", formatPercent(auc));
    setText("model-threshold", formatPercent(threshold));

    setText("model-train-rows", formatNumber(data.train_rows));
    setText("model-validation-rows", formatNumber(data.validation_rows));
    setText("model-test-rows", formatNumber(data.test_rows));

    const trained = Boolean(data.trained);
    setText(
      "model-data-status",
      trained
        ? "Model metadata loaded successfully from the backend API."
        : "The API responded, but its metadata does not confirm a trained model."
    );
  } catch (error) {
    setText("model-data-status", "Could not load model information. Check the backend connection.");
    console.error("Model information request failed:", error);
  }
}

// Collect the same six fields expected by the existing FastAPI model.
function collectSensorReadings() {
  return {
    machine_type: $("machine_type").value,
    air_temperature: Number($("air_temperature").value),
    process_temperature: Number($("process_temperature").value),
    rotational_speed: Number($("rotational_speed").value),
    torque: Number($("torque").value),
    tool_wear: Number($("tool_wear").value)
  };
}

// Display the API prediction without changing its classification logic.
function displayPrediction(data) {
  const probability = Number(data.failure_probability);

  if (!Number.isFinite(probability)) {
    throw new Error("The API returned an invalid failure probability.");
  }

  const percent = Math.max(0, Math.min(100, probability * 100));
  const risk = String(data.risk_level || "LOW").toUpperCase();

  setText("risk-pill", `${risk} RISK`);
  $("risk-pill").className = `risk-pill ${risk.toLowerCase()}`;

  setText("probability", `${percent.toFixed(1)}%`);
  $("meter-fill").style.width = `${percent}%`;

  setText("prediction-text", data.model_prediction || "Prediction unavailable");
  setText("recommendation-text", data.recommendation || "No recommendation supplied.");
  setText("notice", data.notice || "");

  emptyState.hidden = true;
  errorBox.hidden = true;
  resultBox.hidden = false;
}

// Submit the prediction to the original FastAPI endpoint.
async function handlePrediction(event) {
  event.preventDefault();

  if (!form.reportValidity()) return;

  errorBox.hidden = true;
  resultBox.hidden = true;
  emptyState.hidden = true;

  button.disabled = true;
  button.textContent = "Analysing machine…";
  message.textContent = "Sending sensor readings to the model…";

  try {
    const payload = collectSensorReadings();

    const response = await fetch(API.predict, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "Accept": "application/json"
      },
      body: JSON.stringify(payload)
    });

    let data;
    try {
      data = await response.json();
    } catch {
      throw new Error("The server returned an invalid prediction response.");
    }

    if (!response.ok) {
      const detail = data.detail;
      throw new Error(
        typeof detail === "string"
          ? detail
          : "Prediction request failed. Please check the sensor values."
      );
    }

    displayPrediction(data);
    message.textContent = "Prediction completed successfully.";
  } catch (error) {
    errorBox.textContent = error.message || "An unexpected error occurred.";
    errorBox.hidden = false;
    resultBox.hidden = true;
    message.textContent = "Prediction could not be completed.";
    console.error("Prediction error:", error);
  } finally {
    button.disabled = false;
    button.innerHTML = 'Analyse machine <span>→</span>';
  }
}

// Start the interface.
setupNavigation();
checkStatus();
loadModelInfo();

if (form) {
  form.addEventListener("submit", handlePrediction);
}
