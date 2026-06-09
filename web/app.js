const state = {
  summary: null,
  selectedModelId: null,
  selectedFile: null,
  previewUrl: null,
};

const classColors = {
  Blight: "#a54657",
  Common_Rust: "#b4672d",
  Gray_Leaf_Spot: "#3b6da8",
  Healthy: "#256f45",
};

const preferredRobustnessOrder = [
  "darker",
  "brighter",
  "very_dark",
  "very_bright",
  "contrast_plus",
  "contrast_minus",
  "zoom_in",
  "zoom_out",
  "rotate_minus_15",
  "rotate_plus_15",
  "rotate_minus_30",
  "rotate_plus_30",
  "rotate_90",
  "rotate_180",
  "rotate_270",
  "flip_lr",
  "field_soil",
  "field_green",
  "field_mixed",
];

const elements = {
  artifactStatus: document.querySelector("#artifactStatus"),
  refreshButton: document.querySelector("#refreshButton"),
  modelTabs: document.querySelector("#modelTabs"),
  runCommand: document.querySelector("#runCommand"),
  selectedModelTitle: document.querySelector("#selectedModelTitle"),
  metricGrid: document.querySelector("#metricGrid"),
  classBalance: document.querySelector("#classBalance"),
  hybridSummary: document.querySelector("#hybridSummary"),
  imageInput: document.querySelector("#imageInput"),
  dropzone: document.querySelector("#dropzone"),
  dropzoneTitle: document.querySelector("#dropzoneTitle"),
  dropzoneMeta: document.querySelector("#dropzoneMeta"),
  previewFrame: document.querySelector("#previewFrame"),
  predictButton: document.querySelector("#predictButton"),
  predictionResult: document.querySelector("#predictionResult"),
  robustnessRows: document.querySelector("#robustnessRows"),
  fieldComparison: document.querySelector("#fieldComparison"),
  matrixTitle: document.querySelector("#matrixTitle"),
  matrixView: document.querySelector("#matrixView"),
  augmentationDemo: document.querySelector("#augmentationDemo"),
};

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function formatPercent(value, digits = 1) {
  if (typeof value !== "number" || Number.isNaN(value)) {
    return "n/a";
  }
  return `${(value * 100).toFixed(digits)}%`;
}

function formatInteger(value) {
  if (typeof value !== "number" || Number.isNaN(value)) {
    return "n/a";
  }
  return new Intl.NumberFormat().format(value);
}

function displayLabel(value) {
  return String(value ?? "").replaceAll("_", " ");
}

function clampPercent(value) {
  return Math.max(0, Math.min(100, value * 100));
}

function getSelectedModel() {
  return state.summary?.models?.find((model) => model.id === state.selectedModelId) ?? null;
}

function getRadioValue(name) {
  return document.querySelector(`input[name="${name}"]:checked`)?.value ?? "";
}

function recallFromMatrix(metrics, className) {
  const row = metrics?.confusion_matrix?.[className];
  if (!row) {
    return null;
  }
  const total = Object.values(row).reduce((sum, value) => sum + Number(value || 0), 0);
  return total > 0 ? Number(row[className] || 0) / total : null;
}

function fieldStressAverage(metrics) {
  const entries = Object.entries(metrics?.robustness ?? {}).filter(([key]) =>
    key.startsWith("field_"),
  );
  if (!entries.length) {
    return null;
  }
  return entries.reduce((sum, [, value]) => sum + Number(value.accuracy || 0), 0) / entries.length;
}

async function loadSummary() {
  elements.metricGrid.innerHTML = loadingMessage("Loading model outputs");
  const response = await fetch("/api/summary", { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`Could not load summary: ${response.status}`);
  }
  state.summary = await response.json();
  if (!state.selectedModelId || !state.summary.models.some((model) => model.id === state.selectedModelId)) {
    state.selectedModelId = state.summary.models[0]?.id ?? null;
  }
  renderAll();
}

function renderAll() {
  renderArtifactStatus();
  renderRunCommand();
  renderModelTabs();
  renderOverview();
  renderPredictionStatus();
  renderRobustness();
  renderOutputs();
}

function renderArtifactStatus() {
  const exists = Boolean(state.summary?.modelArtifact?.exists);
  elements.artifactStatus.innerHTML = `
    <p><span class="status-dot ${exists ? "ready" : ""}"></span><strong>${exists ? "Prediction ready" : "Prediction offline"}</strong></p>
    <span>${exists ? "Saved model artifact found." : "Train a model artifact to enable uploads."}</span>
  `;
}

function renderRunCommand() {
  if (!state.summary) {
    elements.runCommand.textContent = "";
    elements.runCommand.removeAttribute("title");
    return;
  }
  const commandText = state.summary.modelArtifact.exists
    ? state.summary.modelArtifact.path
    : state.summary.trainCommand;
  elements.runCommand.textContent = commandText;
  elements.runCommand.title = commandText;
}

function renderModelTabs() {
  const models = state.summary?.models ?? [];
  if (!models.length) {
    elements.modelTabs.innerHTML = `<span>No model metrics</span>`;
    return;
  }

  elements.modelTabs.innerHTML = models
    .map(
      (model) => `
        <button type="button" class="${model.id === state.selectedModelId ? "active" : ""}" data-model-id="${escapeHtml(model.id)}">
          ${escapeHtml(model.name)}
        </button>
      `,
    )
    .join("");

  elements.modelTabs.querySelectorAll("button").forEach((button) => {
    button.addEventListener("click", () => {
      state.selectedModelId = button.dataset.modelId;
      renderAll();
    });
  });
}

function renderOverview() {
  const model = getSelectedModel();
  if (!model?.metrics) {
    elements.selectedModelTitle.textContent = "Model overview";
    elements.metricGrid.innerHTML = message("No metrics found", "Run training to generate model output JSON.");
    elements.classBalance.innerHTML = "";
    elements.hybridSummary.innerHTML = "";
    return;
  }

  const metrics = model.metrics;
  const grayRecall = recallFromMatrix(metrics, "Gray_Leaf_Spot");
  const fieldAverage = fieldStressAverage(metrics);
  elements.selectedModelTitle.textContent = model.name;
  elements.metricGrid.innerHTML = [
    metricCard("Test accuracy", formatPercent(metrics.test_accuracy), "Final holdout score"),
    metricCard("Validation", formatPercent(metrics.validation_accuracy), "Tuning split score"),
    metricCard("Gray Leaf recall", formatPercent(grayRecall), "Hardest class recovery"),
    metricCard("Field stress", formatPercent(fieldAverage), "Average field backgrounds"),
  ].join("");

  renderClassBalance(metrics);
  renderHybridSummary(metrics);
}

function metricCard(label, value, hint) {
  return `
    <article class="metric-card">
      <div>
        <p class="section-kicker">${escapeHtml(label)}</p>
        <strong>${escapeHtml(value)}</strong>
        <span>${escapeHtml(hint)}</span>
      </div>
      <div class="metric-accent"></div>
    </article>
  `;
}

function renderClassBalance(metrics) {
  const counts = metrics.class_counts ?? {};
  const total = Object.values(counts).reduce((sum, value) => sum + Number(value || 0), 0);
  const max = Math.max(...Object.values(counts).map(Number), 1);

  elements.classBalance.innerHTML = Object.entries(counts)
    .map(([className, count]) => {
      const color = classColors[className] ?? "#256f45";
      return `
        <div class="bar-row">
          <div class="bar-label">
            <span>${escapeHtml(displayLabel(className))}</span>
            <span>${formatInteger(Number(count))} / ${formatPercent(Number(count) / total, 1)}</span>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="--value: ${(Number(count) / max) * 100}%; --bar: ${color};"></div>
          </div>
        </div>
      `;
    })
    .join("");
}

function renderHybridSummary(metrics) {
  const hybrid = metrics.hybrid;
  if (!hybrid) {
    elements.hybridSummary.innerHTML = message(
      "Standard classifier",
      `${displayLabel(metrics.model)} does not use the Blight / Gray Leaf Spot specialist.`,
    );
    return;
  }

  const specialist = hybrid.specialist_classes?.map(displayLabel).join(" vs ") ?? "n/a";
  elements.hybridSummary.innerHTML = `
    <div class="hybrid-pill">
      <p class="section-kicker">Specialist</p>
      <strong>${escapeHtml(specialist)}</strong>
    </div>
    <div class="hybrid-pill">
      <p class="section-kicker">Threshold</p>
      <strong>${Number(hybrid.threshold).toFixed(2)}</strong>
    </div>
    <div class="hybrid-pill">
      <p class="section-kicker">Macro F1</p>
      <strong>${formatPercent(hybrid.validation_tuning?.validation_macro_f1)}</strong>
    </div>
  `;
}

function renderPredictionStatus() {
  if (state.selectedFile) {
    return;
  }
  elements.predictionResult.innerHTML = `
    <div class="empty-state">
      <p class="section-kicker">Prediction</p>
      <h3>Awaiting image</h3>
    </div>
  `;
}

function renderRobustness() {
  const model = getSelectedModel();
  const robustness = model?.metrics?.robustness ?? {};
  const orderedEntries = Object.entries(robustness).sort(
    ([left], [right]) =>
      preferredRobustnessOrder.indexOf(left) - preferredRobustnessOrder.indexOf(right),
  );

  if (!orderedEntries.length) {
    elements.robustnessRows.innerHTML = message("No robustness output", "Run training to save stress-test metrics.");
  } else {
    elements.robustnessRows.innerHTML = orderedEntries
      .map(([name, value]) => {
        const grayRecall = value.class_recall?.Gray_Leaf_Spot;
        return `
          <div class="robustness-row">
            <span class="robustness-name">${escapeHtml(displayLabel(name))}</span>
            <div class="bar-track">
              <div class="bar-fill" style="--value: ${clampPercent(Number(value.accuracy || 0))}%; --bar: ${name.startsWith("field_") ? "var(--amber)" : "var(--cyan)"};"></div>
            </div>
            <span class="robustness-score">${formatPercent(value.accuracy)} / ${formatPercent(grayRecall)}</span>
          </div>
        `;
      })
      .join("");
  }

  renderFieldComparison();
}

function renderFieldComparison() {
  const clean = state.summary?.models?.find((model) => model.id === "hybrid");
  const field = state.summary?.models?.find((model) => model.id === "field_hybrid");
  const transforms = ["field_soil", "field_green", "field_mixed"];

  if (!clean?.metrics?.robustness || !field?.metrics?.robustness) {
    const model = getSelectedModel();
    const selectedEntries = transforms
      .map((name) => [name, model?.metrics?.robustness?.[name]])
      .filter(([, value]) => value);
    elements.fieldComparison.innerHTML = selectedEntries.length
      ? selectedEntries
          .map(([name, value]) => comparisonItem(name, value.accuracy, null))
          .join("")
      : message("No field comparison", "Field stress metrics were not found.");
    return;
  }

  elements.fieldComparison.innerHTML = transforms
    .map((name) => {
      const cleanAccuracy = clean.metrics.robustness[name]?.accuracy;
      const fieldAccuracy = field.metrics.robustness[name]?.accuracy;
      return comparisonItem(name, fieldAccuracy, fieldAccuracy - cleanAccuracy, cleanAccuracy);
    })
    .join("");
}

function comparisonItem(name, value, delta, baseline) {
  const deltaClass = delta >= 0 ? "good" : "bad";
  const deltaText = typeof delta === "number" ? `${delta >= 0 ? "+" : ""}${formatPercent(delta)}` : "";
  const baselineText = typeof baseline === "number" ? `Clean ${formatPercent(baseline)}` : "";
  return `
    <div class="comparison-item">
      <header>
        <strong>${escapeHtml(displayLabel(name))}</strong>
        <span class="delta ${deltaClass}">${escapeHtml(deltaText)}</span>
      </header>
      <div class="bar-row">
        <div class="bar-label">
          <span>Field model ${formatPercent(value)}</span>
          <span>${escapeHtml(baselineText)}</span>
        </div>
        <div class="bar-track">
          <div class="bar-fill" style="--value: ${clampPercent(Number(value || 0))}%; --bar: var(--amber);"></div>
        </div>
      </div>
    </div>
  `;
}

function renderOutputs() {
  const model = getSelectedModel();
  elements.matrixTitle.textContent = model?.name ? `${model.name} test predictions` : "Test predictions";
  renderMatrix(model);
  renderAugmentationDemo();
}

function renderMatrix(model) {
  const matrix = model?.metrics?.confusion_matrix;
  const image = model?.assets?.confusionMatrix;
  if (!matrix) {
    elements.matrixView.innerHTML = message("No confusion matrix", "Model output JSON does not include matrix data.");
    return;
  }

  const classes = model.metrics.class_names ?? Object.keys(matrix);
  const headerCells = classes.map((className) => `<th>${escapeHtml(displayLabel(className))}</th>`).join("");
  const rows = classes
    .map((actual) => {
      const cells = classes
        .map((predicted) => `<td>${Number(matrix[actual]?.[predicted] ?? 0)}</td>`)
        .join("");
      return `<tr><th>${escapeHtml(displayLabel(actual))}</th>${cells}</tr>`;
    })
    .join("");

  elements.matrixView.innerHTML = `
    ${image ? `<img class="matrix-image" src="${escapeHtml(image)}" alt="${escapeHtml(model.name)} confusion matrix" />` : ""}
    <div class="matrix-table-wrap">
      <table class="mini-table matrix-table">
        <thead><tr><th>Actual / Predicted</th>${headerCells}</tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
  `;
}

function renderAugmentationDemo() {
  const image = state.summary?.assets?.backgroundDemo;
  elements.augmentationDemo.innerHTML = image
    ? `<img class="demo-image" src="${escapeHtml(image)}" alt="Synthetic field background augmentation examples" />`
    : message("No demo image", "background_augmentation_demo.png was not found.");
}

function setSelectedFile(file) {
  if (!file) {
    return;
  }

  if (state.previewUrl) {
    URL.revokeObjectURL(state.previewUrl);
  }
  state.selectedFile = file;
  state.previewUrl = URL.createObjectURL(file);
  elements.dropzoneTitle.textContent = file.name;
  elements.dropzoneMeta.textContent = `${(file.size / 1024 / 1024).toFixed(2)} MB`;
  elements.previewFrame.innerHTML = `<img src="${state.previewUrl}" alt="Selected leaf image preview" />`;
  elements.predictionResult.innerHTML = `
    <div class="empty-state">
      <p class="section-kicker">Prediction</p>
      <h3>Ready to run</h3>
    </div>
  `;
}

async function runPrediction() {
  if (!state.selectedFile) {
    elements.predictionResult.innerHTML = message("No image selected", "Choose a leaf image before running prediction.");
    return;
  }

  if (!state.summary?.modelArtifact?.exists) {
    elements.predictionResult.innerHTML = missingModelMessage();
    return;
  }

  const params = new URLSearchParams({
    filename: state.selectedFile.name,
    orientation: getRadioValue("orientation"),
    leafPreprocess: getRadioValue("leafPreprocess"),
  });

  elements.predictButton.disabled = true;
  elements.predictButton.innerHTML = `
    <svg viewBox="0 0 24 24" focusable="false"><path d="M12 2v4" /><path d="M12 18v4" /><path d="m4.93 4.93 2.83 2.83" /><path d="m16.24 16.24 2.83 2.83" /><path d="M2 12h4" /><path d="M18 12h4" /><path d="m4.93 19.07 2.83-2.83" /><path d="m16.24 7.76 2.83-2.83" /></svg>
    Running
  `;
  elements.predictionResult.innerHTML = loadingMessage("Extracting image features");

  try {
    const response = await fetch(`/api/predict?${params.toString()}`, {
      method: "POST",
      headers: {
        "Content-Type": state.selectedFile.type || "application/octet-stream",
      },
      body: state.selectedFile,
    });
    const payload = await response.json();
    if (!response.ok) {
      elements.predictionResult.innerHTML = payload.missingModel
        ? missingModelMessage(payload.trainCommand)
        : message("Prediction failed", payload.error || "The model endpoint returned an error.");
      return;
    }
    renderPredictionResult(payload.prediction);
  } catch (error) {
    elements.predictionResult.innerHTML = message("Prediction failed", error.message);
  } finally {
    elements.predictButton.disabled = false;
    elements.predictButton.innerHTML = `
      <svg viewBox="0 0 24 24" focusable="false"><path d="m8 5 11 7-11 7V5Z" /></svg>
      Run prediction
    `;
  }
}

function renderPredictionResult(prediction) {
  const votes = Object.entries(prediction.votes ?? {});
  const rows = prediction.per_transform ?? [];
  elements.predictionResult.innerHTML = `
    <p class="section-kicker">Prediction</p>
    <div class="prediction-label">${escapeHtml(displayLabel(prediction.prediction))}</div>
    <div class="vote-grid">
      <div class="vote-chip">
        <span>Vote confidence</span>
        <strong>${formatPercent(prediction.vote_confidence)}</strong>
      </div>
      <div class="vote-chip">
        <span>Strategy</span>
        <strong>${escapeHtml(displayLabel(prediction.orientation_strategy))}</strong>
      </div>
      ${votes
        .map(
          ([label, count]) => `
            <div class="vote-chip">
              <span>${escapeHtml(displayLabel(label))}</span>
              <strong>${Number(count)}</strong>
            </div>
          `,
        )
        .join("")}
    </div>
    <table class="mini-table">
      <thead><tr><th>Transform</th><th>Prediction</th></tr></thead>
      <tbody>
        ${rows
          .map(
            (row) => `
              <tr>
                <td>${escapeHtml(displayLabel(row.transform))}</td>
                <td>${escapeHtml(displayLabel(row.prediction))}</td>
              </tr>
            `,
          )
          .join("")}
      </tbody>
    </table>
  `;
}

function missingModelMessage(command = state.summary?.trainCommand) {
  return `
    <div class="message">
      <strong>Prediction model missing</strong>
      <p>The dashboard is reading saved metrics, but live uploads need a local trained model artifact.</p>
      <code>${escapeHtml(command ?? "")}</code>
    </div>
  `;
}

function message(title, body) {
  return `
    <div class="message">
      <strong>${escapeHtml(title)}</strong>
      <p>${escapeHtml(body)}</p>
    </div>
  `;
}

function loadingMessage(title) {
  return `
    <div class="message">
      <strong>${escapeHtml(title)}</strong>
      <p>Working...</p>
    </div>
  `;
}

elements.refreshButton.addEventListener("click", () => {
  loadSummary().catch((error) => {
    elements.metricGrid.innerHTML = message("Could not refresh", error.message);
  });
});

elements.imageInput.addEventListener("change", (event) => {
  setSelectedFile(event.target.files?.[0]);
});

["dragenter", "dragover"].forEach((eventName) => {
  elements.dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    elements.dropzone.classList.add("dragging");
  });
});

["dragleave", "drop"].forEach((eventName) => {
  elements.dropzone.addEventListener(eventName, (event) => {
    event.preventDefault();
    elements.dropzone.classList.remove("dragging");
  });
});

elements.dropzone.addEventListener("drop", (event) => {
  setSelectedFile(event.dataTransfer?.files?.[0]);
});

elements.predictButton.addEventListener("click", () => {
  runPrediction();
});

loadSummary().catch((error) => {
  elements.metricGrid.innerHTML = message("Could not load dashboard", error.message);
});
