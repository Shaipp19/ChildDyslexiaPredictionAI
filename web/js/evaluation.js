const splitStatus = document.querySelector("#split-status");
const splitSummary = document.querySelector("#split-summary");
const createSplitsButton = document.querySelector("#create-splits");
const evaluationSplit = document.querySelector("#evaluation-split");
const generateReportButton = document.querySelector("#generate-report");
const reportProgress = document.querySelector("#report-progress");
const reportStatus = document.querySelector("#report-status");
const evaluationResults = document.querySelector("#evaluation-results");
const reportMetadata = document.querySelector("#report-metadata");
const metricCards = document.querySelector("#metric-cards");
const reportJsonLink = document.querySelector("#report-json");
const reportCsvLink = document.querySelector("#report-csv");
const confusionCsvLink = document.querySelector("#confusion-csv");
const confusionRows = document.querySelector("#confusion-rows");

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  const result = await response.json();
  if (!response.ok) {
    throw new Error(result.detail || `Request failed with HTTP ${response.status}`);
  }
  return result;
}

function renderSplitManifest(manifest) {
  splitSummary.replaceChildren();
  for (const [splitName, split] of Object.entries(manifest.splits)) {
    const card = document.createElement("article");
    card.className = "split-card";
    const heading = document.createElement("h3");
    heading.textContent = splitName;
    const details = document.createElement("p");
    details.textContent =
      `${split.writer_ids.length} writers · ${split.image_ids.length} images · ` +
      `${split.annotation_count} annotations`;
    const writers = document.createElement("p");
    writers.textContent = `Writers: ${split.writer_ids.join(", ") || "none"}`;
    card.append(heading, details, writers);
    splitSummary.append(card);
  }
  splitStatus.textContent =
    `Saved writer-independent split manifest with seed ${manifest.seed}.`;
}

function renderReport(report) {
  evaluationResults.hidden = false;
  reportMetadata.textContent =
    `Split: ${report.evaluation_split} · ${report.annotation_count} annotations · ` +
    `${report.writer_count} writers · Models: ${report.model_names.join(", ")}`;

  const metricNames = [
    ["Character error rate (CER)", "character_error_rate"],
    ["Word error rate (WER)", "word_error_rate"],
    ["Exact-word accuracy", "exact_word_accuracy"],
    ["Character accuracy", "character_accuracy"],
  ];
  metricCards.replaceChildren(
    ...metricNames.map(([label, key]) => {
      const card = document.createElement("article");
      card.className = "metric-card";
      const name = document.createElement("h3");
      name.textContent = label;
      const value = document.createElement("p");
      const metric = report.metrics[key];
      value.textContent = metric === null
        ? "N/A"
        : `${(metric * 100).toFixed(2)}%`;
      card.append(name, value);
      return card;
    }),
  );

  reportJsonLink.href = report.json_report_url;
  reportCsvLink.href = report.csv_report_url;
  confusionCsvLink.href = report.confusion_report_url;
  reportJsonLink.hidden = false;
  reportCsvLink.hidden = false;
  confusionCsvLink.hidden = false;

  confusionRows.replaceChildren(
    ...report.character_confusions.map((confusion) => {
      const row = document.createElement("tr");
      for (const value of [
        confusion.reference_character,
        confusion.predicted_character,
        confusion.count,
      ]) {
        const cell = document.createElement("td");
        cell.textContent = String(value);
        row.append(cell);
      }
      return row;
    }),
  );
  if (!report.character_confusions.length) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = 3;
    cell.textContent = "No character errors in this split.";
    row.append(cell);
    confusionRows.append(row);
  }
}

async function loadSplits() {
  try {
    renderSplitManifest(await requestJson("/evaluation/splits"));
  } catch (error) {
    splitStatus.textContent =
      error.message.includes("not been created")
        ? "No split manifest yet. Save annotations from the workbench, then create splits."
        : `Could not load splits: ${error.message}`;
  }
}

createSplitsButton.addEventListener("click", async () => {
  createSplitsButton.disabled = true;
  splitStatus.textContent = "Assigning each writer to exactly one split…";
  try {
    const manifest = await requestJson("/evaluation/splits", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        train_ratio: 0.8,
        validation_ratio: 0.1,
        test_ratio: 0.1,
        seed: 42,
      }),
    });
    renderSplitManifest(manifest);
  } catch (error) {
    splitStatus.textContent = `Could not create splits: ${error.message}`;
  } finally {
    createSplitsButton.disabled = false;
  }
});

generateReportButton.addEventListener("click", async () => {
  generateReportButton.disabled = true;
  reportProgress.hidden = false;
  reportStatus.textContent = "Generating evaluation reports…";
  try {
    const report = await requestJson("/evaluation/report", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ split: evaluationSplit.value }),
    });
    renderReport(report);
    reportStatus.textContent = "Evaluation report and character confusion CSV are ready.";
  } catch (error) {
    reportStatus.textContent = `Could not generate report: ${error.message}`;
  } finally {
    generateReportButton.disabled = false;
    reportProgress.hidden = true;
  }
});

loadSplits();
