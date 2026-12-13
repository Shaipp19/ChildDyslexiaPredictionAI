const form = document.querySelector("#single-assessment-form");
const fileInput = document.querySelector("#single-handwriting-image");
const referenceInput = document.querySelector("#reference-text");
const submitButton = document.querySelector("#single-assessment-submit");
const statusMessage = document.querySelector("#single-assessment-status");
const errorSection = document.querySelector("#single-assessment-error");
const errorMessage = document.querySelector("#single-assessment-error-message");
const resultSection = document.querySelector("#single-assessment-result");
const originalPreview = document.querySelector("#single-original-preview");
const overlayPreview = document.querySelector("#single-overlay-preview");
const annotatedPreview = document.querySelector("#single-annotated-preview");
const extractedText = document.querySelector("#single-extracted-text");
const reviewedText = document.querySelector("#single-reviewed-text");
const saveReviewButton = document.querySelector("#single-save-review");
const rawOcrText = document.querySelector("#single-raw-ocr");
const normalizedText = document.querySelector("#single-normalized-text");
const referenceText = document.querySelector("#single-reference-text");
const textDifferences = document.querySelector("#single-text-differences");
const markerGrid = document.querySelector("#single-marker-grid");
const overallScore = document.querySelector("#single-overall-score");
const category = document.querySelector("#single-category");
const accuracyEvaluation = document.querySelector("#single-accuracy-evaluation");
const ocrAccuracy = document.querySelector("#single-ocr-accuracy");
const componentScores = document.querySelector("#single-component-scores");
const calculation = document.querySelector("#single-calculation");
const scoreDisclaimer = document.querySelector("#single-score-disclaimer");
const printedWarning = document.querySelector("#single-printed-warning");
const interpretation = document.querySelector("#single-interpretation");
const limitations = document.querySelector("#single-limitations");
const disclaimer = document.querySelector("#single-disclaimer");
const reportJson = document.querySelector("#single-report-json");
const reportImage = document.querySelector("#single-report-image");
let activeAssessmentId = null;

form.addEventListener("submit", (event) => {
  event.preventDefault();
  void analyzeImage();
});

saveReviewButton.addEventListener("click", () => {
  if (!activeAssessmentId) return;
  void saveReviewedText();
});

async function saveReviewedText() {
  saveReviewButton.disabled = true;
  statusMessage.textContent = "Saving reviewed OCR and recalculating the prototype score…";
  try {
    const response = await fetch(`/single-assessment/${activeAssessmentId}/review`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reviewed_text: reviewedText.value }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.detail || "Could not save reviewed text.");
    renderScore(result.prototype_score);
    statusMessage.textContent = "Reviewed text saved and prototype score recalculated.";
  } catch (error) {
    showError(error.message);
  } finally {
    saveReviewButton.disabled = false;
  }
}

async function analyzeImage() {
  const file = fileInput.files[0];
  if (!file) {
    showError("Choose one PNG, JPG, or JPEG handwriting image.");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);
  if (referenceInput.value.trim()) {
    formData.append("reference_text", referenceInput.value.trim());
  }

  submitButton.disabled = true;
  errorSection.hidden = true;
  resultSection.hidden = true;
  statusMessage.textContent = "Processing one image. Segmentation and OCR run sequentially…";

  try {
    const response = await fetch("/single-assessment/analyze", {
      method: "POST",
      body: formData,
    });
    const responseText = await response.text();
    let result;
    try {
      result = responseText ? JSON.parse(responseText) : {};
    } catch {
      throw new Error(
        responseText?.trim()
          ? `Server returned non-JSON error (${response.status}): ${responseText.trim().slice(0, 300)}`
          : `Server returned HTTP ${response.status} without JSON details.`,
      );
    }
    if (!response.ok) {
      throw new Error(result.detail || `Request failed with HTTP ${response.status}`);
    }
    renderReport(result);
    statusMessage.textContent =
      "Handwriting assessment completed; marker evidence was generated automatically.";
  } catch (error) {
    showError(error.message);
  } finally {
    submitButton.disabled = false;
  }
}

function renderScore(score) {
  if (!score) return;
  overallScore.textContent = `Overall prototype score: ${score.overall_score} / 100`;
  category.textContent = `Thesis threshold category: ${score.category}`;
  category.className = `risk-category ${
    score.category === "Normal"
      ? "risk-normal"
      : score.category === "Moderate Risk"
        ? "risk-moderate"
        : "risk-high"
  }`;
  accuracyEvaluation.textContent =
    `${score.accuracy.status}: ${score.accuracy.detail}`;
  if (score.ocr_accuracy?.character_accuracy_percent != null) {
    ocrAccuracy.textContent =
      `OCR accuracy: ${score.ocr_accuracy.combined_accuracy_percent}% ` +
      `(character ${score.ocr_accuracy.character_accuracy_percent}%, ` +
      `word ${score.ocr_accuracy.word_accuracy_percent}%). ` +
      score.ocr_accuracy.method;
  } else if (score.ocr_accuracy?.combined_accuracy_percent != null) {
    ocrAccuracy.textContent =
      `OCR token-derived estimate: ${score.ocr_accuracy.combined_accuracy_percent}%. ` +
      score.ocr_accuracy.method;
  } else {
    ocrAccuracy.textContent =
      "OCR accuracy: Not available without a reference paragraph.";
  }
  componentScores.replaceChildren();
  const header = document.createElement("div");
  header.className = "prototype-score-row prototype-score-header";
  header.innerHTML = "<strong>Criterion</strong><strong>Example score</strong>";
  componentScores.append(header);
  for (const key of ["accuracy", "spacing", "alignment", "readability"]) {
    const item = score[key];
    const row = document.createElement("div");
    row.className = "prototype-score-row";
    row.innerHTML =
      `<span>${key[0].toUpperCase()}${key.slice(1)}</span>` +
      `<strong>${item.score.toFixed(1)}</strong>`;
    row.title = item.detail || "";
    componentScores.append(row);
  }
  calculation.textContent = `Calculation: ${score.calculation}`;
  scoreDisclaimer.textContent = score.disclaimer;
}

function renderHighlightedText(container, text, operations, side) {
  container.replaceChildren();
  const startKey = side === "observed" ? "observed_start" : "reference_start";
  const endKey = side === "observed" ? "observed_end" : "reference_end";
  const ranges = (operations || [])
    .map((operation) => ({
      start: Number(operation[startKey]),
      end: Number(operation[endKey]),
    }))
    .filter((range) =>
      Number.isFinite(range.start)
      && Number.isFinite(range.end)
      && range.end > range.start
      && range.start >= 0
      && range.end <= text.length
    )
    .sort((left, right) => left.start - right.start);

  let cursor = 0;
  for (const range of ranges) {
    if (range.start < cursor) continue;
    container.append(document.createTextNode(text.slice(cursor, range.start)));
    const mark = document.createElement("mark");
    mark.className = "text-difference-highlight";
    mark.textContent = text.slice(range.start, range.end);
    container.append(mark);
    cursor = range.end;
  }
  container.append(document.createTextNode(text.slice(cursor)));
}

function renderReport(report) {
  activeAssessmentId = report.assessment_id;
  originalPreview.src = report.image.original_url;
  overlayPreview.src = report.image.segmentation_overlay_url;
  annotatedPreview.src =
    report.image.annotated_url
    || `/single-assessment/${report.assessment_id}/evidence/annotated.png`;
  extractedText.textContent = report.extracted_text || "No handwriting text was extracted.";
  reviewedText.value = report.reviewed_text ?? report.extracted_text ?? "";
  const comparison = report.text_comparison;
  const highlightOperations = [
    ...(comparison?.character_operations || []),
    ...(comparison?.word_operations || []),
  ];
  renderHighlightedText(
    rawOcrText,
    report.raw_ocr_text ?? report.extracted_text ?? "",
    highlightOperations,
    "observed",
  );
  normalizedText.textContent = report.normalized_text ?? "(Not normalized)";
  renderHighlightedText(
    referenceText,
    report.reference_text ?? "No reference text supplied",
    highlightOperations,
    "reference",
  );

  textDifferences.replaceChildren();
  if (comparison?.status === "comparison_available") {
    for (const operation of [
      ...(comparison.character_operations || []),
      ...(comparison.word_operations || []),
    ]) {
      const item = document.createElement("p");
      item.textContent =
        `${operation.operation}: observed "${operation.observed_text || "(none)"}"; ` +
        `reference "${operation.reference_text || "(none)"}"`;
      textDifferences.append(item);
    }
  } else {
    const item = document.createElement("p");
    item.textContent =
      "Character and word differences are not confirmed because no reference text was supplied.";
    textDifferences.append(item);
  }

  markerGrid.replaceChildren();
  for (const marker of report.markers) {
    const card = document.createElement("article");
    card.className = "chart-card";

    const title = document.createElement("h3");
    title.textContent = marker.title;
    card.append(title);

    const status = document.createElement("p");
    status.textContent =
      `Review status: ${marker.review_status || "Candidate – Requires Review"} `;
    card.append(status);

    const detectionMethod = document.createElement("p");
    detectionMethod.textContent =
      `Detection method: ${marker.detection_method || "Image and OCR analysis"}`;
    card.append(detectionMethod);

    const confidence = document.createElement("p");
    confidence.textContent =
      `Confidence: ${Math.round(marker.confidence * 100)}% (heuristic only)`;
    card.append(confidence);

    const verification = document.createElement("p");
    verification.textContent =
      `Evidence: ${marker.visual_verification === "automated_image_evidence"
        ? "Automatic crop evidence generated"
        : "No automatic crop evidence"}`;
    card.append(verification);

    for (const difference of marker.differences || []) {
      const item = document.createElement("p");
      item.className = "marker-difference";
      item.textContent =
        `${difference.operation}: observed "${difference.observed_text || "(none)"}"; ` +
        `reference "${difference.reference_text || "(none)"}"`;
      card.append(item);
    }

    if (marker.ocr_confidence != null) {
      const ocrConfidence = document.createElement("p");
      ocrConfidence.textContent =
        `OCR confidence: ${Math.round(marker.ocr_confidence * 100)}% (token-derived)`;
      card.append(ocrConfidence);
    }

    for (const observation of marker.observations) {
      const item = document.createElement("p");
      item.textContent = observation;
      card.append(item);
    }

    for (const evidence of marker.evidence || []) {
      const image = document.createElement("img");
      image.src = evidence.crop_url;
      image.alt = `Evidence crop for ${marker.title}, line ${evidence.line_number}`;
      image.loading = "lazy";
      card.append(image);
    }
    markerGrid.append(card);
  }

  renderScore(report.prototype_score);
  if (!report.prototype_score) {
    overallScore.textContent = `Prototype score: ${report.overall_score}`;
  }
  printedWarning.textContent = report.printed_text_warning;
  interpretation.textContent = report.interpretation;

  limitations.replaceChildren();
  for (const limitation of report.limitations) {
    const item = document.createElement("li");
    item.textContent = limitation;
    limitations.append(item);
  }
  disclaimer.textContent = report.disclaimer;

  reportJson.href = `/single-assessment/${report.assessment_id}/report.json`;
  reportJson.hidden = false;
  reportImage.href =
    `/single-assessment/${report.assessment_id}/evidence/annotated.png`;
  reportImage.hidden = false;
  resultSection.hidden = false;
  statusMessage.textContent =
    `Analyzed ${report.segmentation.line_count} handwriting line(s).`;
}

function showError(message) {
  errorMessage.textContent = message;
  errorSection.hidden = false;
  statusMessage.textContent = "Single-image assessment failed.";
}
