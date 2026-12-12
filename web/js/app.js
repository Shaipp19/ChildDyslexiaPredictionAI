const statusMessage = document.querySelector("#api-status");
const uploadForm = document.querySelector("#upload-form");
const uploadStatus = document.querySelector("#upload-status");
const uploadButton = document.querySelector("#upload-button");
const fileInput = document.querySelector("#image-file");
const dropZone = document.querySelector("#drop-zone");
const retryProcessingButton = document.querySelector("#retry-processing");
const imageOverview = document.querySelector("#image-overview");
const imagePreview = document.querySelector("#image-preview");
const preprocessedPreview = document.querySelector("#preprocessed-preview");
const imageIdLabel = document.querySelector("#image-id");
const qualityReport = document.querySelector("#quality-report");
const qualitySummary = document.querySelector("#quality-summary");
const qualityMetrics = document.querySelector("#quality-metrics");
const qualityIssues = document.querySelector("#quality-issues");
const comparison = document.querySelector("#comparison");
const variantGrid = document.querySelector("#variant-grid");
const segmentationSection = document.querySelector("#segmentation");
const segmentationStatus = document.querySelector("#segmentation-status");
const originalPage = document.querySelector("#original-page");
const segmentationOverlay = document.querySelector("#segmentation-overlay");
const lineCrops = document.querySelector("#line-crops");
const extractTextButton = document.querySelector("#extract-text-button");
const retryExtractionButton = document.querySelector("#retry-extraction");
const ocrStatus = document.querySelector("#ocr-status");
const ocrProgress = document.querySelector("#ocr-progress");
const ocrResult = document.querySelector("#ocr-result");
const rawTranscription = document.querySelector("#raw-transcription");
const editedTranscription = document.querySelector("#edited-transcription");
const ocrModelDetails = document.querySelector("#ocr-model-details");
const ocrLineResults = document.querySelector("#ocr-line-results");
const annotationForm = document.querySelector("#annotation-form");
const writerIdInput = document.querySelector("#writer-id");
const annotationScope = document.querySelector("#annotation-scope");
const annotationLineControls = document.querySelector("#annotation-line-controls");
const annotationLineNumber = document.querySelector("#annotation-line-number");
const annotationLinePreview = document.querySelector("#annotation-line-preview");
const groundTruthTranscription = document.querySelector("#ground-truth-transcription");
const annotationStatus = document.querySelector("#annotation-status");
const saveAnnotationButton = document.querySelector("#save-annotation");
const saveTranscriptionButton = document.querySelector("#save-transcription");
const saveStatus = document.querySelector("#save-status");
const downloadTextLink = document.querySelector("#download-txt");
const downloadJsonLink = document.querySelector("#download-json");
const boundaryForm = document.querySelector("#boundary-form");
const boundaryEditor = document.querySelector("#boundary-editor");
const addBoundaryButton = document.querySelector("#add-boundary");
const redetectButton = document.querySelector("#redetect-lines");
let activeImageFilename = null;
let previewObjectUrl = null;
let savedAnnotations = [];
const annotationDrafts = new Map();

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  const result = await response.json();
  if (!response.ok) {
    throw new Error(result.detail || `Request failed with HTTP ${response.status}`);
  }
  return result;
}

async function checkApiHealth() {
  try {
    const health = await requestJson("/health");
    statusMessage.textContent = `API status: ${health.status}`;
  } catch (error) {
    statusMessage.textContent = `API is unavailable: ${error.message}`;
    console.error("API health check failed:", error);
  }
}

checkApiHealth();

function renderQuality(report) {
  qualitySummary.textContent = report.is_suitable
    ? "No major quality concerns detected by the image checks."
    : "Review these image-quality concerns. OCR may still run, but results can be affected.";
  qualityReport.classList.toggle("suitable", report.is_suitable);
  qualityReport.classList.toggle("needs-attention", !report.is_suitable);
  qualityMetrics.replaceChildren();

  const entries = [
    ["Dimensions", `${report.width} × ${report.height} px`],
    ["Mean brightness", report.metrics.mean_brightness],
    ["Contrast variation", report.metrics.contrast_stddev],
    ["Sharpness indicator", report.metrics.sharpness_variance],
  ];
  for (const [label, value] of entries) {
    const wrapper = document.createElement("div");
    const term = document.createElement("dt");
    term.textContent = label;
    const description = document.createElement("dd");
    description.textContent = String(value);
    wrapper.append(term, description);
    qualityMetrics.append(wrapper);
  }

  qualityIssues.replaceChildren();
  if (report.issues.length) {
    for (const issue of report.issues) {
      const item = document.createElement("li");
      item.textContent = issue;
      qualityIssues.append(item);
    }
  } else {
    const item = document.createElement("li");
    item.textContent = "No heuristic issues found.";
    qualityIssues.append(item);
  }
  qualityReport.hidden = false;
}

function renderVariants(variants, filename) {
  const cards = variants.map((variant) => {
    const card = document.createElement("article");
    card.className = "variant-card";

    const heading = document.createElement("h3");
    heading.textContent = variant.label;

    const image = document.createElement("img");
    image.src = variant.url;
    image.alt = `${variant.label} view of ${filename}`;
    image.loading = "lazy";

    const dimensions = document.createElement("p");
    dimensions.textContent = `${variant.width} × ${variant.height}`;

    card.append(heading, image, dimensions);
    return card;
  });

  variantGrid.replaceChildren(...cards);
  const preferred = variants.find((variant) => variant.name === "contrast-enhanced")
    || variants.find((variant) => variant.name === "grayscale");
  if (preferred) {
    preprocessedPreview.src = preferred.url;
  }
  comparison.hidden = false;
}

function addBoundaryRow(bounds = null) {
  const existingRows = boundaryEditor.querySelectorAll(".boundary-row");
  const lastBounds = existingRows.length
    ? Object.fromEntries(
        [...existingRows[existingRows.length - 1].querySelectorAll("input")]
          .map((input) => [input.name, Number(input.value)]),
      )
    : null;
  const pageHeight = Number(boundaryEditor.dataset.pageHeight);
  const pageWidth = Number(boundaryEditor.dataset.pageWidth);
  const top = lastBounds
    ? Math.min(lastBounds.bottom + 8, Math.max(0, pageHeight - 40))
    : 0;
  const rowBounds = bounds || {
    left: 0,
    top,
    right: pageWidth,
    bottom: Math.min(top + 80, pageHeight),
  };
  const row = document.createElement("fieldset");
  row.className = "boundary-row";

  const legend = document.createElement("legend");
  legend.textContent = `Line ${existingRows.length + 1}`;
  row.append(legend);

  for (const [name, label] of [
    ["left", "Left"],
    ["top", "Top"],
    ["right", "Right"],
    ["bottom", "Bottom"],
  ]) {
    const fieldLabel = document.createElement("label");
    fieldLabel.textContent = label;
    const input = document.createElement("input");
    input.type = "number";
    input.name = name;
    input.min = "0";
    input.max = String(
      name === "left" || name === "right"
        ? boundaryEditor.dataset.pageWidth
        : boundaryEditor.dataset.pageHeight,
    );
    input.step = "1";
    input.required = true;
    input.value = String(rowBounds[name]);
    fieldLabel.append(input);
    row.append(fieldLabel);
  }

  const removeButton = document.createElement("button");
  removeButton.type = "button";
  removeButton.textContent = "Remove";
  removeButton.addEventListener("click", () => {
    row.remove();
    renumberBoundaryRows();
  });
  row.append(removeButton);
  boundaryEditor.append(row);
  renumberBoundaryRows();
}

function renumberBoundaryRows() {
  const rows = [...boundaryEditor.querySelectorAll(".boundary-row")];
  rows.forEach((row, index) => {
    row.querySelector("legend").textContent = `Line ${index + 1}`;
    row.querySelector("button").disabled = rows.length === 1;
  });
}

function renderSegmentation(result) {
  activeImageFilename = result.filename;
  imagePreview.src = result.original_url;
  originalPage.src = result.original_url;
  segmentationOverlay.src = `${result.overlay_url}?v=${Date.now()}`;
  ocrResult.hidden = true;
  extractTextButton.disabled = result.lines.length === 0;
  retryExtractionButton.hidden = true;
  lineCrops.replaceChildren(
    ...result.lines.map((line) => {
      const card = document.createElement("article");
      card.className = "variant-card";

      const heading = document.createElement("h4");
      heading.textContent = `Line ${line.line_number}${line.manually_corrected ? " (corrected)" : ""}`;

      const image = document.createElement("img");
      image.src = `${line.crop_url}?v=${Date.now()}`;
      image.alt = `Handwriting line ${line.line_number}`;
      image.loading = "lazy";

      const bounds = document.createElement("p");
      bounds.textContent =
        `left ${line.bounds.left}, top ${line.bounds.top}, ` +
        `right ${line.bounds.right}, bottom ${line.bounds.bottom}`;
      const recognizeButton = document.createElement("button");
      recognizeButton.type = "button";
      recognizeButton.dataset.lineNumber = String(line.line_number);
      recognizeButton.textContent = "Recognize this line";

      const transcription = document.createElement("pre");
      transcription.className = "line-transcription";
      transcription.hidden = true;
      card.append(heading, image, bounds, recognizeButton, transcription);
      return card;
    }),
  );
  annotationLineNumber.replaceChildren(
    ...result.lines.map((line) => {
      const option = document.createElement("option");
      option.value = String(line.line_number);
      option.textContent = `Line ${line.line_number}`;
      return option;
    }),
  );
  annotationLineControls.hidden = true;

  boundaryEditor.replaceChildren();
  boundaryEditor.dataset.pageWidth = String(result.page_width);
  boundaryEditor.dataset.pageHeight = String(result.page_height);
  result.lines.forEach((line) => addBoundaryRow(line.bounds));
  if (!result.lines.length) {
    addBoundaryRow();
  }

  segmentationStatus.textContent = result.warnings.length
    ? result.warnings.join(" ")
    : `Detected ${result.line_count} handwriting lines.`;
  segmentationSection.hidden = false;
}

function renderOCRResult(result) {
  rawTranscription.textContent = result.raw_transcription;
  editedTranscription.value = result.edited_transcription;
  ocrModelDetails.textContent =
    `Model: ${result.model_name} · Processing time: ` +
    `${result.processing_time_seconds.toFixed(2)} seconds`;
  ocrLineResults.replaceChildren(
    ...result.lines.map((line) => {
      const item = document.createElement("li");
      const heading = document.createElement("strong");
      heading.textContent = `Line ${line.line_number}`;
      const text = document.createElement("pre");
      text.textContent = line.raw_transcription;
      item.append(heading, text);
      return item;
    }),
  );
  const filename = encodeURIComponent(activeImageFilename);
  downloadTextLink.href = `/images/${filename}/transcription.txt`;
  downloadJsonLink.href = `/images/${filename}/result.json`;
  downloadTextLink.hidden = false;
  downloadJsonLink.hidden = false;
  saveStatus.textContent = result.is_verified
    ? "A manually verified version is saved separately from the raw output."
    : "Edit the text and save it when manually verified.";
  ocrResult.hidden = false;
}

function annotationDraftKey(scope, lineNumber, writerId) {
  return `${writerId}|${scope}|${scope === "line" ? lineNumber : "page"}`;
}

function saveCurrentAnnotationDraft() {
  const writerId = writerIdInput.value.trim();
  const scope = annotationScope.value;
  const lineNumber = annotationLineNumber.value;
  if (writerId) {
    annotationDrafts.set(
      annotationDraftKey(scope, lineNumber, writerId),
      groundTruthTranscription.value,
    );
  }
}

function restoreAnnotationDraft() {
  const writerId = writerIdInput.value.trim();
  const scope = annotationScope.value;
  const lineNumber = scope === "line" ? Number(annotationLineNumber.value) : null;
  const existing = savedAnnotations.find(
    (annotation) =>
      annotation.writer_id === writerId
      && annotation.scope === scope
      && annotation.line_number === lineNumber,
  );
  const key = annotationDraftKey(scope, lineNumber, writerId);
  groundTruthTranscription.value = existing
    ? existing.transcription
    : annotationDrafts.get(key) || "";

  annotationLineControls.hidden = scope !== "line";
  if (scope === "line" && lineNumber) {
    annotationLinePreview.src =
      `/images/${encodeURIComponent(activeImageFilename)}/lines/${lineNumber}`;
  }
}

async function loadSavedAnnotations() {
  const imageId = activeImageFilename.split(".")[0];
  const result = await requestJson(`/annotations/images/${encodeURIComponent(imageId)}`);
  savedAnnotations = result.annotations;
  restoreAnnotationDraft();
}

async function processUploadedImage(filename) {
  const encodedFilename = encodeURIComponent(filename);
  uploadStatus.textContent = "Checking image quality…";
  const quality = await requestJson(`/images/${encodedFilename}/quality`);
  renderQuality(quality);

  uploadStatus.textContent = "Generating preprocessing comparisons…";
  await requestJson(`/images/${encodedFilename}/preprocess`, { method: "POST" });
  const variants = await requestJson(`/images/${encodedFilename}/variants`);
  renderVariants(variants.variants, filename);

  uploadStatus.textContent = "Detecting handwriting lines…";
  await requestJson(`/images/${encodedFilename}/segment`, { method: "POST" });
  const segmentation = await requestJson(`/images/${encodedFilename}/lines`);
  renderSegmentation(segmentation);

  uploadStatus.textContent =
    "Image analysis is ready. Review the crops, then select Extract text.";
  retryProcessingButton.hidden = true;
}

async function extractText() {
  if (!activeImageFilename) {
    return;
  }
  extractTextButton.disabled = true;
  retryExtractionButton.hidden = true;
  ocrProgress.hidden = false;
  ocrStatus.textContent =
    "Loading the model if needed and recognizing each line. First use may take several minutes.";
  try {
    const result = await requestJson(
      `/images/${encodeURIComponent(activeImageFilename)}/recognize`,
      { method: "POST" },
    );
    renderOCRResult(result);
    try {
      await loadSavedAnnotations();
    } catch (error) {
      annotationStatus.textContent = `Could not load saved annotations: ${error.message}`;
    }
    ocrStatus.textContent =
      `Recognized ${result.lines.length} lines. Raw output is unchanged by the application.`;
  } catch (error) {
    ocrStatus.textContent = `Extraction failed: ${error.message}`;
    retryExtractionButton.hidden = false;
  } finally {
    extractTextButton.disabled = false;
    ocrProgress.hidden = true;
  }
}

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  if (!file) {
    return;
  }
  if (previewObjectUrl) {
    URL.revokeObjectURL(previewObjectUrl);
  }
  previewObjectUrl = URL.createObjectURL(file);
  imagePreview.src = previewObjectUrl;
  imageIdLabel.textContent = `Selected file: ${file.name}`;
  imageOverview.hidden = false;
  activeImageFilename = null;
});

for (const eventName of ["dragenter", "dragover"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.add("drag-over");
  });
}
for (const eventName of ["dragleave", "drop"]) {
  dropZone.addEventListener(eventName, (event) => {
    event.preventDefault();
    dropZone.classList.remove("drag-over");
  });
}
dropZone.addEventListener("drop", (event) => {
  const [file] = event.dataTransfer.files;
  if (!file) {
    return;
  }
  fileInput.files = event.dataTransfer.files;
  fileInput.dispatchEvent(new Event("change", { bubbles: true }));
});

retryProcessingButton.addEventListener("click", async () => {
  if (!activeImageFilename) {
    return;
  }
  retryProcessingButton.disabled = true;
  try {
    await processUploadedImage(activeImageFilename);
  } catch (error) {
    uploadStatus.textContent = `Image analysis failed: ${error.message}`;
    retryProcessingButton.hidden = false;
  } finally {
    retryProcessingButton.disabled = false;
  }
});

extractTextButton.addEventListener("click", extractText);
retryExtractionButton.addEventListener("click", extractText);

annotationScope.addEventListener("change", () => {
  saveCurrentAnnotationDraft();
  restoreAnnotationDraft();
});
annotationLineNumber.addEventListener("change", () => {
  saveCurrentAnnotationDraft();
  restoreAnnotationDraft();
});
writerIdInput.addEventListener("change", restoreAnnotationDraft);
groundTruthTranscription.addEventListener("input", saveCurrentAnnotationDraft);
annotationForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!activeImageFilename) {
    return;
  }
  const writerId = writerIdInput.value.trim();
  if (!writerId) {
    annotationStatus.textContent = "Enter a stable writer ID before saving.";
    return;
  }
  saveAnnotationButton.disabled = true;
  annotationStatus.textContent = "Saving exact ground truth…";
  try {
    const result = await requestJson("/annotations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        filename: activeImageFilename,
        writer_id: writerId,
        scope: annotationScope.value,
        line_number: annotationScope.value === "line"
          ? Number(annotationLineNumber.value)
          : null,
        transcription: groundTruthTranscription.value,
      }),
    });
    const annotation = result.annotation;
    savedAnnotations = [
      ...savedAnnotations.filter((saved) => saved.annotation_id !== annotation.annotation_id),
      annotation,
    ];
    restoreAnnotationDraft();
    annotationStatus.textContent =
      `Saved ${annotation.scope}-level annotation for writer ${annotation.writer_id}.`;
  } catch (error) {
    annotationStatus.textContent = `Could not save annotation: ${error.message}`;
  } finally {
    saveAnnotationButton.disabled = false;
  }
});

saveTranscriptionButton.addEventListener("click", async () => {
  if (!activeImageFilename) {
    return;
  }
  saveTranscriptionButton.disabled = true;
  saveStatus.textContent = "Saving verified transcription…";
  try {
    const result = await requestJson(
      `/images/${encodeURIComponent(activeImageFilename)}/transcription`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ edited_transcription: editedTranscription.value }),
      },
    );
    saveStatus.textContent =
      `Verified transcription saved at ${new Date(result.verified_at).toLocaleString()}.`;
  } catch (error) {
    saveStatus.textContent = `Could not save transcription: ${error.message}`;
  } finally {
    saveTranscriptionButton.disabled = false;
  }
});

lineCrops.addEventListener("click", async (event) => {
  const button = event.target.closest("button[data-line-number]");
  if (!button || !activeImageFilename) {
    return;
  }

  const lineNumber = button.dataset.lineNumber;
  const output = button.parentElement.querySelector(".line-transcription");
  button.disabled = true;
  button.textContent = "Recognizing…";
  try {
    const result = await requestJson(
      `/images/${encodeURIComponent(activeImageFilename)}/lines/${lineNumber}/recognize`,
      { method: "POST" },
    );
    output.textContent =
      `${result.raw_transcription}\n\nModel: ${result.model_name} · ` +
      `${result.processing_time_seconds.toFixed(2)} seconds`;
    output.hidden = false;
    ocrStatus.textContent =
      `Line ${lineNumber} recognized. Text is displayed as returned by the model.`;
  } catch (error) {
    ocrStatus.textContent = `Line ${lineNumber} recognition failed: ${error.message}`;
  } finally {
    button.disabled = false;
    button.textContent = "Recognize this line";
  }
});

addBoundaryButton.addEventListener("click", () => addBoundaryRow());
redetectButton.addEventListener("click", async () => {
  if (!activeImageFilename) {
    return;
  }
  redetectButton.disabled = true;
  segmentationStatus.textContent = "Detecting handwriting lines…";
  try {
    const filename = encodeURIComponent(activeImageFilename);
    await requestJson(`/images/${filename}/segment`, { method: "POST" });
    const result = await requestJson(`/images/${filename}/lines`);
    renderSegmentation(result);
  } catch (error) {
    segmentationStatus.textContent = `Line segmentation failed: ${error.message}`;
  } finally {
    redetectButton.disabled = false;
  }
});

boundaryForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!activeImageFilename) {
    return;
  }

  const lines = [...boundaryEditor.querySelectorAll(".boundary-row")].map((row) =>
    Object.fromEntries(
      [...row.querySelectorAll("input")].map((input) => [input.name, Number(input.value)]),
    ),
  );
  const applyButton = document.querySelector("#apply-boundaries");
  applyButton.disabled = true;
  segmentationStatus.textContent = "Applying corrected line boundaries…";
  try {
    const result = await requestJson(
      `/images/${encodeURIComponent(activeImageFilename)}/lines`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ lines }),
      },
    );
    renderSegmentation(result);
  } catch (error) {
    segmentationStatus.textContent = `Could not apply corrections: ${error.message}`;
  } finally {
    applyButton.disabled = false;
  }
});

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!fileInput.files.length) {
    uploadStatus.textContent = "Choose an image before uploading.";
    return;
  }
  uploadButton.disabled = true;
  retryProcessingButton.hidden = true;
  comparison.hidden = true;
  qualityReport.hidden = true;
  segmentationSection.hidden = true;
  ocrResult.hidden = true;
  uploadStatus.textContent = "Uploading image…";

  try {
    const uploaded = await requestJson("/images/upload", {
      method: "POST",
      body: new FormData(uploadForm),
    });
    activeImageFilename = uploaded.filename;
    imageIdLabel.textContent = `Image ID: ${uploaded.filename}`;
    imagePreview.src = `/images/${encodeURIComponent(uploaded.filename)}/original`;
    imageOverview.hidden = false;
    uploadStatus.textContent = uploaded.message;
    await processUploadedImage(uploaded.filename);
    uploadForm.reset();
    segmentationSection.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    uploadStatus.textContent = `Image processing failed: ${error.message}`;
    retryProcessingButton.hidden = !activeImageFilename;
    console.error("Image upload or processing failed:", error);
  } finally {
    uploadButton.disabled = false;
  }
});
