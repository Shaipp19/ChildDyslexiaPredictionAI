const uploadForm = document.querySelector("#assessment-upload-form");
const participantInput = document.querySelector("#participant-id");
const recordTypeInput = document.querySelector("#record-type");
const pdfInput = document.querySelector("#assessment-pdf");
const submitButton = document.querySelector("#assessment-submit");
const statusMessage = document.querySelector("#assessment-status");
const errorSection = document.querySelector("#assessment-error");
const errorMessage = document.querySelector("#assessment-error-message");
const retryButton = document.querySelector("#assessment-retry");
const reportSection = document.querySelector("#assessment-report");
const summary = document.querySelector("#assessment-summary");
const riskExplanation = document.querySelector("#risk-explanation");
const completeness = document.querySelector("#assessment-completeness");
const excludedPages = document.querySelector("#excluded-pages");
const tasksContainer = document.querySelector("#assessment-tasks");
const limitations = document.querySelector("#assessment-limitations");
const actions = document.querySelector("#assessment-actions");
let currentReport = null;

uploadForm.addEventListener("submit", (event) => {
  event.preventDefault();
  void uploadAssessment();
});

retryButton.addEventListener("click", () => {
  void uploadAssessment();
});

tasksContainer.addEventListener("click", (event) => {
  const button = event.target instanceof Element
    ? event.target.closest("button[data-retry-page]")
    : null;
  if (button && currentReport) {
    void retryAssessmentPage(
      currentReport.assessment_id,
      Number(button.dataset.retryPage),
    );
  }
});

async function uploadAssessment() {
  const file = pdfInput.files[0];
  if (!file) {
    showError("Choose an assessment PDF before submitting.");
    return;
  }

  const formData = new FormData();
  formData.append("participant_id", participantInput.value.trim());
  formData.append("record_type", recordTypeInput.value);
  formData.append("file", file);

  setBusy(true);
  errorSection.hidden = true;
  reportSection.hidden = true;
  statusMessage.textContent =
    "Processing pages 1–6 sequentially. OCR runs only on calibrated answer regions…";
  try {
    const response = await fetch("/assessments/upload", {
      method: "POST",
      body: formData,
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.detail || `Request failed with HTTP ${response.status}`);
    }
    renderReport(result);
    statusMessage.textContent = result.processing_status === "partial"
      ? "Processing finished with failed pages. Completed page results were saved."
      : "PDF processing completed; human review is pending.";
  } catch (error) {
    showError(error.message);
  } finally {
    setBusy(false);
  }
}

async function retryAssessmentPage(assessmentId, pageNumber) {
  statusMessage.textContent = `Retrying assessment page ${pageNumber}…`;
  try {
    const response = await fetch(
      `/assessments/${encodeURIComponent(assessmentId)}/pages/${pageNumber}/retry`,
      { method: "POST" },
    );
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.detail || `Request failed with HTTP ${response.status}`);
    }
    renderReport(result);
    statusMessage.textContent = result.processing_status === "partial"
      ? `Page ${pageNumber} retry finished. Other failed pages remain available to retry.`
      : `Page ${pageNumber} retry completed.`;
  } catch (error) {
    statusMessage.textContent = `Page ${pageNumber} retry failed: ${error.message}`;
  }
}

function renderReport(report) {
  currentReport = report;
  summary.replaceChildren();
  const summaryValues = [
    ["Participant ID", report.participant_id],
    ["Assessment ID", report.assessment_id],
    ["Record class", report.record_type],
    ["Assessment date", report.assessment_date],
    ["PDF status", report.processing_status],
    ["Pages detected", report.page_count],
    ["Review status", report.review_status],
    ["Reference catalogue", report.reference.status],
  ];
  for (const [label, value] of summaryValues) {
    addMetric(summary, label, value ?? "Not available");
  }

  riskExplanation.textContent = report.risk_estimate.reason;
  completeness.textContent =
    `${report.assessment_completeness.task_pages_detected} of ` +
    `${report.expected_task_count} task pages identified. ` +
    `Response completion remains ${report.assessment_completeness.response_status}. ` +
    `${report.page_progress?.completed_pages?.length || 0} pages completed; ` +
    `${report.page_progress?.failed_pages?.length || 0} failed.`;

  excludedPages.replaceChildren();
  for (const page of report.excluded_pages) {
    const item = document.createElement("li");
    item.textContent = `PDF page ${page.page_number}: excluded — ${page.reason}`;
    excludedPages.append(item);
  }
  if (!report.excluded_pages.length) {
    const item = document.createElement("li");
    item.textContent = "No non-task pages were identified.";
    excludedPages.append(item);
  }

  tasksContainer.replaceChildren();
  for (const task of report.tasks) {
    tasksContainer.append(renderTask(task));
  }
  const taskPages = new Set(report.tasks.map((task) => task.page_number));
  for (const pageError of report.page_errors || []) {
    if (taskPages.has(pageError.page_number)) continue;
    const article = document.createElement("article");
    article.className = "variant-card assessment-task";
    const heading = document.createElement("h4");
    heading.textContent = `PDF page ${pageError.page_number} processing failed`;
    const message = document.createElement("p");
    message.textContent = pageError.message;
    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "button-secondary";
    retry.dataset.retryPage = String(pageError.page_number);
    retry.textContent = `Retry page ${pageError.page_number}`;
    article.append(heading, message, retry);
    tasksContainer.append(article);
  }

  limitations.replaceChildren();
  for (const limitation of report.limitations) {
    const item = document.createElement("li");
    item.textContent = limitation;
    limitations.append(item);
  }

  actions.replaceChildren();
  actions.append(
    createLink(`/assessments/${report.assessment_id}/report.json`, "Download JSON report"),
    createLink(`/assessments/${report.assessment_id}/original`, "View original PDF"),
  );
  reportSection.hidden = false;
}

function renderTask(task) {
  const article = document.createElement("article");
  article.className = "variant-card assessment-task";
  const heading = document.createElement("h4");
  heading.textContent = `Part ${task.part_number}: ${task.task_title}`;
  article.append(heading);

  const status = document.createElement("p");
  status.textContent =
    `PDF page ${task.page_number} · ${task.text_source} text · ` +
    `processing: ${task.processing_status} · ` +
    `reference: ${task.reference_match_status} · response: ${task.response_status} · ` +
    `answer region: ${task.answer_region_status}`;
  article.append(status);

  if (task.page_image_url) {
    const pageImage = document.createElement("img");
    pageImage.src = task.page_image_url;
    pageImage.alt = `Assessment task page ${task.page_number}`;
    article.append(pageImage);
  }

  if (task.roi_extraction?.debug_image_url) {
    const roiImage = document.createElement("img");
    roiImage.src = task.roi_extraction.debug_image_url;
    roiImage.alt = `Detected handwriting ROI rectangles for task page ${task.page_number}`;
    article.append(roiImage);

    const roiStatus = document.createElement("p");
    roiStatus.className = "assessment-warning";
    roiStatus.textContent =
      `${task.roi_extraction.rois.length} template regions detected · ` +
      `orientation: ${task.roi_extraction.orientation} · ` +
      `deskew: ${task.roi_extraction.skew_degrees} degrees`;
    article.append(roiStatus);

    article.append(
      createLink(
        task.roi_extraction.debug_json_url,
        "View structured ROI data",
      ),
    );
  }

  if (task.processing_error) {
    const error = document.createElement("p");
    error.setAttribute("role", "alert");
    error.textContent = `Page processing failed: ${task.processing_error}`;
    article.append(error);
    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "button-secondary";
    retry.dataset.retryPage = String(task.page_number);
    retry.textContent = `Retry page ${task.page_number}`;
    article.append(retry);
  }

  appendTextBlock(article, "Reference prompt", task.reference_text || "No verified prompt matched.");
  appendTextBlock(
    article,
    "Extracted page text",
    task.extracted_page_text || "No embedded text extracted.",
  );
  appendTextBlock(
    article,
    "Raw OCR output",
    task.raw_ocr_text ?? (
      task.processing_error
        ? "OCR did not complete for this page."
        : "OCR was not run because a calibrated answer region was unavailable."
    ),
  );

  if (task.text_scope) {
    const scope = document.createElement("p");
    scope.className = "assessment-warning";
    scope.textContent = task.text_scope;
    article.append(scope);
  }
  for (const line of task.ocr_lines) {
    const lineCard = document.createElement("div");
    lineCard.className = "assessment-line";
    const crop = document.createElement("img");
    crop.src = line.crop_url;
    crop.alt = `OCR crop for task page ${task.page_number}, line ${line.line_number}`;
    const transcription = document.createElement("p");
    transcription.textContent =
      `Raw line ${line.line_number}: ${line.raw_transcription || "(empty output)"}`;
    lineCard.append(crop, transcription);
    article.append(lineCard);
  }

  const observationList = document.createElement("ul");
  for (const [name, observation] of Object.entries(task.observations)) {
    const item = document.createElement("li");
    const value = observation.value == null
      ? "not measured"
      : `${observation.value} ${observation.unit || ""}`.trim();
    item.textContent = `${name}: ${value} — ${observation.note}`;
    observationList.append(item);
  }
  article.append(observationList);
  return article;
}

function appendTextBlock(parent, title, text) {
  const section = document.createElement("section");
  const heading = document.createElement("h5");
  heading.textContent = title;
  const content = document.createElement("pre");
  content.textContent = text;
  section.append(heading, content);
  parent.append(section);
}

function addMetric(parent, label, value) {
  const wrapper = document.createElement("div");
  const term = document.createElement("dt");
  term.textContent = label;
  const description = document.createElement("dd");
  description.textContent = String(value);
  wrapper.append(term, description);
  parent.append(wrapper);
}

function createLink(href, label) {
  const link = document.createElement("a");
  link.className = "button-link";
  link.href = href;
  link.textContent = label;
  return link;
}

function showError(message) {
  errorMessage.textContent = message;
  errorSection.hidden = false;
  statusMessage.textContent = "Assessment processing failed.";
}

function setBusy(isBusy) {
  submitButton.disabled = isBusy;
  retryButton.disabled = isBusy;
  statusMessage.setAttribute("aria-busy", String(isBusy));
  if (isBusy) {
    submitButton.textContent = "Processing…";
  } else {
    submitButton.textContent = "Process assessment PDF";
  }
}
