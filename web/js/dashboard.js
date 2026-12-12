const statusMessage = document.querySelector("#dashboard-status");
const errorSection = document.querySelector("#dashboard-error");
const errorMessage = document.querySelector("#dashboard-error-message");
const retryButton = document.querySelector("#dashboard-retry");
const contentSection = document.querySelector("#dashboard-content");
const notice = document.querySelector("#dashboard-notice");
const summaryContainer = document.querySelector("#dashboard-summary");
const demoDistribution = document.querySelector("#demo-distribution");
const uploadedDemoDistribution = document.querySelector("#uploaded-demo-distribution");
const realDistribution = document.querySelector("#real-distribution");
const demoTable = document.querySelector("#demo-records");
const uploadedDemoTable = document.querySelector("#uploaded-demo-assessments");
const realTable = document.querySelector("#real-assessments");
const searchInput = document.querySelector("#demo-search");
const categoryFilter = document.querySelector("#demo-category-filter");
const statusFilter = document.querySelector("#demo-status-filter");
const detailSection = document.querySelector("#dashboard-detail");
const detailContent = document.querySelector("#dashboard-detail-content");
let dashboardData = null;

retryButton.addEventListener("click", () => void loadDashboard());
searchInput.addEventListener("input", renderDemoRecords);
categoryFilter.addEventListener("change", renderDemoRecords);
statusFilter.addEventListener("change", renderDemoRecords);

document.addEventListener("click", (event) => {
  const button = event.target instanceof Element
    ? event.target.closest("button[data-demo-id], button[data-assessment-id]")
    : null;
  if (!button) return;
  if (button.dataset.demoId) {
    void showDemoDetail(button.dataset.demoId);
  } else if (button.dataset.assessmentId) {
    void showAssessmentDetail(button.dataset.assessmentId);
  }
});

void loadDashboard();

async function loadDashboard() {
  statusMessage.textContent = "Loading dashboard records…";
  errorSection.hidden = true;
  contentSection.hidden = true;
  try {
    const response = await fetch("/assessments/dashboard");
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.detail || `Request failed with HTTP ${response.status}`);
    }
    dashboardData = result;
    renderDashboard(result);
    statusMessage.textContent =
      `Loaded ${result.demo_records.length} synthetic demo records.`;
    contentSection.hidden = false;
  } catch (error) {
    errorMessage.textContent = error.message;
    errorSection.hidden = false;
    statusMessage.textContent = "Dashboard could not be loaded.";
  }
}

function renderDashboard(data) {
  notice.textContent = data.demo_data_notice;
  summaryContainer.replaceChildren();
  const summaryItems = [
    ["Synthetic demo records", data.summary.synthetic_demo_records],
    ["Uploaded demo assessments", data.summary.uploaded_demo_assessments],
    ["Real participant records", data.summary.real_participant_records],
    ["Real assessments processed", data.summary.real_assessments_processed],
    ["Real assessments pending review", data.summary.real_assessments_pending_review],
  ];
  for (const [label, value] of summaryItems) {
    summaryContainer.append(createSummaryCard(label, value));
  }

  renderDistribution(
    demoDistribution,
    data.category_distributions.demo_illustrative_placeholders,
  );
  renderDistribution(
    uploadedDemoDistribution,
    data.category_distributions.uploaded_demo_assessments,
  );
  renderDistribution(realDistribution, data.category_distributions.real_records);
  renderDemoRecords();
  renderPersistedRecords(uploadedDemoTable, data.uploaded_demo_assessments, true);
  renderPersistedRecords(realTable, data.real_assessments, false);
}

function createSummaryCard(label, value) {
  const card = document.createElement("article");
  card.className = "metric-card";
  const heading = document.createElement("h3");
  heading.textContent = label;
  const result = document.createElement("p");
  result.textContent = String(value);
  card.append(heading, result);
  return card;
}

function renderDistribution(container, distribution) {
  container.replaceChildren();
  for (const [category, count] of Object.entries(distribution)) {
    const wrapper = document.createElement("div");
    const term = document.createElement("dt");
    term.textContent = category;
    const description = document.createElement("dd");
    description.textContent = String(count);
    wrapper.append(term, description);
    container.append(wrapper);
  }
}

function renderDemoRecords() {
  if (!dashboardData) return;
  const query = searchInput.value.trim().toLowerCase();
  const category = categoryFilter.value;
  const status = statusFilter.value;
  const records = dashboardData.demo_records.filter((record) => {
    const matchesQuery = record.participant_id.toLowerCase().includes(query);
    const matchesCategory = !category || record.illustrative_category === category;
    const matchesStatus = !status || record.assessment_status === status;
    return matchesQuery && matchesCategory && matchesStatus;
  });

  demoTable.replaceChildren();
  for (const record of records) {
    const row = document.createElement("tr");
    appendCell(row, record.participant_id);
    appendCell(row, record.assessment_date);
    appendCell(row, "SIMULATED / DEMO");
    appendCell(row, `${record.illustrative_score_percent}% placeholder`);
    appendCell(row, `${record.illustrative_category} (illustrative)`);
    const actionCell = document.createElement("td");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "button-secondary";
    button.dataset.demoId = record.participant_id;
    button.textContent = "View demo details";
    actionCell.append(button);
    row.append(actionCell);
    demoTable.append(row);
  }
  statusMessage.textContent =
    `Showing ${records.length} of ${dashboardData.demo_records.length} synthetic demo records.`;
}

function renderPersistedRecords(container, records, isDemo) {
  container.replaceChildren();
  for (const record of records) {
    const row = document.createElement("tr");
    appendCell(row, record.participant_id || "Not recorded");
    appendCell(row, record.assessment_id || "Not recorded");
    appendCell(row, record.assessment_date || "Not recorded");
    if (isDemo) {
      appendCell(row, record.assessment_status || "unknown");
    } else {
      appendCell(row, record.assessment_status || "unknown");
      appendCell(row, record.review_status || "unknown");
      appendCell(row, record.score_percent == null ? "Not scored" : `${record.score_percent}%`);
    }
    const actionCell = document.createElement("td");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "button-secondary";
    button.dataset.assessmentId = record.assessment_id || "";
    button.textContent = "Open report";
    button.disabled = !record.assessment_id;
    actionCell.append(button);
    row.append(actionCell);
    container.append(row);
  }
  if (!records.length) {
    const row = document.createElement("tr");
    const cell = document.createElement("td");
    cell.colSpan = isDemo ? 5 : 7;
    cell.textContent = isDemo
      ? "No separately uploaded demo assessments."
      : "No real assessment reports are stored.";
    row.append(cell);
    container.append(row);
  }
}

async function showDemoDetail(participantId) {
  try {
    const detail = await requestJson(
      `/assessments/dashboard/demo/${encodeURIComponent(participantId)}`,
    );
    detailContent.replaceChildren();
    appendDetailLine(detailContent, "Record", detail.participant_id);
    appendDetailLine(detailContent, "Label", detail.record_label);
    appendDetailLine(detailContent, "Status", detail.assessment_status);
    appendDetailLine(
      detailContent,
      "Illustrative value",
      `${detail.illustrative_score_percent}% — ${detail.illustrative_category}`,
    );
    const note = document.createElement("p");
    note.className = "assessment-notice";
    note.textContent = detail.evidence_note;
    detailContent.append(note);
    detailSection.hidden = false;
    detailSection.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    showDetailError(error);
  }
}

async function showAssessmentDetail(assessmentId) {
  try {
    const report = await requestJson(`/assessments/${encodeURIComponent(assessmentId)}`);
    detailContent.replaceChildren();
    appendDetailLine(detailContent, "Participant", report.participant_id || "Not recorded");
    appendDetailLine(detailContent, "Assessment", report.assessment_id);
    appendDetailLine(detailContent, "Data class", report.record_type);
    appendDetailLine(detailContent, "Review status", report.review_status || "unknown");
    for (const task of report.tasks || []) {
      const article = document.createElement("article");
      article.className = "variant-card";
      const heading = document.createElement("h3");
      heading.textContent = `Part ${task.part_number}: ${task.task_title}`;
      const transcription = document.createElement("pre");
      transcription.textContent =
        task.raw_ocr_text ?? "No raw OCR result is recorded for this task.";
      article.append(heading, transcription);
      if (task.reference_text) {
        appendDetailLine(article, "Reference", task.reference_text);
      }
      if (task.page_image_url) {
        const pageImage = document.createElement("img");
        pageImage.src = task.page_image_url;
        pageImage.alt = `Task page ${task.page_number}`;
        article.append(pageImage);
      }
      for (const line of task.ocr_lines || []) {
        const crop = document.createElement("img");
        crop.src = line.crop_url;
        crop.alt = `OCR line crop ${line.line_number}`;
        article.append(crop);
        appendDetailLine(article, `Raw line ${line.line_number}`, line.raw_transcription);
      }
      detailContent.append(article);
    }
    detailSection.hidden = false;
    detailSection.scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (error) {
    showDetailError(error);
  }
}

async function requestJson(url) {
  const response = await fetch(url);
  const result = await response.json();
  if (!response.ok) {
    throw new Error(result.detail || `Request failed with HTTP ${response.status}`);
  }
  return result;
}

function appendDetailLine(parent, label, value) {
  const paragraph = document.createElement("p");
  const strong = document.createElement("strong");
  strong.textContent = `${label}: `;
  paragraph.append(strong, document.createTextNode(String(value ?? "Not available")));
  parent.append(paragraph);
}

function appendCell(row, value) {
  const cell = document.createElement("td");
  cell.textContent = String(value ?? "Not available");
  row.append(cell);
}

function showDetailError(error) {
  detailContent.replaceChildren();
  const message = document.createElement("p");
  message.setAttribute("role", "alert");
  message.textContent = `Could not load assessment detail: ${error.message}`;
  detailContent.append(message);
  detailSection.hidden = false;
}
