const statusMessage = document.querySelector("#dashboard-status");
const errorSection = document.querySelector("#dashboard-error");
const errorMessage = document.querySelector("#dashboard-error-message");
const retryButton = document.querySelector("#dashboard-retry");
const contentSection = document.querySelector("#dashboard-content");
const notice = document.querySelector("#dashboard-notice-copy");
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
      `Loaded ${result.demo_records.length} prototype wireframe profiles.`;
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
    ["35 prototype profiles", data.summary.synthetic_demo_records],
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
  renderRiskCharts(data);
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
    appendCell(row, "PROTOTYPE WIREFRAME / SIMULATED");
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
    `Showing ${records.length} of ${dashboardData.demo_records.length} prototype participant profiles.`;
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

function renderRiskCharts(data) {
  drawRiskDonut(
    document.querySelector("#risk-donut-chart"),
    data.category_distributions.demo_illustrative_placeholders,
  );
  drawScoreBars(
    document.querySelector("#score-bar-chart"),
    data.demo_records,
  );
  drawStudentProfile(
    document.querySelector("#student-line-chart"),
    data.demo_records,
  );
  drawCohortCoverage(
    document.querySelector("#cohort-bar-chart"),
    data.summary,
  );
}

function canvasContext(canvas) {
  const context = canvas.getContext("2d");
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.textBaseline = "middle";
  context.font = "12px Inter, Segoe UI, sans-serif";
  context.fillStyle = "#526782";
  return context;
}

function drawRiskDonut(canvas, distribution) {
  const context = canvasContext(canvas);
  const colors = {
    Normal: "#2a9d8f",
    "Moderate Risk": "#d69e2e",
    "High Risk": "#b85450",
    "Not scored": "#9aa8ba",
  };
  const values = [
    ["Normal", distribution.Normal || 0],
    ["Moderate Risk", distribution["Moderate Risk"] || 0],
    ["High Risk", distribution["High Risk"] || 0],
  ];
  const total = values.reduce((sum, [, value]) => sum + value, 0) || 1;
  const cx = 135;
  const cy = 140;
  let angle = -Math.PI / 2;
  for (const [label, value] of values) {
    const extent = (value / total) * Math.PI * 2;
    context.beginPath();
    context.moveTo(cx, cy);
    context.arc(cx, cy, 88, angle, angle + extent);
    context.closePath();
    context.fillStyle = colors[label];
    context.fill();
    angle += extent;
  }
  context.beginPath();
  context.arc(cx, cy, 48, 0, Math.PI * 2);
  context.fillStyle = "#ffffff";
  context.fill();
  context.fillStyle = "#18324f";
  context.font = "700 20px Inter, Segoe UI, sans-serif";
  context.textAlign = "center";
  context.fillText(String(total), cx, cy - 6);
  context.font = "11px Inter, Segoe UI, sans-serif";
  context.fillText("WIREFRAME", cx, cy + 15);

  let legendY = 78;
  context.textAlign = "left";
  context.font = "12px Inter, Segoe UI, sans-serif";
  for (const [label, value] of values) {
    context.fillStyle = colors[label];
    context.fillRect(265, legendY - 6, 12, 12);
    context.fillStyle = "#526782";
    context.fillText(`${label}: ${value}`, 286, legendY);
    legendY += 34;
  }
}

function drawScoreBars(canvas, records) {
  const context = canvasContext(canvas);
  const bands = [
    ["<50", records.filter((record) => record.illustrative_score_percent < 50).length],
    ["50–74", records.filter((record) => record.illustrative_score_percent >= 50 && record.illustrative_score_percent < 75).length],
    ["75–100", records.filter((record) => record.illustrative_score_percent >= 75).length],
  ];
  const left = 58;
  const top = 35;
  const chartWidth = 320;
  const chartHeight = 195;
  const max = Math.max(...bands.map(([, count]) => count), 1);
  context.strokeStyle = "#dce4ed";
  context.lineWidth = 1;
  for (let index = 0; index <= 5; index += 1) {
    const y = top + (chartHeight / 5) * index;
    context.beginPath();
    context.moveTo(left, y);
    context.lineTo(left + chartWidth, y);
    context.stroke();
  }
  const barWidth = 62;
  const colors = ["#2a9d8f", "#d69e2e", "#b85450"];
  bands.forEach(([, count], index) => {
    const height = (count / max) * chartHeight;
    const x = left + 45 + index * 105;
    context.fillStyle = colors[index];
    context.fillRect(x, top + chartHeight - height, barWidth, height);
    context.fillStyle = "#18324f";
    context.textAlign = "center";
    context.fillText(String(count), x + barWidth / 2, top + chartHeight - height - 12);
  });
  bands.forEach(([label], index) => {
    context.fillStyle = "#526782";
    context.textAlign = "center";
    context.fillText(label, left + 76 + index * 105, top + chartHeight + 22);
  });
}

function drawStudentProfile(canvas, records) {
  const context = canvasContext(canvas);
  const left = 44;
  const top = 28;
  const width = 340;
  const height = 205;
  context.strokeStyle = "#dce4ed";
  context.fillStyle = "#526782";
  context.textAlign = "right";
  for (const value of [0, 25, 50, 75, 100]) {
    const y = top + height - (value / 100) * height;
    context.beginPath();
    context.moveTo(left, y);
    context.lineTo(left + width, y);
    context.stroke();
    context.fillText(String(value), left - 8, y);
  }
  const xStep = records.length > 1 ? width / (records.length - 1) : width;
  context.beginPath();
  records.forEach((record, index) => {
    const value = record.illustrative_score_percent;
    const x = left + index * xStep;
    const y = top + height - (value / 100) * height;
    if (index === 0) context.moveTo(x, y);
    else context.lineTo(x, y);
  });
  context.strokeStyle = "#3a668f";
  context.lineWidth = 2;
  context.stroke();
  records.forEach((record, index) => {
    const value = record.illustrative_score_percent;
    const x = left + index * xStep;
    const y = top + height - (value / 100) * height;
    context.beginPath();
    context.arc(x, y, 3.5, 0, Math.PI * 2);
    context.fillStyle =
      value >= 75 ? "#b85450" : value >= 50 ? "#d69e2e" : "#2a9d8f";
    context.fill();
  });
  context.fillStyle = "#526782";
  context.textAlign = "center";
  context.fillText("KDY-DEMO-001", left, top + height + 24);
  context.fillText("KDY-DEMO-035", left + width, top + height + 24);
}

function drawCohortCoverage(canvas, summary) {
  const context = canvasContext(canvas);
  const items = [
    ["Real participant records", summary.real_participant_records || 0, "#315a78"],
    ["Simulated demo profiles", summary.synthetic_demo_records || 35, "#c69343"],
  ];
  const left = 78;
  const top = 48;
  const max = 35;
  items.forEach(([label, value, color], index) => {
    const y = top + index * 78;
    context.fillStyle = "#526782";
    context.textAlign = "left";
    context.fillText(label, left, y - 18);
    context.fillStyle = "#edf1f6";
    context.fillRect(left, y, 260, 28);
    context.fillStyle = color;
    context.fillRect(left, y, (value / max) * 260, 28);
    context.fillStyle = "#18324f";
    context.textAlign = "right";
    context.fillText(String(value), left + 250, y + 14);
  });
  context.fillStyle = "#526782";
  context.textAlign = "left";
  context.fillText("Real data shown separately from 35 simulated profiles", left, 220);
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
