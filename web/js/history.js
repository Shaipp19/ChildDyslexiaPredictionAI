const historyStatus = document.querySelector("#history-status");
const historyList = document.querySelector("#history-list");
const refreshButton = document.querySelector("#refresh-history");

function addTextPanel(parent, headingText, text) {
  const section = document.createElement("section");
  section.className = "history-text";
  const heading = document.createElement("h3");
  heading.textContent = headingText;
  const content = document.createElement("pre");
  content.textContent = text;
  section.append(heading, content);
  parent.append(section);
}

function renderHistory(records) {
  historyList.replaceChildren();
  for (const record of records) {
    const card = document.createElement("article");
    card.className = "history-card";

    const heading = document.createElement("h2");
    heading.textContent = `Image ${record.image_id}`;
    const metadata = document.createElement("p");
    const updated = new Date(record.updated_at);
    metadata.textContent =
      `${record.filename} · ${Number(record.lines.length)} lines · ` +
      `${record.model_name} · ${updated.toLocaleString()}`;

    const status = document.createElement("p");
    status.className = record.is_verified ? "verification verified" : "verification pending";
    status.textContent = record.is_verified
      ? "Manually verified transcription saved"
      : "Not manually verified";

    const imageLink = document.createElement("a");
    imageLink.href = record.original_image_url;
    imageLink.target = "_blank";
    imageLink.rel = "noopener";
    imageLink.textContent = "Open original image";

    const image = document.createElement("img");
    image.src = record.original_image_url;
    image.alt = `Original handwriting image ${record.image_id}`;
    image.loading = "lazy";
    imageLink.prepend(image);

    const details = document.createElement("div");
    details.className = "history-transcriptions";
    addTextPanel(details, "Raw OCR output", record.raw_transcription);
    addTextPanel(details, "Manually verified transcription", record.edited_transcription);

    card.append(heading, metadata, status, imageLink, details);
    historyList.append(card);
  }

  historyStatus.textContent = records.length
    ? `${records.length} saved OCR result${records.length === 1 ? "" : "s"}.`
    : "No OCR results saved yet. Extract text from an image to start your history.";
}

async function loadHistory() {
  refreshButton.disabled = true;
  historyStatus.textContent = "Loading saved OCR results…";
  try {
    const response = await fetch("/ocr/history");
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.detail || `History request failed with HTTP ${response.status}`);
    }
    renderHistory(result.results);
  } catch (error) {
    historyStatus.textContent = `Could not load OCR history: ${error.message}`;
    console.error("Could not load OCR history:", error);
  } finally {
    refreshButton.disabled = false;
  }
}

refreshButton.addEventListener("click", loadHistory);
loadHistory();
