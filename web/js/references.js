const apiStatus = document.querySelector("#reference-api-status");
const uploadForm = document.querySelector("#reference-upload-form");
const uploadButton = document.querySelector("#reference-upload-button");
const referenceStatus = document.querySelector("#reference-status");
const reviewSection = document.querySelector("#catalogue-review");
const catalogueDetails = document.querySelector("#catalogue-details");
const cataloguePages = document.querySelector("#catalogue-pages");
const promptEditor = document.querySelector("#prompt-editor");
const editForm = document.querySelector("#catalogue-edit-form");
const reviewerId = document.querySelector("#reviewer-id");
const verifyButton = document.querySelector("#verify-catalogue");
const activateButton = document.querySelector("#activate-catalogue");
let activeCatalogue = null;

async function requestJson(url, options = {}) {
  const response = await fetch(url, options);
  const result = await response.json();
  if (!response.ok) {
    throw new Error(result.detail || `Request failed with HTTP ${response.status}`);
  }
  return result;
}

async function checkApi() {
  try {
    const health = await requestJson("/health");
    apiStatus.textContent = `API status: ${health.status}`;
  } catch (error) {
    apiStatus.textContent = `API is unavailable: ${error.message}`;
  }
}

function renderCatalogue(catalogue) {
  activeCatalogue = catalogue;
  reviewSection.hidden = false;
  catalogueDetails.textContent =
    `Reference ${catalogue.reference_key}, version ${catalogue.version} · ` +
    `Status: ${catalogue.status} · Verification: ${catalogue.verification_status}. ` +
    `${catalogue.prompts.length} extracted candidate(s).`;
  cataloguePages.replaceChildren(
    ...catalogue.source_pages.map((page) => {
      const card = document.createElement("article");
      card.className = "variant-card document-page";
      const heading = document.createElement("h3");
      heading.textContent = `Source page ${page.page_number}`;
      const image = document.createElement("img");
      image.src = page.image_url;
      image.alt = `Original master booklet page ${page.page_number}`;
      image.loading = "lazy";
      const text = document.createElement("pre");
      text.textContent = page.extracted_text || "No text was extracted from this page.";
      const method = document.createElement("p");
      method.textContent = `Text source: ${page.text_source}`;
      card.append(heading, image, method, text);
      return card;
    }),
  );
  promptEditor.replaceChildren(
    ...catalogue.prompts.map((prompt, index) => {
      const fieldset = document.createElement("fieldset");
      fieldset.className = "prompt-card";
      fieldset.dataset.index = String(index);
      const legend = document.createElement("legend");
      legend.textContent = `Candidate ${index + 1} · ${prompt.prompt_id}`;
      fieldset.append(legend);

      const pageLabel = document.createElement("label");
      pageLabel.textContent = "Page number";
      const pageNumber = document.createElement("input");
      pageNumber.type = "number";
      pageNumber.min = "1";
      pageNumber.value = String(prompt.page_number);
      pageNumber.dataset.field = "page_number";
      pageLabel.append(pageNumber);

      const typeLabel = document.createElement("label");
      typeLabel.textContent = "Task type";
      const taskType = document.createElement("select");
      taskType.dataset.field = "task_type";
      for (const type of ["word", "sentence", "paragraph", "unknown"]) {
        const option = document.createElement("option");
        option.value = type;
        option.textContent = type;
        option.selected = type === prompt.task_type;
        taskType.append(option);
      }
      typeLabel.append(taskType);

      const sequenceLabel = document.createElement("label");
      sequenceLabel.textContent = "Prompt sequence";
      const sequence = document.createElement("input");
      sequence.type = "number";
      sequence.min = "1";
      sequence.value = String(prompt.prompt_sequence);
      sequence.dataset.field = "prompt_sequence";
      sequenceLabel.append(sequence);

      const textLabel = document.createElement("label");
      textLabel.textContent = "Expected word, sentence, or paragraph (verify exactly)";
      const text = document.createElement("textarea");
      text.rows = "3";
      text.required = true;
      text.value = prompt.expected_text;
      text.dataset.field = "expected_text";
      textLabel.append(text);

      const answerRegion = document.createElement("p");
      answerRegion.textContent = prompt.answer_region
        ? "Calibrated answer-region metadata is present."
        : "Answer region: not calibrated.";
      fieldset.append(pageLabel, typeLabel, sequenceLabel, textLabel, answerRegion);
      return fieldset;
    }),
  );
  verifyButton.disabled = catalogue.prompts.length === 0;
  activateButton.disabled = catalogue.verification_status !== "verified";
}

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = document.querySelector("#reference-file").files[0];
  if (!file) {
    referenceStatus.textContent = "Select the master reference PDF first.";
    return;
  }
  uploadButton.disabled = true;
  referenceStatus.textContent = "Extracting PDF text and rendering pages…";
  try {
    const formData = new FormData();
    formData.append("reference_key", document.querySelector("#reference-key").value);
    formData.append("file", file);
    const catalogue = await requestJson("/references/upload", {
      method: "POST",
      body: formData,
    });
    renderCatalogue(catalogue);
    referenceStatus.textContent =
      "Draft created. Review and correct every candidate before verification.";
  } catch (error) {
    referenceStatus.textContent = `Reference processing failed: ${error.message}`;
  } finally {
    uploadButton.disabled = false;
  }
});

editForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!activeCatalogue) {
    return;
  }
  const prompts = [...promptEditor.querySelectorAll(".prompt-card")].map((card, index) => {
    const value = (field) => card.querySelector(`[data-field="${field}"]`).value;
    const original = activeCatalogue.prompts[index];
    return {
      prompt_id: original.prompt_id,
      page_number: Number(value("page_number")),
      task_type: value("task_type"),
      expected_text: value("expected_text"),
      prompt_sequence: Number(value("prompt_sequence")),
      answer_region: original.answer_region,
    };
  });
  referenceStatus.textContent = "Saving reviewed candidate edits…";
  try {
    const updated = await requestJson(
      `/references/${encodeURIComponent(activeCatalogue.reference_id)}/catalogue`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompts }),
      },
    );
    renderCatalogue(updated);
    referenceStatus.textContent =
      "Edits saved. The catalogue must be verified again before activation.";
  } catch (error) {
    referenceStatus.textContent = `Could not save catalogue edits: ${error.message}`;
  }
});

verifyButton.addEventListener("click", async () => {
  if (!activeCatalogue || !reviewerId.value.trim()) {
    referenceStatus.textContent = "Enter a reviewer ID before verifying.";
    return;
  }
  verifyButton.disabled = true;
  try {
    const updated = await requestJson(
      `/references/${encodeURIComponent(activeCatalogue.reference_id)}/verify`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ reviewer_id: reviewerId.value.trim(), approved: true }),
      },
    );
    renderCatalogue(updated);
    referenceStatus.textContent = "Catalogue verified. It can now be activated.";
  } catch (error) {
    referenceStatus.textContent = `Verification failed: ${error.message}`;
  } finally {
    verifyButton.disabled = false;
  }
});

activateButton.addEventListener("click", async () => {
  if (!activeCatalogue) {
    return;
  }
  activateButton.disabled = true;
  try {
    const updated = await requestJson(
      `/references/${encodeURIComponent(activeCatalogue.reference_id)}/activate`,
      { method: "POST" },
    );
    renderCatalogue(updated);
    referenceStatus.textContent =
      `Reference ${updated.reference_key} version ${updated.version} is active.`;
  } catch (error) {
    referenceStatus.textContent = `Activation failed: ${error.message}`;
  } finally {
    activateButton.disabled = false;
  }
});

checkApi();
