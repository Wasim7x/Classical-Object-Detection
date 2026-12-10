"use strict";

(() => {
  const app = document.getElementById("app");
  const detectUrl = app.dataset.detectUrl;
  const maxBytes = Number(app.dataset.maxBytes);
  const allowedExtensions = app.dataset.allowedExtensions.split(",");

  const byId = (id) => document.getElementById(id);
  const ui = {
    fileInput: byId("file-input"),
    dropzone: byId("dropzone"),
    preview: byId("preview"),
    previewImage: byId("preview-image"),
    fileName: byId("file-name"),
    detectButton: byId("detect-button"),
    resetButton: byId("reset-button"),
    error: byId("error-message"),
    loading: byId("loading"),
    results: byId("results"),
    countTotal: byId("count-total"),
    countApple: byId("count-apple"),
    countOrange: byId("count-orange"),
    countUnknown: byId("count-unknown"),
    meta: byId("result-meta"),
    originalImage: byId("original-image"),
    annotatedImage: byId("annotated-image"),
    maskImage: byId("mask-image"),
    downloadLink: byId("download-link"),
    detailsBody: byId("details-body"),
    noDetections: byId("no-detections"),
  };

  let selectedFile = null;
  let previewUrl = null;
  let busy = false;

  function showError(message) {
    ui.error.textContent = message;
    ui.error.hidden = false;
  }

  function clearError() {
    ui.error.textContent = "";
    ui.error.hidden = true;
  }

  function setBusy(isBusy) {
    busy = isBusy;
    ui.loading.hidden = !isBusy;
    ui.detectButton.disabled = isBusy || !selectedFile;
    ui.resetButton.disabled = isBusy;
    ui.fileInput.disabled = isBusy;
  }

  function formatSize(bytes) {
    return bytes < 1024 * 1024 ? `${(bytes / 1024).toFixed(0)} KB` : `${(bytes / 1048576).toFixed(1)} MB`;
  }

  function extensionOf(filename) {
    const dot = filename.lastIndexOf(".");
    return dot >= 0 ? filename.slice(dot).toLowerCase() : "";
  }

  function validateFile(file) {
    if (!allowedExtensions.includes(extensionOf(file.name))) {
      return `Unsupported file format. Please choose a ${allowedExtensions.join(", ")} image.`;
    }
    if (file.size === 0) {
      return "The selected file is empty.";
    }
    if (file.size > maxBytes) {
      return `The file is larger than the ${formatSize(maxBytes)} limit.`;
    }
    return null;
  }

  function hideResults() {
    ui.results.hidden = true;
    ui.detailsBody.replaceChildren();
    for (const image of [ui.originalImage, ui.annotatedImage, ui.maskImage]) {
      image.removeAttribute("src");
    }
    ui.downloadLink.setAttribute("href", "#");
  }

  function clearSelection() {
    selectedFile = null;
    ui.fileInput.value = "";
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      previewUrl = null;
    }
    ui.previewImage.removeAttribute("src");
    ui.fileName.textContent = "";
    ui.preview.hidden = true;
    ui.detectButton.disabled = true;
  }

  function selectFile(file) {
    clearError();
    hideResults();
    clearSelection();
    const problem = validateFile(file);
    if (problem) {
      showError(problem);
      return;
    }
    selectedFile = file;
    previewUrl = URL.createObjectURL(file);
    ui.previewImage.src = previewUrl;
    ui.fileName.textContent = `${file.name} (${formatSize(file.size)})`;
    ui.preview.hidden = false;
    ui.detectButton.disabled = false;
  }

  function resetAll() {
    clearError();
    hideResults();
    clearSelection();
  }

  async function readJson(response) {
    try {
      return await response.json();
    } catch {
      throw new Error(`Unexpected response from the server (HTTP ${response.status}).`);
    }
  }

  async function requestDetection(file) {
    const formData = new FormData();
    formData.append("image", file);
    let response;
    try {
      response = await fetch(detectUrl, { method: "POST", body: formData });
    } catch {
      throw new Error("Could not reach the server. Make sure the application is running.");
    }
    const data = await readJson(response);
    if (!response.ok || !data.success) {
      throw new Error(data.error || `The server returned an error (HTTP ${response.status}).`);
    }
    return data;
  }

  function cell(text, className) {
    const td = document.createElement("td");
    td.textContent = text;
    if (className) {
      td.className = className;
    }
    return td;
  }

  function labelBadge(label) {
    const td = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = `badge badge-${label.toLowerCase()}`;
    badge.textContent = label;
    td.appendChild(badge);
    return td;
  }

  function renderDetails(detections) {
    const rows = detections.map((detection) => {
      const { bbox, features } = detection;
      const row = document.createElement("tr");
      row.append(
        cell(`#${detection.id}`),
        labelBadge(detection.label),
        cell(detection.confidence === null ? "–" : detection.confidence.toFixed(2), "number"),
        cell(bbox.x, "number"),
        cell(bbox.y, "number"),
        cell(bbox.width, "number"),
        cell(bbox.height, "number"),
        cell(features.color.dominant_color || "–"),
        cell(features.shape.circularity.toFixed(2), "number"),
        cell(detection.reason, "notes"),
      );
      return row;
    });
    ui.detailsBody.replaceChildren(...rows);
    ui.noDetections.hidden = detections.length > 0;
  }

  function renderResults(data) {
    const { summary, image_size: size, processed_size: processed } = data;
    ui.countTotal.textContent = summary.total;
    ui.countApple.textContent = summary.apple;
    ui.countOrange.textContent = summary.orange;
    ui.countUnknown.textContent = summary.unknown;
    ui.meta.textContent =
      `Image ${size.width}×${size.height} px, processed at ${processed.width}×${processed.height} px ` +
      `in ${Math.round(data.processing_time_ms)} ms.`;

    ui.originalImage.src = previewUrl;
    ui.annotatedImage.src = data.images.annotated;
    ui.maskImage.src = data.images.mask;
    ui.downloadLink.href = data.images.annotated;
    ui.downloadLink.download = data.download_name;
    renderDetails(data.detections);
    ui.results.hidden = false;
    ui.results.scrollIntoView({ block: "start" });
  }

  async function detect() {
    if (!selectedFile || busy) {
      return;
    }
    clearError();
    hideResults();
    setBusy(true);
    try {
      renderResults(await requestDetection(selectedFile));
    } catch (error) {
      showError(error.message || "Something went wrong while processing the image.");
    } finally {
      setBusy(false);
    }
  }

  ui.fileInput.addEventListener("change", () => {
    const file = ui.fileInput.files[0];
    if (file) {
      selectFile(file);
    }
  });

  ui.dropzone.addEventListener("dragover", (event) => {
    event.preventDefault();
    if (!busy) {
      ui.dropzone.classList.add("is-dragover");
    }
  });

  ui.dropzone.addEventListener("dragleave", () => ui.dropzone.classList.remove("is-dragover"));

  ui.dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    ui.dropzone.classList.remove("is-dragover");
    const file = event.dataTransfer.files[0];
    if (file && !busy) {
      selectFile(file);
    }
  });

  // Stop the browser from opening a file that is dropped outside the drop zone.
  window.addEventListener("dragover", (event) => event.preventDefault());
  window.addEventListener("drop", (event) => event.preventDefault());

  ui.detectButton.addEventListener("click", detect);
  ui.resetButton.addEventListener("click", resetAll);
})();
