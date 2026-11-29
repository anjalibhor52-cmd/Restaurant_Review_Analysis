// ReviewLens: small enhancements. Every page also works without JavaScript.

document.addEventListener("DOMContentLoaded", () => {
  // Drag-and-drop area: show the chosen file name and highlight on drag.
  const dropzone = document.querySelector("[data-dropzone]");
  if (dropzone) {
    const input = dropzone.querySelector("input[type=file]");
    const label = dropzone.querySelector("[data-file-label]");
    const submit = document.querySelector("[data-upload-submit]");

    const showName = () => {
      if (input.files && input.files.length) {
        label.textContent = "Selected: " + input.files[0].name;
        label.classList.add("file-chosen");
        if (submit) submit.disabled = false;
      }
    };
    input.addEventListener("change", showName);
    ["dragenter", "dragover"].forEach((evt) =>
      dropzone.addEventListener(evt, () => dropzone.classList.add("dragover")));
    ["dragleave", "drop"].forEach((evt) =>
      dropzone.addEventListener(evt, () => dropzone.classList.remove("dragover")));
  }

  // Example buttons on the single-review page fill the text box.
  document.querySelectorAll("[data-example]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const box = document.getElementById("review");
      box.value = btn.dataset.example;
      box.focus();
    });
  });

  const clear = document.querySelector("[data-clear]");
  if (clear) {
    clear.addEventListener("click", () => {
      const box = document.getElementById("review");
      box.value = "";
      box.focus();
    });
  }

  // Show a loading state while a long form submits (e.g. generating a report).
  document.querySelectorAll("form[data-loading]").forEach((form) => {
    form.addEventListener("submit", () => {
      const btn = form.querySelector("button[type=submit]");
      if (!btn) return;
      btn.disabled = true;
      btn.classList.add("is-loading");
      const text = btn.querySelector("[data-btn-text]");
      if (text && form.dataset.loading) text.textContent = form.dataset.loading;
    });
  });
});
