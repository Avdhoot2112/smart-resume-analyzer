/**
 * main.js - Client-side interactivity and strict pre-flight file validation for Smart Resume Analyzer.
 */

document.addEventListener("DOMContentLoaded", function () {
  const uploadForm = document.getElementById("uploadForm");
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("resumeFileInput");
  const dropzoneEmpty = document.getElementById("dropzoneEmpty");
  const dropzoneSelected = document.getElementById("dropzoneSelected");
  const selectedFileName = document.getElementById("selectedFileName");
  const selectedFileSize = document.getElementById("selectedFileSize");
  const fileTypeBadge = document.getElementById("fileTypeBadge");
  const removeFileBtn = document.getElementById("removeFileBtn");
  const submitBtn = document.getElementById("submitBtn");
  const loadingOverlay = document.getElementById("loadingOverlay");
  const loadingStatusText = document.getElementById("loadingStatusText");
  const errorBanner = document.getElementById("errorBanner");
  const errorMessage = document.getElementById("errorMessage");
  const targetRoleSelect = document.getElementById("targetRole");

  // Constants
  const MAX_FILE_SIZE = 5 * 1024 * 1024; // 5 MB limit
  const ALLOWED_EXTENSIONS = ["pdf", "docx"];

  let selectedFile = null;

  // ---------------------------------------------------------
  // Refinement 4: Client-side Validation Helper
  // ---------------------------------------------------------
  function validateFile(file) {
    if (!file) {
      showError("Please select a resume file to upload.");
      return false;
    }

    // 1. Extension check
    const extension = file.name.split(".").pop().toLowerCase();
    if (!ALLOWED_EXTENSIONS.includes(extension)) {
      showError(
        `Invalid file format (.${extension}). Only PDF (.pdf) and Word (.docx) files are supported.`
      );
      return false;
    }

    // 2. Size check (5MB limit)
    if (file.size > MAX_FILE_SIZE) {
      const sizeMB = (file.size / (1024 * 1024)).toFixed(2);
      showError(
        `File size (${sizeMB} MB) exceeds the maximum allowed limit of 5.00 MB.`
      );
      return false;
    }

    // 3. Empty file check
    if (file.size === 0) {
      showError("The selected file is empty (0 bytes). Please choose a valid resume.");
      return false;
    }

    hideError();
    return true;
  }

  function handleFileSelected(file) {
    if (!validateFile(file)) {
      clearSelectedFile();
      return;
    }

    selectedFile = file;
    const ext = file.name.split(".").pop().toUpperCase();
    const sizeKB = (file.size / 1024).toFixed(1);
    const sizeStr = file.size > 1024 * 1024 
      ? `${(file.size / (1024 * 1024)).toFixed(2)} MB` 
      : `${sizeKB} KB`;

    selectedFileName.textContent = file.name;
    selectedFileSize.textContent = `${ext} Document • ${sizeStr}`;
    fileTypeBadge.textContent = ext;
    fileTypeBadge.className = ext === "PDF"
      ? "w-12 h-12 rounded-xl bg-rose-100 text-rose-700 font-bold text-xs flex items-center justify-center shrink-0"
      : "w-12 h-12 rounded-xl bg-blue-100 text-blue-700 font-bold text-xs flex items-center justify-center shrink-0";

    dropzoneEmpty.classList.add("hidden");
    dropzoneSelected.classList.remove("hidden");
    dropzoneSelected.classList.add("flex");
  }

  function clearSelectedFile() {
    selectedFile = null;
    fileInput.value = "";
    dropzoneEmpty.classList.remove("hidden");
    dropzoneSelected.classList.add("hidden");
    dropzoneSelected.classList.remove("flex");
  }

  // ---------------------------------------------------------
  // Drag and Drop Listeners
  // ---------------------------------------------------------
  if (dropzone) {
    dropzone.addEventListener("click", function (e) {
      if (e.target.closest("#removeFileBtn")) return;
      fileInput.click();
    });

    ["dragenter", "dragover"].forEach((eventName) => {
      dropzone.addEventListener(eventName, function (e) {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.add("border-emerald-500", "bg-emerald-50/50");
      });
    });

    ["dragleave", "drop"].forEach((eventName) => {
      dropzone.addEventListener(eventName, function (e) {
        e.preventDefault();
        e.stopPropagation();
        dropzone.classList.remove("border-emerald-500", "bg-emerald-50/50");
      });
    });

    dropzone.addEventListener("drop", function (e) {
      const dt = e.dataTransfer;
      const files = dt.files;
      if (files && files.length > 0) {
        handleFileSelected(files[0]);
      }
    });
  }

  if (fileInput) {
    fileInput.addEventListener("change", function (e) {
      if (this.files && this.files.length > 0) {
        handleFileSelected(this.files[0]);
      }
    });
  }

  if (removeFileBtn) {
    removeFileBtn.addEventListener("click", function (e) {
      e.stopPropagation();
      clearSelectedFile();
    });
  }

  // ---------------------------------------------------------
  // Form Submission via Fetch API
  // ---------------------------------------------------------
  if (uploadForm) {
    uploadForm.addEventListener("submit", async function (e) {
      e.preventDefault();

      const targetRole = targetRoleSelect.value;
      if (!targetRole) {
        showError("Please select a target job role.");
        targetRoleSelect.focus();
        return;
      }

      if (!selectedFile) {
        showError("Please select or drop a resume file to analyze.");
        return;
      }

      if (!validateFile(selectedFile)) {
        return;
      }

      // Show Loading State
      loadingOverlay.classList.remove("hidden");
      submitBtn.disabled = true;

      const formData = new FormData();
      formData.append("file", selectedFile);
      formData.append("target_role", targetRole);

      try {
        const response = await fetch("/api/upload", {
          method: "POST",
          body: formData,
        });

        const data = await response.json();

        if (!response.ok || !data.success) {
          throw new Error(data.error || "Failed to analyze resume.");
        }

        // On success: redirect to Dashboard
        loadingStatusText.textContent = "Analysis complete! Redirecting to dashboard...";
        setTimeout(() => {
          window.location.href = `/dashboard/${data.resume_id}?role=${encodeURIComponent(targetRole)}`;
        }, 500);

      } catch (err) {
        loadingOverlay.classList.add("hidden");
        submitBtn.disabled = false;
        showError(err.message || "An unexpected error occurred during upload.");
      }
    });
  }

  // Error Banner Utilities
  window.showError = function (msg) {
    if (errorMessage && errorBanner) {
      errorMessage.textContent = msg;
      errorBanner.classList.remove("hidden");
      errorBanner.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  };

  window.hideError = function () {
    if (errorBanner) {
      errorBanner.classList.add("hidden");
    }
  };
});
