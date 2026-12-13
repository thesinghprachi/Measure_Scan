import React, { useId, useRef, useState } from "react";

const ALLOWED_EXTENSIONS = new Set([
  ".mp4",
  ".mov",
  ".avi",
  ".mkv",
  ".webm",
  ".m4v",
]);
const MAX_UPLOAD_BYTES = 500 * 1024 * 1024; // 500 MB

interface DropZoneProps {
  disabled?: boolean;
  selectedFile: File | null;
  onFileAccepted: (file: File) => void;
  onValidationError: (message: string) => void;
}

export function validateVideoFile(file: File): string | null {
  const dotIdx = file.name.lastIndexOf(".");
  const ext = dotIdx >= 0 ? file.name.slice(dotIdx).toLowerCase() : "";
  if (!ALLOWED_EXTENSIONS.has(ext)) {
    return `Unsupported file type '${ext || "unknown"}'. Please select an MP4, MOV, AVI, MKV, or WebM video.`;
  }
  if (file.type && !file.type.startsWith("video/") && file.type !== "application/octet-stream") {
    return `Unsupported MIME type '${file.type}'. Please choose a valid video recording.`;
  }
  if (file.size <= 0) {
    return "The selected video file is empty. Please choose another recording.";
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    return "This video exceeds the 500 MB upload limit. Please trim or compress it first.";
  }
  return null;
}

export const DropZone: React.FC<DropZoneProps> = ({
  disabled = false,
  selectedFile,
  onFileAccepted,
  onValidationError,
}) => {
  const inputId = useId();
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);

  const handleFile = (file: File | undefined | null) => {
    if (!file || disabled) return;
    const err = validateVideoFile(file);
    if (err) {
      onValidationError(err);
      return;
    }
    onFileAccepted(file);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setDragging(false);
    if (disabled) return;
    handleFile(e.dataTransfer.files?.[0]);
  };

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    if (!disabled) {
      setDragging(true);
    }
  };

  const handleDragLeave = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setDragging(false);
  };

  const sizeMb = selectedFile ? (selectedFile.size / (1024 * 1024)).toFixed(1) : null;

  return (
    <div
      className={`dropzone ${dragging ? "dropzone--dragging" : ""} ${disabled ? "dropzone--disabled" : ""}`}
      onDrop={handleDrop}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
    >
      <input
        id={inputId}
        ref={inputRef}
        type="file"
        accept=".mp4,.mov,.avi,.mkv,.webm,.m4v,video/*"
        className="sr-only"
        disabled={disabled}
        onChange={(e) => {
          handleFile(e.target.files?.[0]);
          e.target.value = "";
        }}
      />

      <div className="dropzone__icon" aria-hidden="true">
        &#127909;
      </div>

      {selectedFile ? (
        <div className="dropzone__selected">
          <strong>{selectedFile.name}</strong>
          <span>{sizeMb} MB ready to scan</span>
        </div>
      ) : (
        <div className="dropzone__copy">
          <strong>Drag &amp; drop a handheld scan video</strong>
          <span>MP4 or MOV recommended &middot; 20&ndash;30 s (max 40 s, 500 MB)</span>
        </div>
      )}

      <label htmlFor={inputId} className="btn btn--secondary dropzone__pick">
        {selectedFile ? "Choose a different video" : "Choose video file"}
      </label>
    </div>
  );
};
