import React, { useState } from "react";
import { useNavigate } from "react-router-dom";
import { ApiError, loadDemo, uploadVideo } from "../api/client";
import { DropZone } from "../components/DropZone";
import { ErrorBanner } from "../components/ErrorBanner";

export const UploadPage: React.FC = () => {
  const navigate = useNavigate();
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState<"upload" | "demo" | null>(null);

  const handleUpload = async (fileToUpload: File | null = selectedFile) => {
    if (!fileToUpload) {
      setError("Please select or drop a video file first.");
      return;
    }
    setError(null);
    setBusy("upload");
    try {
      const { job_id } = await uploadVideo(fileToUpload);
      navigate(`/job/${encodeURIComponent(job_id)}`);
    } catch (err) {
      const msg =
        err instanceof ApiError || err instanceof Error
          ? err.message
          : "Upload failed. Please check the server and try again.";
      setError(msg);
      setBusy(null);
    }
  };

  const handleDemo = async () => {
    setError(null);
    setBusy("demo");
    try {
      const { job_id } = await loadDemo();
      navigate(`/job/${encodeURIComponent(job_id)}`);
    } catch (err) {
      const msg =
        err instanceof ApiError || err instanceof Error
          ? err.message
          : "Could not load the sample scene.";
      setError(msg);
      setBusy(null);
    }
  };

  return (
    <main className="container">
      <header className="hero">
        <span className="eyebrow">CPU-Ready 3D Metric Scanner</span>
        <h1>MeasureScan</h1>
        <p className="subtitle">
          Turn a 20&ndash;30 second handheld phone video into a metric 3D point cloud
          with uncertainty-aware distance measurements.
        </p>
      </header>

      <section className="panel">
        {error && <ErrorBanner message={error} />}

        <DropZone
          disabled={busy !== null}
          selectedFile={selectedFile}
          onFileAccepted={(file) => {
            setError(null);
            setSelectedFile(file);
          }}
          onValidationError={(msg) => {
            setSelectedFile(null);
            setError(msg);
          }}
        />

        <div className="actions">
          <button
            type="button"
            className="btn btn--primary"
            disabled={!selectedFile || busy !== null}
            onClick={() => void handleUpload()}
          >
            {busy === "upload" ? "Uploading..." : "Start 3D Scan"}
          </button>

          <button
            type="button"
            className="btn btn--secondary"
            disabled={busy !== null}
            onClick={() => void handleDemo()}
          >
            {busy === "demo" ? "Loading demo..." : "Use sample scene (Demo, precomputed)"}
          </button>
        </div>

        <p className="hint">
          <strong>Demo scene, precomputed:</strong> opens an instant sample scan without waiting.
          For your own 20&ndash;30 s video, move slowly with steady overlap across textured
          surfaces (CPU processing takes ~1&ndash;2 min in dev mode, 5&ndash;15 min in full mode).
        </p>
      </section>
    </main>
  );
};
