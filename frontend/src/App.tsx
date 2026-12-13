import React from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { JobPage } from "./pages/JobPage";
import { UploadPage } from "./pages/UploadPage";

export const App: React.FC = () => {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<UploadPage />} />
        <Route path="/job/:id" element={<JobPage />} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  );
};

export default App;
