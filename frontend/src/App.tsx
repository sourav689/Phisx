import { Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import Dashboard from "./pages/Dashboard";
import DatasetPage from "./pages/DatasetPage";
import TrainingPage from "./pages/TrainingPage";
import EvaluationPage from "./pages/EvaluationPage";
import PredictionPage from "./pages/PredictionPage";
import BatchPage from "./pages/BatchPage";
import AboutPage from "./pages/AboutPage";

export default function App() {
  return (
    <Routes>
      <Route element={<Layout />}>
        <Route index element={<Dashboard />} />
        <Route path="dataset" element={<DatasetPage />} />
        <Route path="training" element={<TrainingPage />} />
        <Route path="evaluation" element={<EvaluationPage />} />
        <Route path="predict" element={<PredictionPage />} />
        <Route path="batch" element={<BatchPage />} />
        <Route path="about" element={<AboutPage />} />
        <Route path="*" element={<div className="text-slate-600">Page not found.</div>} />
      </Route>
    </Routes>
  );
}
