import { useEffect, useRef, useState } from "react";
import ResultsTable from "../components/ResultsTable";
import { Badge, Button, Card, ErrorBox, Notice, PageHeader, Spinner, Stat } from "../components/ui";
import { useAsync } from "../hooks/useAsync";
import { ApiError, getDatasetInfo, getTrainStatus, trainModels } from "../services/api";
import type { TrainResponse } from "../types";

export default function TrainingPage() {
  const ds = useAsync(getDatasetInfo);
  const [running, setRunning] = useState(false);
  const [stage, setStage] = useState<string | null>(null);
  const [result, setResult] = useState<TrainResponse | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const timer = useRef<number | undefined>(undefined);

  useEffect(() => () => window.clearInterval(timer.current), []);

  async function start() {
    setRunning(true); setError(null); setResult(null); setStage("Starting…");
    // Poll the REAL backend stage (no fake percentages).
    timer.current = window.setInterval(async () => {
      try { setStage((await getTrainStatus()).stage); } catch { /* ignore transient poll errors */ }
    }, 600);
    try {
      setResult(await trainModels());
      ds.reload();
    } catch (e) {
      setError(e as ApiError);
    } finally {
      window.clearInterval(timer.current);
      setRunning(false);
    }
  }

  const missing = ds.data && !ds.data.dataset_available;
  return (
    <>
      <PageHeader title="Model Training"
        subtitle="Validates the dataset, splits 80/20 (stratified, random_state=42), selects 20 features with Mutual Information, then trains and evaluates all four models. Training is only run when you request it." />
      <div className="space-y-6">
        {missing && <Notice>Dataset not found. Place <code>Training Dataset.arff</code> at <code>{ds.data?.expected_location}</code> and reload this page.</Notice>}
        {ds.data?.models_trained && !result && <Notice tone="blue">Trained models already exist. Training again will replace them.</Notice>}
        <Card>
          <div className="flex flex-wrap items-center gap-4">
            <Button onClick={start} disabled={running || !!missing || ds.loading}>{running ? "Training…" : "Train Models"}</Button>
            {running && <Spinner label={stage ?? "Processing…"} />}
          </div>
          {running && <p className="mt-3 text-xs text-slate-500">Current backend stage shown above. KNN/Random Forest training can take a few seconds.</p>}
        </Card>
        {error && <ErrorBox error={error} />}
        {result && (
          <>
            <Notice tone="blue">{result.message} (total {result.total_seconds.toFixed(2)} s)</Notice>
            <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
              <Stat label="Total records" value={result.n_records} />
              <Stat label="Training records" value={result.n_train} hint="80%" />
              <Stat label="Testing records" value={result.n_test} hint="20%" />
              <Stat label="Features" value={`${result.n_original_features} → ${result.n_selected_features}`} />
            </div>
            <Card title="Trained models">
              <div className="flex flex-wrap gap-2">{result.models.map((m) => <Badge key={m.key} tone="blue">{m.name}</Badge>)}</div>
            </Card>
            <Card title="Results on the held-out test set"><ResultsTable models={result.results} /></Card>
            <Card title={`Selected ${result.n_selected_features} features`}>
              <ol className="grid gap-x-6 gap-y-1 text-sm sm:grid-cols-2 lg:grid-cols-3">
                {result.selected_features.map((f, i) => <li key={f}><span className="mr-2 text-xs text-slate-400">{i + 1}.</span><span className="font-mono">{f}</span></li>)}
              </ol>
            </Card>
          </>
        )}
      </div>
    </>
  );
}
