import { useRef, useState } from "react";
import { Link } from "react-router-dom";
import { Button, Card, ErrorBox, Notice, PageHeader, Spinner, Stat, Verdict } from "../components/ui";
import { useAsync } from "../hooks/useAsync";
import { ApiError, downloadBatchCsv, getFeatures, getHealth, predictBatch, saveBlob } from "../services/api";
import type { BatchResponse } from "../types";

const MAX_MB = 10;
const SHOW_ROWS = 200;

export default function BatchPage() {
  const feats = useAsync(getFeatures);
  const health = useAsync(getHealth);
  const input = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<ApiError | string | null>(null);
  const [result, setResult] = useState<BatchResponse | null>(null);

  function pick(f: File | null) {
    setResult(null); setError(null); setFile(null);
    if (!f) return;
    if (!f.name.toLowerCase().endsWith(".csv")) return setError("Please choose a .csv file.");
    if (f.size === 0) return setError("The selected file is empty.");
    if (f.size > MAX_MB * 1024 * 1024) return setError(`File is larger than ${MAX_MB} MB.`);
    setFile(f);
  }

  async function run() {
    if (!file) return;
    setBusy(true); setError(null); setResult(null);
    try { setResult(await predictBatch(file)); } catch (e) { setError(e as ApiError); } finally { setBusy(false); }
  }

  async function download() {
    if (!file) return;
    try { saveBlob(await downloadBatchCsv(file), "phishx_predictions.csv"); } catch (e) { setError(e as ApiError); }
  }

  const names = feats.data?.original_features.map((f) => f.name) ?? [];
  return (
    <>
      <PageHeader title="Batch Prediction (CSV)" subtitle="Upload a CSV containing the 30 original dataset feature columns. Column order does not matter; extra columns are ignored." />
      <div className="space-y-6">
        {health.data && !health.data.models_loaded && <Notice>Models not trained yet. Please train the models first. <Link to="/training" className="font-semibold underline">Go to Model Training</Link></Notice>}
        <Card title="Required columns">
          {feats.loading ? <Spinner /> : feats.error ? <ErrorBox error={feats.error} /> : (
            <>
              <p className="mb-2 text-xs text-slate-500">Every value must be one of the allowed values from the dataset (e.g. -1, 0, 1). An optional <code>id</code> or <code>record_id</code> column is used as the Record ID.</p>
              <div className="flex flex-wrap gap-1.5">{names.map((n) => <code key={n} className="rounded bg-slate-100 px-1.5 py-0.5 text-xs">{n}</code>)}</div>
              <a className="mt-3 inline-block text-sm font-medium text-blue-700 underline" href={`${import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000"}/api/batch/template`}>Download CSV header template</a>
            </>
          )}
        </Card>
        <Card title="Upload">
          <input ref={input} type="file" accept=".csv,text/csv" onChange={(e) => pick(e.target.files?.[0] ?? null)}
            className="block w-full text-sm file:mr-3 file:rounded-lg file:border-0 file:bg-blue-50 file:px-4 file:py-2 file:text-sm file:font-medium file:text-blue-700 hover:file:bg-blue-100" />
          {file && <p className="mt-2 text-xs text-slate-500">{file.name} · {(file.size / 1024).toFixed(1)} KB</p>}
          <div className="mt-4 flex flex-wrap items-center gap-3">
            <Button onClick={run} disabled={!file || busy}>{busy ? "Predicting…" : "Predict Batch"}</Button>
            {busy && <Spinner label="Validating and predicting…" />}
          </div>
        </Card>
        {error && <ErrorBox error={error} />}
        {result && (
          <>
            <div className="grid grid-cols-3 gap-4">
              <Stat label="Records" value={result.count} />
              <Stat label="Phishing (ensemble)" value={result.phishing_count} />
              <Stat label="Legitimate (ensemble)" value={result.legitimate_count} />
            </div>
            {result.ignored_columns.length > 0 && <Notice tone="blue">Ignored extra columns: {result.ignored_columns.join(", ")}</Notice>}
            <Card title="Prediction results">
              <div className="mb-3"><Button variant="secondary" onClick={download}>Download results CSV</Button></div>
              <div className="max-h-[28rem] overflow-auto">
                <table className="min-w-full divide-y divide-slate-200 text-sm">
                  <thead className="sticky top-0 bg-slate-50">
                    <tr>{["Record ID", "Decision Tree", "Random Forest", "KNN", "Hard Voting"].map((h) => <th key={h} className="px-3 py-2 text-left text-xs font-semibold uppercase tracking-wide text-slate-500">{h}</th>)}</tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {result.results.slice(0, SHOW_ROWS).map((r, i) => (
                      <tr key={i}>
                        <td className="px-3 py-1.5">{r.record_id}</td>
                        <td className="px-3 py-1.5"><Verdict label={r.decision_tree} /></td>
                        <td className="px-3 py-1.5"><Verdict label={r.random_forest} /></td>
                        <td className="px-3 py-1.5"><Verdict label={r.knn} /></td>
                        <td className="px-3 py-1.5"><Verdict label={r.hard_voting_ensemble} /></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              {result.count > SHOW_ROWS && <p className="mt-2 text-xs text-slate-500">Showing the first {SHOW_ROWS} of {result.count} rows. The downloaded CSV contains all rows.</p>}
            </Card>
          </>
        )}
      </div>
    </>
  );
}
