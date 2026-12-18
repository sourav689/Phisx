import { FormEvent, useState } from "react";
import { Link } from "react-router-dom";
import { Badge, Button, Card, ErrorBox, Notice, PageHeader, Spinner, Verdict } from "../components/ui";
import { useAsync } from "../hooks/useAsync";
import { ApiError, getFeatures, getHealth, predictSingle } from "../services/api";
import type { ModelKey, PredictResponse } from "../types";

const MODELS: [ModelKey, string][] = [
  ["decision_tree", "Decision Tree"], ["random_forest", "Random Forest"],
  ["knn", "KNN"], ["hard_voting_ensemble", "Hard Voting Ensemble"],
];

export default function PredictionPage() {
  const feats = useAsync(getFeatures);
  const health = useAsync(getHealth);
  const [values, setValues] = useState<Record<string, string>>({});
  const [touched, setTouched] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<ApiError | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);

  const list = feats.data?.original_features ?? [];
  const missing = list.filter((f) => values[f.name] === undefined || values[f.name] === "");

  async function submit(e: FormEvent) {
    e.preventDefault();
    setTouched(true); setError(null); setResult(null);
    if (missing.length) return;
    setBusy(true);
    try {
      setResult(await predictSingle(Object.fromEntries(list.map((f) => [f.name, Number(values[f.name])]))));
    } catch (err) { setError(err as ApiError); } finally { setBusy(false); }
  }

  return (
    <>
      <PageHeader title="Individual Prediction (Feature-Based)"
        subtitle="Enter the 30 pre-extracted dataset feature values. The trained models classify these features — they do not accept a raw URL." />
      <div className="space-y-6">
        <Notice tone="blue">
          Raw URL analysis is <strong>not implemented</strong>: several features need DNS, WHOIS, traffic or reputation data that this project does not collect, and no values are guessed from a URL.
        </Notice>
        {health.data && !health.data.models_loaded && <Notice>Models not trained yet. Please train the models first. <Link to="/training" className="font-semibold underline">Go to Model Training</Link></Notice>}
        {feats.loading && <Spinner />}
        {feats.error && <ErrorBox error={feats.error} />}
        {list.length > 0 && (
          <form onSubmit={submit} className="space-y-6" noValidate>
            <Card title={`Features (${list.length})`}>
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                {list.map((f) => {
                  const empty = touched && (values[f.name] ?? "") === "";
                  return (
                    <label key={f.name} className="block text-sm">
                      <span className="flex items-center gap-2 font-mono text-xs text-slate-700">
                        {f.name}{f.selected && <Badge tone="blue">used</Badge>}
                      </span>
                      <select value={values[f.name] ?? ""} onChange={(e) => setValues({ ...values, [f.name]: e.target.value })}
                        className={`mt-1 w-full rounded-lg border bg-white px-3 py-2 ${empty ? "border-red-400" : "border-slate-300"}`}>
                        <option value="">Select value…</option>
                        {(f.allowed_values ?? []).map((v) => <option key={v} value={v}>{v}</option>)}
                      </select>
                      {empty && <span className="text-xs text-red-600">Required</span>}
                    </label>
                  );
                })}
              </div>
              <p className="mt-4 text-xs text-slate-500">All 30 fields are required. Allowed values are read from the dataset's ARFF header; their meanings are not documented in the file. "used" marks the 20 features chosen by Mutual Information (shown once models are trained).</p>
            </Card>
            {touched && missing.length > 0 && <ErrorBox error={`${missing.length} required field(s) are empty.`} />}
            <div className="flex gap-3">
              <Button type="submit" disabled={busy}>{busy ? "Predicting…" : "Predict"}</Button>
              <Button type="button" variant="secondary" onClick={() => { setValues({}); setResult(null); setError(null); setTouched(false); }}>Clear</Button>
            </div>
          </form>
        )}
        {error && <ErrorBox error={error} />}
        {result && (
          <Card title="Prediction result">
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              {MODELS.map(([k, name]) => (
                <div key={k} className="rounded-lg border border-slate-200 p-3">
                  <div className="text-xs text-slate-500">{name}</div>
                  <div className="mt-1"><Verdict label={result.predictions[k]} /></div>
                </div>
              ))}
            </div>
            <div className={`mt-5 rounded-xl border-2 p-5 text-center ${result.final_prediction === "Phishing" ? "border-red-300 bg-red-50" : "border-emerald-300 bg-emerald-50"}`}>
              <div className="text-xs uppercase tracking-wide text-slate-500">Final classification</div>
              <div className={`mt-1 text-3xl font-bold ${result.final_prediction === "Phishing" ? "text-red-700" : "text-emerald-700"}`}>{result.final_prediction}</div>
            </div>
            <p className="mt-3 text-xs text-slate-500">The final classification is the output of the Hard Voting Ensemble (majority vote of Decision Tree, Random Forest and KNN). Hard voting produces a class label, so no confidence percentage is shown.</p>
          </Card>
        )}
      </div>
    </>
  );
}
