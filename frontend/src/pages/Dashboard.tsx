import { Link } from "react-router-dom";
import ResultsTable from "../components/ResultsTable";
import { Badge, Card, ErrorBox, Notice, PageHeader, Spinner, Stat } from "../components/ui";
import { useAsync } from "../hooks/useAsync";
import { getDatasetInfo, getEvaluation, getHealth } from "../services/api";

const modules = [
  ["/dataset", "Dataset", "Inspect the UCI dataset and validation results."],
  ["/training", "Model Training", "Train all four models on the dataset."],
  ["/evaluation", "Model Evaluation", "Compare metrics, charts and confusion matrices."],
  ["/predict", "Individual Prediction", "Classify one record from its 30 features."],
  ["/batch", "Batch Prediction", "Upload a CSV of feature records."],
  ["/about", "About Project", "Methodology and limitations."],
];

export default function Dashboard() {
  const health = useAsync(getHealth);
  const ds = useAsync(getDatasetInfo);
  const ev = useAsync(getEvaluation);
  const trained = health.data?.models_loaded ?? false;

  return (
    <>
      <PageHeader title="PHISH-X Dashboard"
        subtitle="An ensemble machine learning approach (Decision Tree, Random Forest, KNN and a Hard Voting Ensemble) for classifying website records as Phishing or Legitimate." />
      {health.error && <div className="mb-6"><ErrorBox error={health.error} /></div>}

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <Stat label="Backend" value={health.loading ? "…" : health.error ? "Offline" : "Online"} />
        <Stat label="Dataset" value={ds.loading ? "…" : ds.data?.dataset_available ? "Available" : "Missing"} hint={ds.data?.filename} />
        <Stat label="Models" value={health.loading ? "…" : trained ? "Trained" : "Not trained"} />
        <Stat label="Trained models" value={trained ? 4 : 0} />
        <Stat label="Dataset records" value={ds.data?.n_records ?? "—"} />
        <Stat label="Input features" value={ds.data?.n_features ?? "—"} />
        <Stat label="Selected features" value={ds.data?.selected_features?.length ? ds.data.selected_features.length : "—"} />
        <Stat label="Evaluation" value={ev.data ? "Available" : "—"} />
      </div>

      <div className="mt-6 space-y-6">
        {ds.data && !ds.data.dataset_available && (
          <Notice>Dataset not found. Place <code>Training Dataset.arff</code> at <code>{ds.data.expected_location}</code>, then refresh.</Notice>
        )}
        {!health.loading && !health.error && !trained && (
          <Notice>Models not trained yet. Please train the models first. {health.data?.load_error && <span className="block mt-1">{health.data.load_error}</span>} <Link to="/training" className="font-semibold underline">Go to Model Training</Link></Notice>
        )}
        <Card title="Latest model evaluation">
          {ev.loading ? <Spinner /> : ev.data ? (
            <>
              <p className="mb-3 text-xs text-slate-500">Trained {new Date(ev.data.trained_at).toLocaleString()} · {ev.data.n_train} training / {ev.data.n_test} test records</p>
              <ResultsTable models={ev.data.models} />
            </>
          ) : ev.error?.status === 404 ? <p className="text-sm text-slate-600">Models not trained yet. Please train the models first.</p>
            : ev.error && <ErrorBox error={ev.error} />}
        </Card>
        <Card title="Modules">
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {modules.map(([to, name, desc]) => (
              <Link key={to} to={to} className="rounded-lg border border-slate-200 p-4 transition hover:border-blue-400 hover:bg-blue-50/40">
                <div className="font-medium text-navy-800">{name}</div>
                <div className="mt-1 text-xs text-slate-600">{desc}</div>
              </Link>
            ))}
          </div>
        </Card>
        <p className="text-xs text-slate-500"><Badge>Note</Badge> The models classify pre-extracted dataset features, not raw URLs.</p>
      </div>
    </>
  );
}
