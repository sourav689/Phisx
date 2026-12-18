import { Link } from "react-router-dom";
import ConfusionMatrixView from "../components/ConfusionMatrixView";
import MetricChart from "../components/MetricChart";
import ResultsTable from "../components/ResultsTable";
import { Card, ErrorBox, Notice, PageHeader, Spinner } from "../components/ui";
import { useAsync } from "../hooks/useAsync";
import { getEvaluation } from "../services/api";

export default function EvaluationPage() {
  const { data, error, loading } = useAsync(getEvaluation);
  return (
    <>
      <PageHeader title="Model Evaluation" subtitle="Metrics computed on the held-out 20% test set. Phishing is the positive class." />
      {loading && <Spinner />}
      {error?.status === 404 && <Notice>Models not trained yet. Please train the models first. <Link className="font-semibold underline" to="/training">Go to Model Training</Link></Notice>}
      {error && error.status !== 404 && <ErrorBox error={error} />}
      {data && (
        <div className="space-y-6">
          <p className="text-xs text-slate-500">Trained {new Date(data.trained_at).toLocaleString()} · {data.n_train} training / {data.n_test} test records · {data.n_selected_features} selected features</p>
          <Card title="Model comparison"><ResultsTable models={data.models} /></Card>
          <div className="grid gap-6 md:grid-cols-2">
            <MetricChart title="Accuracy" models={data.models} field="accuracy" zoomUnit />
            <MetricChart title="Precision (Phishing)" models={data.models} field="precision" zoomUnit />
            <MetricChart title="Recall (Phishing)" models={data.models} field="recall" zoomUnit />
            <MetricChart title="F1-score (Phishing)" models={data.models} field="f1_score" zoomUnit />
            <MetricChart title="Training time (seconds)" models={data.models} field="training_time_s" decimals={3} unit=" s" />
            <MetricChart title="Prediction time (seconds, full test set)" models={data.models} field="prediction_time_s" decimals={4} unit=" s" />
          </div>
          <h2 className="text-lg font-semibold text-navy-900">Confusion matrices</h2>
          <div className="grid gap-6 md:grid-cols-2">{data.models.map((m) => <ConfusionMatrixView key={m.key} model={m} />)}</div>
        </div>
      )}
    </>
  );
}
