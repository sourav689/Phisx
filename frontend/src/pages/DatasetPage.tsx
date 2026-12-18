import { Badge, Button, Card, ErrorBox, Notice, PageHeader, Spinner, Stat } from "../components/ui";
import { useAsync } from "../hooks/useAsync";
import { getDatasetInfo } from "../services/api";

export default function DatasetPage() {
  const { data, error, loading, reload } = useAsync(getDatasetInfo);
  return (
    <>
      <PageHeader title="Dataset Management" subtitle="UCI Phishing Websites Dataset (ARFF). The file is read directly and never modified."
        action={<Button variant="secondary" onClick={reload} disabled={loading}>Refresh dataset information</Button>} />
      {loading && <Spinner />}
      {error && <ErrorBox error={error} />}
      {data && (
        <div className="space-y-6">
          <Card title="Dataset file">
            <div className="flex flex-wrap items-center gap-3 text-sm">
              <span className="font-mono">{data.filename}</span>
              <Badge tone={data.dataset_available ? "green" : "red"}>{data.dataset_available ? "Available" : "Not found"}</Badge>
              {data.dataset_available && <Badge tone={data.valid ? "green" : "red"}>{data.valid ? "Validation passed" : "Validation failed"}</Badge>}
            </div>
            <div className="mt-4 text-sm text-slate-700">
              <p className="font-medium">How to place the dataset</p>
              <ol className="mt-1 list-decimal space-y-1 pl-5">
                <li>Download <code>Training Dataset.arff</code> from the UCI repository (dataset 327, Phishing Websites).</li>
                <li>Copy that <strong>file</strong> (not a folder) to <code className="rounded bg-slate-100 px-1">{data.expected_location}</code>.</li>
                <li>Click <em>Refresh dataset information</em>.</li>
              </ol>
            </div>
            {data.message && !data.dataset_available && <div className="mt-4"><Notice>{data.message}</Notice></div>}
            {data.validation_errors && data.validation_errors.length > 0 && (
              <div className="mt-4"><ErrorBox error="Dataset validation problems:" />
                <ul className="mt-2 list-disc pl-5 text-sm text-red-700">{data.validation_errors.map((e, i) => <li key={i}>{e}</li>)}</ul></div>
            )}
          </Card>

          {data.dataset_available && data.n_records !== undefined && (
            <>
              <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
                <Stat label="Total records" value={data.n_records} />
                <Stat label="Total features" value={data.n_features} />
                <Stat label="Target column" value={data.target_column} />
                <Stat label="Missing values" value={data.missing_values} />
                <Stat label="Phishing records" value={data.class_distribution?.phishing} hint="Original label −1" />
                <Stat label="Legitimate records" value={data.class_distribution?.legitimate} hint="Original label +1" />
                <Stat label="Duplicate records" value={data.duplicate_records} hint="Reported only; not removed" />
                <Stat label="Invalid values" value={data.invalid_values} />
              </div>
              <Card title={`Feature names (${data.feature_names?.length ?? 0})`}>
                <div className="grid gap-x-6 gap-y-1 text-sm sm:grid-cols-2 lg:grid-cols-3">
                  {data.feature_names?.map((f, i) => (
                    <div key={f} className="flex items-center gap-2 py-0.5">
                      <span className="w-6 text-right text-xs text-slate-400">{i + 1}</span>
                      <span className="font-mono">{f}</span>
                      {data.selected_features.includes(f) && <Badge tone="blue">selected</Badge>}
                    </div>
                  ))}
                </div>
              </Card>
            </>
          )}
        </div>
      )}
    </>
  );
}
