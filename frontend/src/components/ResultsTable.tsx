import type { ModelResult } from "../types";
import { fmt, pct } from "./ui";

export default function ResultsTable({ models }: { models: ModelResult[] }) {
  const th = "px-3 py-2 text-left text-xs font-semibold uppercase tracking-wide text-slate-500";
  return (
    <div className="overflow-x-auto">
      <table className="min-w-full divide-y divide-slate-200 text-sm">
        <thead className="bg-slate-50">
          <tr>
            <th className={th}>Model</th><th className={th}>Accuracy</th><th className={th}>Precision</th>
            <th className={th}>Recall</th><th className={th}>F1-score</th>
            <th className={th}>Training time (s)</th><th className={th}>Prediction time (s)</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-100">
          {models.map((m) => (
            <tr key={m.key} className={m.key === "hard_voting_ensemble" ? "bg-blue-50/50 font-medium" : ""}>
              <td className="px-3 py-2">{m.model}</td>
              <td className="px-3 py-2">{pct(m.accuracy)}</td>
              <td className="px-3 py-2">{pct(m.precision)}</td>
              <td className="px-3 py-2">{pct(m.recall)}</td>
              <td className="px-3 py-2">{pct(m.f1_score)}</td>
              <td className="px-3 py-2">{fmt(m.training_time_s, 3)}</td>
              <td className="px-3 py-2">{fmt(m.prediction_time_s, 4)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-2 text-xs text-slate-500">Precision, recall and F1 are computed with Phishing as the positive class. Prediction time is for the whole held-out test set.</p>
    </div>
  );
}
