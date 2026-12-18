import type { ModelResult } from "../types";
import { Card } from "./ui";

export default function ConfusionMatrixView({ model }: { model: ModelResult }) {
  const cm = model.confusion_matrix;
  const max = Math.max(...cm.matrix.flat());
  const cell = (v: number, good: boolean) => (
    <td className="h-20 w-28 text-center text-lg font-semibold"
      style={{ backgroundColor: `rgba(${good ? "37,99,235" : "148,163,184"}, ${0.12 + 0.75 * (v / max)})`, color: v / max > 0.5 ? "#fff" : "#0f172a" }}>
      {v}
    </td>
  );
  return (
    <Card title={model.model}>
      <table className="mx-auto border-separate border-spacing-1 text-xs">
        <thead>
          <tr><th /><th colSpan={2} className="pb-1 font-medium text-slate-500">Predicted</th></tr>
          <tr><th />{cm.labels.map((l) => <th key={l} className="px-2 pb-1 font-medium">{l}</th>)}</tr>
        </thead>
        <tbody>
          <tr><th className="pr-2 text-right font-medium">Actual<br />{cm.labels[0]}</th>{cell(cm.matrix[0][0], true)}{cell(cm.matrix[0][1], false)}</tr>
          <tr><th className="pr-2 text-right font-medium">Actual<br />{cm.labels[1]}</th>{cell(cm.matrix[1][0], false)}{cell(cm.matrix[1][1], true)}</tr>
        </tbody>
      </table>
      <p className="mt-3 text-center text-xs text-slate-500">
        Phishing is the positive class: TP {cm.true_positive_phishing} · FN {cm.false_negative_phishing} · FP {cm.false_positive_phishing} · TN {cm.true_negative_legitimate}
      </p>
    </Card>
  );
}
