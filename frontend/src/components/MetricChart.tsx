import { Bar, BarChart, CartesianGrid, Cell, LabelList, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import type { ModelResult } from "../types";
import { Card } from "./ui";

const COLORS = ["#1e3a8a", "#2563eb", "#60a5fa", "#0f172a"];

interface Props {
  title: string;
  models: ModelResult[];
  field: "accuracy" | "precision" | "recall" | "f1_score" | "training_time_s" | "prediction_time_s";
  decimals?: number;
  unit?: string;
  zoomUnit?: boolean; // zoom y-axis for 0-1 metrics so differences are visible
}

export default function MetricChart({ title, models, field, decimals = 4, unit = "", zoomUnit = false }: Props) {
  const data = models.map((m) => ({ name: m.model, value: m[field] }));
  const min = Math.min(...data.map((d) => d.value));
  const domain: [number | string, number | string] = zoomUnit ? [Math.max(0, Math.floor((min - 0.05) * 20) / 20), 1] : [0, "auto"];
  return (
    <Card title={title}>
      <div className="h-64">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={data} margin={{ top: 20, right: 8, left: 0, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="name" tick={{ fontSize: 11 }} interval={0} />
            <YAxis domain={domain} tick={{ fontSize: 11 }} width={48} />
            <Tooltip formatter={(v: number) => `${v.toFixed(decimals)}${unit}`} />
            <Bar dataKey="value" radius={[4, 4, 0, 0]}>
              {data.map((_, i) => <Cell key={i} fill={COLORS[i % COLORS.length]} />)}
              <LabelList dataKey="value" position="top" formatter={(v: number) => v.toFixed(decimals)} style={{ fontSize: 10 }} />
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </Card>
  );
}
