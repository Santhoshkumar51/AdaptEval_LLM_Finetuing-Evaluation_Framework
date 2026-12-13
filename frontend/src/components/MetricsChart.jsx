import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from "recharts";

/*
  Grouped bar chart of the 0–1 scored metrics (ROUGE-1/2/L, BERTScore).
  Perplexity is excluded because it is on a different scale.
*/

export default function MetricsChart({ baseline, finetuned }) {
  const defs = [
    ["ROUGE-1", "rouge_1"],
    ["ROUGE-2", "rouge_2"],
    ["ROUGE-L", "rouge_l"],
    ["BERTScore", "bertscore_f1"],
  ];

  const data = defs
    .filter(
      ([, key]) =>
        typeof baseline[key] === "number" &&
        typeof finetuned[key] === "number"
    )
    .map(([label, key]) => ({
      metric: label,
      Baseline: baseline[key],
      "Fine-tuned": finetuned[key],
    }));

  if (data.length === 0) return null;

  return (
    <div>
      <div className="chart-title">Score comparison</div>

      <div className="chart-box">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart
            data={data}
            margin={{ top: 4, right: 12, left: -10, bottom: 0 }}
            barGap={4}
          >
            <CartesianGrid
              strokeDasharray="3 3"
              stroke="rgba(255,255,255,0.04)"
              vertical={false}
            />
            <XAxis
              dataKey="metric"
              tick={{ fill: "#8b9ab8", fontSize: 11 }}
              axisLine={false}
              tickLine={false}
            />
            <YAxis
              domain={[0, 1]}
              tick={{ fill: "#8b9ab8", fontSize: 11 }}
              axisLine={false}
              tickLine={false}
              tickFormatter={(v) => v.toFixed(1)}
            />
            <Tooltip
              cursor={{ fill: "rgba(255,255,255,0.03)" }}
              contentStyle={{
                background: "#1a2236",
                border: "1px solid rgba(255,255,255,0.07)",
                borderRadius: 8,
                fontSize: 12,
              }}
              labelStyle={{ color: "#f0f4ff", marginBottom: 4 }}
              itemStyle={{ color: "#8b9ab8" }}
              formatter={(value) => value.toFixed(4)}
            />
            <Legend
              wrapperStyle={{
                fontSize: 12,
                color: "#8b9ab8",
                paddingTop: 8,
              }}
            />
            <Bar
              dataKey="Baseline"
              fill="#50627e"
              radius={[3, 3, 0, 0]}
              maxBarSize={36}
            />
            <Bar
              dataKey="Fine-tuned"
              fill="#00d4aa"
              radius={[3, 3, 0, 0]}
              maxBarSize={36}
            />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}