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
  Distribution of per-sample ROUGE-L scores for both models.
*/

export default function ScoreHistogram({ bins = [] }) {

  if (!bins || bins.length === 0) {
    return (
      <div className="empty-state">
        The score distribution appears after evaluation completes.
      </div>
    );
  }

  return (
    <div className="chart-box">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart
          data={bins}
          margin={{ top: 4, right: 12, left: -10, bottom: 0 }}
          barGap={2}
        >
          <CartesianGrid
            strokeDasharray="3 3"
            stroke="rgba(255,255,255,0.04)"
            vertical={false}
          />
          <XAxis
            dataKey="label"
            tick={{ fill: "#8b9ab8", fontSize: 10 }}
            axisLine={false}
            tickLine={false}
            interval={0}
          />
          <YAxis
            allowDecimals={false}
            tick={{ fill: "#8b9ab8", fontSize: 11 }}
            axisLine={false}
            tickLine={false}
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
            labelFormatter={(label) => `ROUGE-L ${label}`}
            formatter={(value) => `${value} samples`}
          />
          <Legend
            wrapperStyle={{
              fontSize: 12,
              color: "#8b9ab8",
              paddingTop: 8,
            }}
          />
          <Bar
            dataKey="baseline"
            name="Baseline"
            fill="#50627e"
            radius={[3, 3, 0, 0]}
          />
          <Bar
            dataKey="finetuned"
            name="Fine-tuned"
            fill="#00d4aa"
            radius={[3, 3, 0, 0]}
          />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}