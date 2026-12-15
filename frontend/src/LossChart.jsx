import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from "recharts";

/*
  Training loss curve.

  Preferred: step-level history (train loss every logging step, eval loss
  at every evaluation step). Falls back to the per-epoch history for old
  results that have no step data.
*/
export default function LossChart({ stepHistory = [], lossHistory = [] }) {

  const useSteps = Array.isArray(stepHistory) && stepHistory.length > 0;
  const data = useSteps ? stepHistory : lossHistory;

  if (!data || data.length === 0) {
    return (
      <div className="empty-state">
        Loss curve will appear here after a real training run.
      </div>
    );
  }

  const xKey = useSteps ? "step" : "epoch";

  return (
    <div style={{ height: 240 }}>
      <ResponsiveContainer width="100%" height="100%">
        <LineChart
          data={data}
          margin={{ top: 4, right: 12, left: -10, bottom: 14 }}
        >
          <CartesianGrid
            strokeDasharray="3 3"
            stroke="rgba(255,255,255,0.04)"
            vertical={false}
          />
          <XAxis
            dataKey={xKey}
            type={useSteps ? "number" : "category"}
            domain={useSteps ? [0, "dataMax"] : undefined}
            allowDecimals={false}
            tick={{ fill: "#8b9ab8", fontSize: 11 }}
            tickCount={7}
            axisLine={false}
            tickLine={false}
            label={{
              value: useSteps ? "Step" : "Epoch",
              position: "insideBottom",
              offset: -8,
              fill: "#5b6982",
              fontSize: 11,
            }}
          />
          <YAxis
            tick={{ fill: "#8b9ab8", fontSize: 11 }}
            axisLine={false}
            tickLine={false}
            tickFormatter={(v) => v.toFixed(2)}
            domain={["auto", "auto"]}
          />
          <Tooltip
            contentStyle={{
              background: "#1a2236",
              border: "1px solid rgba(255,255,255,0.07)",
              borderRadius: 8,
              fontSize: 12,
            }}
            labelStyle={{ color: "#f0f4ff", marginBottom: 4 }}
            itemStyle={{ color: "#8b9ab8" }}
            formatter={(value) =>
              typeof value === "number" ? value.toFixed(4) : "—"
            }
            labelFormatter={(label, payload) => {
              if (!useSteps) return `Epoch ${label}`;
              const epoch = payload?.[0]?.payload?.epoch;
              return epoch != null
                ? `Step ${label} · epoch ${epoch}`
                : `Step ${label}`;
            }}
          />
          <Legend
            verticalAlign="top"
            height={28}
            wrapperStyle={{ fontSize: 12, color: "#8b9ab8" }}
          />
          <Line
            type="monotone"
            dataKey="train_loss"
            name="Train loss"
            stroke="#50627e"
            strokeWidth={2}
            connectNulls
            dot={useSteps ? false : { r: 3, fill: "#50627e" }}
            activeDot={{ r: 5 }}
          />
          <Line
            type="monotone"
            dataKey="eval_loss"
            name="Eval loss"
            stroke="#00d4aa"
            strokeWidth={2}
            connectNulls
            dot={{ r: useSteps ? 4 : 3, fill: "#00d4aa" }}
            activeDot={{ r: 6 }}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}