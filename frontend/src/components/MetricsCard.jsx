import MetricsChart from "./MetricsChart";

/*
  Performance comparison.

  Metrics: ROUGE-L, Perplexity, ROUGE-1, ROUGE-2, BERTScore (when present).
  Each panel shows the paired-bootstrap 95% CI of the improvement.
  Accuracy/F1 are intentionally not shown.
*/

const isNum = (v) => typeof v === "number" && Number.isFinite(v);

function signed(value, digits = 4) {
  if (!isNum(value)) return "—";
  return `${value >= 0 ? "+" : "-"}${Math.abs(value).toFixed(digits)}`;
}

export default function MetricsCard({
  baseline,
  finetuned,
  improvement,
  adapter,
  confidenceIntervals = {},
}) {

  const metrics = [
    {
      key: "rouge_l",
      label: "ROUGE-L",
      description: "Longest-common-subsequence overlap",
      base: baseline.rouge_l,
      tuned: finetuned.rouge_l,
      delta: improvement.rouge_l_delta,
    },
    {
      key: "perplexity",
      label: "Perplexity",
      description: "Lower indicates better sequence likelihood",
      base: baseline.perplexity,
      tuned: finetuned.perplexity,
      delta: improvement.perplexity_delta, // baseline − fine-tuned
      lowerIsBetter: true,
    },
    {
      key: "rouge_1",
      label: "ROUGE-1",
      description: "Unigram overlap with the reference",
      base: baseline.rouge_1,
      tuned: finetuned.rouge_1,
      delta: improvement.rouge_1_delta,
    },
    {
      key: "rouge_2",
      label: "ROUGE-2",
      description: "Bigram overlap with the reference",
      base: baseline.rouge_2,
      tuned: finetuned.rouge_2,
      delta: improvement.rouge_2_delta,
    },
    {
      key: "bertscore_f1",
      label: "BERTScore F1",
      description: "Semantic similarity to the reference",
      base: baseline.bertscore_f1,
      tuned: finetuned.bertscore_f1,
      delta: improvement.bertscore_delta,
    },
  ].filter((m) => isNum(m.base) && isNum(m.tuned));

  function deltaText(m) {
    const d = isNum(m.delta) ? m.delta : m.tuned - m.base;

    if (m.lowerIsBetter) {
      // perplexity_delta is a reduction: positive = better
      return d >= 0
        ? `-${d.toFixed(4)}`
        : `+${Math.abs(d).toFixed(4)}`;
    }

    return signed(d);
  }

  function improved(m) {
    const d = isNum(m.delta) ? m.delta : m.tuned - m.base;
    return d >= 0;
  }

  const latencyAvailable =
    isNum(baseline.avg_latency_s) && isNum(finetuned.avg_latency_s);

  const efficiency = [
    {
      label: "Adapter artifact",
      value: `${adapter.size_mb.toFixed(1)} MB`,
    },
    {
      label: "Trainable parameters",
      value: `${adapter.trained_params_pct.toFixed(3)}%`,
    },
    {
      label: "Training time",
      value: `${adapter.training_time_mins.toFixed(1)} min`,
    },
  ];

  if (latencyAvailable) {
    efficiency.push({
      label: "Avg latency / sample",
      value: `${baseline.avg_latency_s.toFixed(2)}s → ${finetuned.avg_latency_s.toFixed(2)}s`,
    });
  }

  return (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        gap: 24,
      }}
    >

      {/* Grouped bar chart */}

      <MetricsChart baseline={baseline} finetuned={finetuned} />


      {/* Metric panels */}

      <div className="metric-grid">

        {metrics.map((metric, i) => {

          const max = Math.max(metric.base, metric.tuned, 0.0001);

          const ci = confidenceIntervals[metric.key];

          const digits = metric.key === "perplexity" ? 2 : 4;

          const isLastOdd =
            i === metrics.length - 1 && metrics.length % 2 === 1;

          return (
            <div
              className={`metric-panel${isLastOdd ? " metric-panel-wide" : ""}`}
              key={metric.key}
            >

              <div className="metric-panel-head">

                <div>
                  <div className="metric-title">{metric.label}</div>
                  <div className="metric-description">
                    {metric.description}
                  </div>
                </div>

                <span
                  className={`metric-delta${improved(metric) ? "" : " metric-delta-bad"}`}
                >
                  {deltaText(metric)}
                </span>

              </div>


              <div className="metric-values">

                <div>
                  <div className="metric-label">Baseline</div>
                  <div className="metric-value metric-value-muted">
                    {metric.base.toFixed(4)}
                  </div>
                </div>

                <div style={{ textAlign: "right" }}>
                  <div className="metric-label">Fine-tuned</div>
                  <div className="metric-value">
                    {metric.tuned.toFixed(4)}
                  </div>
                </div>

              </div>


              <div className="metric-bars">

                <div className="metric-bar-row">
                  <span className="metric-bar-label">Base</span>
                  <div className="metric-bar-track">
                    <div
                      className="metric-bar baseline-bar"
                      style={{
                        width: `${Math.max((metric.base / max) * 100, 2)}%`,
                      }}
                    />
                  </div>
                </div>

                <div className="metric-bar-row">
                  <span className="metric-bar-label">Tuned</span>
                  <div className="metric-bar-track">
                    <div
                      className="metric-bar tuned-bar"
                      style={{
                        width: `${Math.max((metric.tuned / max) * 100, 2)}%`,
                      }}
                    />
                  </div>
                </div>

              </div>


              {ci && (
                <div className="metric-ci">

                  <div>
                    <div className="metric-label">
                      95% CI · improvement
                    </div>
                    <div className="metric-ci-value">
                      {signed(ci.mean_delta, digits)}
                      {" "}[{signed(ci.ci_low, digits)},{" "}
                      {signed(ci.ci_high, digits)}]
                    </div>
                  </div>

                  <span
                    className={`badge ${ci.significant ? "badge-green" : "badge-yellow"}`}
                  >
                    {ci.significant ? "significant" : "not significant"}
                  </span>

                </div>
              )}

            </div>
          );
        })}

      </div>


      {/* Efficiency */}

      <div className="efficiency-grid efficiency-grid-auto">

        {efficiency.map((stat) => (
          <div className="efficiency-stat" key={stat.label}>
            <div className="metric-label">{stat.label}</div>
            <div className="efficiency-value">{stat.value}</div>
          </div>
        ))}

      </div>


      {/* Evaluation note */}

      <div className="evaluation-note">

        <span className="evaluation-note-icon">i</span>

        <div>

          <strong>Evaluation note</strong>

          <span>
            ROUGE measures lexical overlap with the reference, BERTScore
            measures semantic similarity, and perplexity measures prediction
            likelihood. Confidence intervals come from a paired bootstrap
            over test samples. These metrics do not directly establish
            medical factuality or clinical reliability.
          </span>

        </div>

      </div>

    </div>
  );
}