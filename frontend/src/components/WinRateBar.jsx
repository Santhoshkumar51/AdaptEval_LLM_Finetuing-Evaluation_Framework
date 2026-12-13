/*
  Per-sample win / tie / loss split (by ROUGE-L, fine-tuned vs baseline).
*/

export default function WinRateBar({ winStats }) {

  if (!winStats || !winStats.n) {
    return (
      <div className="empty-state">
        Win-rate statistics appear after evaluation completes.
      </div>
    );
  }

  const pct = (x) => `${(x * 100).toFixed(1)}%`;

  const segments = [
    {
      key: "win",
      label: "Fine-tuned wins",
      count: winStats.wins,
      rate: winStats.win_rate,
      color: "var(--accent)",
    },
    {
      key: "tie",
      label: "Ties",
      count: winStats.ties,
      rate: winStats.tie_rate,
      color: "#50627e",
    },
    {
      key: "loss",
      label: "Baseline wins",
      count: winStats.losses,
      rate: winStats.loss_rate,
      color: "var(--error)",
    },
  ];

  return (
    <div>

      <div className="winrate-summary">
        <strong>{pct(winStats.win_rate)}</strong>
        {" "}of {winStats.n} test samples scored higher with the
        fine-tuned model (ROUGE-L).
      </div>

      <div
        className="winrate-bar"
        role="img"
        aria-label={`Win ${pct(winStats.win_rate)}, tie ${pct(winStats.tie_rate)}, loss ${pct(winStats.loss_rate)}`}
      >
        {segments.map((s) => (
          <div
            key={s.key}
            className={`winrate-seg winrate-${s.key}`}
            style={{ width: `${s.rate * 100}%` }}
            title={`${s.label}: ${s.count} (${pct(s.rate)})`}
          />
        ))}
      </div>

      <div className="winrate-stats">
        {segments.map((s) => (
          <div className="efficiency-stat" key={s.key}>

            <div className="metric-label winrate-stat-label">
              <i
                className="legend-dot"
                style={{ background: s.color }}
              />
              {s.label}
            </div>

            <div className="efficiency-value">
              {s.count}
              <span
                style={{
                  color: "var(--text-muted)",
                  fontSize: 11,
                  marginLeft: 6,
                }}
              >
                {pct(s.rate)}
              </span>
            </div>

          </div>
        ))}
      </div>

    </div>
  );
}