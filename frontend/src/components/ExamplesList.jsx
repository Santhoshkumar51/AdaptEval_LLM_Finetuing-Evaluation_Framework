import { useState } from "react";

/*
  Best / worst examples: where fine-tuning improved ROUGE-L the most,
  and where it made things worse.
*/

function extractInstruction(text = "") {
  const m = text.match(
    /###\s*Instruction:\s*([\s\S]*?)\s*(?:###\s*Response:|$)/i
  );
  return (m ? m[1] : text).trim();
}

function ExampleItem({ ex, open, onToggle }) {

  const positive = ex.delta >= 0;

  return (
    <div className="example-item">

      <button
        type="button"
        className="example-head"
        onClick={onToggle}
        aria-expanded={open}
      >
        <span className="mono example-index">#{ex.index + 1}</span>

        <span className="example-title">
          {extractInstruction(ex.input)}
        </span>

        <span className="mono example-scores">
          {ex.baseline_score.toFixed(2)} → {ex.finetuned_score.toFixed(2)}
        </span>

        <span className={`badge ${positive ? "badge-green" : "badge-red"}`}>
          {positive ? "+" : "-"}{Math.abs(ex.delta).toFixed(2)}
        </span>

        <span className="example-chevron">{open ? "−" : "+"}</span>
      </button>

      {open && (
        <div className="example-body">

          <div className="prompt-block">
            <div className="block-title">Input prompt</div>
            <div className="block-text mono">
              {extractInstruction(ex.input)}
            </div>
          </div>

          <div className="output-grid">

            <div className="output-panel">
              <div className="output-head">
                <span className="output-title">Baseline model</span>
                <span className="badge badge-blue">
                  {ex.baseline_score.toFixed(3)}
                </span>
              </div>
              <div className="output-text">
                {ex.baseline_output || <em style={{ opacity: 0.4 }}>No output</em>}
              </div>
            </div>

            <div className="output-panel output-panel-tuned">
              <div className="output-head">
                <span className="output-title">Fine-tuned model</span>
                <span className="badge badge-green">
                  {ex.finetuned_score.toFixed(3)}
                </span>
              </div>
              <div className="output-text">
                {ex.finetuned_output || <em style={{ opacity: 0.4 }}>No output</em>}
              </div>
            </div>

          </div>

          {ex.reference && (
            <div className="prompt-block prompt-block-ref">
              <div className="block-title">Reference answer</div>
              <div className="block-text">{ex.reference}</div>
            </div>
          )}

        </div>
      )}

    </div>
  );
}

export default function ExamplesList({ examples }) {

  const [tab, setTab] = useState("best");
  const [openIdx, setOpenIdx] = useState(0);

  const best = examples?.best ?? [];
  const worst = examples?.worst ?? [];

  if (best.length === 0 && worst.length === 0) {
    return (
      <div className="empty-state">
        Best and worst examples appear after evaluation completes.
      </div>
    );
  }

  const list = tab === "best" ? best : worst;

  function switchTab(next) {
    setTab(next);
    setOpenIdx(0);
  }

  return (
    <div>

      <div className="seg" role="tablist">
        <button
          type="button"
          role="tab"
          aria-selected={tab === "best"}
          className={tab === "best" ? "active" : ""}
          onClick={() => switchTab("best")}
        >
          Largest gains ({best.length})
        </button>

        <button
          type="button"
          role="tab"
          aria-selected={tab === "worst"}
          className={tab === "worst" ? "active" : ""}
          onClick={() => switchTab("worst")}
        >
          Largest regressions ({worst.length})
        </button>
      </div>

      {list.length === 0 ? (
        <div className="empty-state" style={{ marginTop: 16 }}>
          {tab === "worst"
            ? "No test sample got worse after fine-tuning."
            : "No test sample improved after fine-tuning."}
        </div>
      ) : (
        <div className="example-list">
          {list.map((ex, i) => (
            <ExampleItem
              key={`${tab}-${ex.index}`}
              ex={ex}
              open={openIdx === i}
              onToggle={() => setOpenIdx(openIdx === i ? -1 : i)}
            />
          ))}
        </div>
      )}

    </div>
  );
}