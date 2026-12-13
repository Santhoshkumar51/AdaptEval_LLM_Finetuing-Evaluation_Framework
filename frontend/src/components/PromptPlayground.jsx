import { useState } from "react";
import { generateComparison } from "../api/adapteval";

/*
  Try your own prompt on the baseline and the fine-tuned model.
*/

const MAX_CHARS = 2000;

function extractInstruction(text = "") {
  const m = text.match(
    /###\s*Instruction:\s*([\s\S]*?)\s*(?:###\s*Response:|$)/i
  );
  return (m ? m[1] : text).trim();
}

export default function PromptPlayground({ jobId, samples = [] }) {

  const [prompt, setPrompt] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [result, setResult] = useState(null);

  async function run() {

    const text = prompt.trim();

    if (!text || loading) return;

    setLoading(true);
    setError(null);

    try {
      setResult(await generateComparison(jobId, text));
    } catch (err) {
      setError(err.message || "Generation failed.");
    } finally {
      setLoading(false);
    }
  }

  function handleKeyDown(e) {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      run();
    }
  }

  function useTestQuestion() {
    if (samples.length === 0) return;
    const pick = samples[Math.floor(Math.random() * samples.length)];
    setPrompt(extractInstruction(pick.input).slice(0, MAX_CHARS));
  }

  return (
    <div>

      <textarea
        className="playground-input"
        value={prompt}
        onChange={(e) => setPrompt(e.target.value.slice(0, MAX_CHARS))}
        onKeyDown={handleKeyDown}
        placeholder="Type a question from your domain…"
        rows={4}
        aria-label="Prompt"
      />

      <div className="playground-actions">

        <div className="playground-actions-left">

          <button
            type="button"
            className="btn btn-primary btn-auto"
            onClick={run}
            disabled={loading || !prompt.trim()}
          >
            {loading ? (
              <>
                <span className="spinner" />
                Generating…
              </>
            ) : (
              "Compare answers"
            )}
          </button>

          {samples.length > 0 && (
            <button
              type="button"
              className="btn btn-outline"
              onClick={useTestQuestion}
              disabled={loading}
              style={{ fontSize: 12, padding: "9px 14px" }}
            >
              Use a test-set question
            </button>
          )}

        </div>

        <span className="playground-count">
          {prompt.length}/{MAX_CHARS} · Ctrl+Enter to run
        </span>

      </div>

      {loading && (
        <div className="playground-hint" style={{ marginTop: -6, marginBottom: 14 }}>
          The first request loads the model onto the GPU and can take a minute.
        </div>
      )}

      {error && <div className="playground-error">{error}</div>}

      {result && (
        <div className="output-grid">

          <div className="output-panel">
            <div className="output-head">
              <span className="output-title">Baseline model</span>
              <span className="badge badge-blue">
                {result.baseline_latency_s.toFixed(1)}s
              </span>
            </div>
            <div className="output-text">
              {result.baseline_output || <em style={{ opacity: 0.4 }}>No output</em>}
            </div>
          </div>

          <div className="output-panel output-panel-tuned">
            <div className="output-head">
              <span className="output-title">Fine-tuned model</span>
              <span className="badge badge-green">
                {result.finetuned_latency_s.toFixed(1)}s
              </span>
            </div>
            <div className="output-text">
              {result.finetuned_output || <em style={{ opacity: 0.4 }}>No output</em>}
            </div>
          </div>

        </div>
      )}

    </div>
  );
}