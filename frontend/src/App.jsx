
import { useState } from "react";
import HomePage from "./pages/HomePage";
import TrainingPage from "./pages/TrainingPage";
import ResultsPage from "./pages/ResultsPage";

const STORAGE_KEY = "adapteval_active_job";

function getSavedJob() {
  try {
    const saved = JSON.parse(localStorage.getItem(STORAGE_KEY));

    if (saved?.jobId && saved?.modelId) {
      return saved;
    }

    return null;
  } catch {
    return null;
  }
}

export default function App() {
  const [savedJob, setSavedJob] = useState(getSavedJob);

  const [screen, setScreen] = useState(
    savedJob ? "training" : "home"
  );

  const [results, setResults] = useState(null);

  function goToTraining(id, model) {
    const job = {
      jobId: id,
      modelId: model,
    };

    localStorage.setItem(STORAGE_KEY, JSON.stringify(job));

    setSavedJob(job);
    setResults(null);
    setScreen("training");
  }

  function goToResults(data) {
    setResults(data);
    setScreen("results");
  }

  function reset() {
    localStorage.removeItem(STORAGE_KEY);

    setSavedJob(null);
    setResults(null);
    setScreen("home");
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <span className="topbar-logo">AdaptEval</span>

        <span className="topbar-sub">
          LoRA Fine-Tuning Platform
        </span>

        {screen !== "home" && (
          <button
            className="btn btn-outline"
            style={{
              marginLeft: "auto",
              padding: "5px 14px",
              fontSize: 12,
            }}
            onClick={reset}
          >
            ← New run
          </button>
        )}
      </header>

      {screen === "home" && (
        <HomePage onSubmit={goToTraining} />
      )}

      {screen === "training" && savedJob && (
        <TrainingPage
          jobId={savedJob.jobId}
          modelId={savedJob.modelId}
          onComplete={goToResults}
        />
      )}

      {screen === "results" && savedJob && (
        <ResultsPage
          results={results}
          modelId={savedJob.modelId}
          jobId={savedJob.jobId}
          onReset={reset}
        />
      )}
    </div>
  );
}
