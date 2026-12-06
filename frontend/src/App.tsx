import { useEffect, useState } from "react";
import {
  getAttention,
  getModelInfo,
  predictNextToken,
  askResearchQuestion,
  type ResearchResponse,
  type AttentionResponse,
  type ModelInfo,
  type PredictionResponse,
} from "./api";
import "./App.css";

type Workspace = "overview" | "prediction" | "attention" | "coastal";

const workspaces: {
  id: Workspace;
  label: string;
  index: string;
  description: string;
}[] = [
  {
    id: "overview",
    label: "Overview",
    index: "01",
    description: "Research overview",
  },
  {
    id: "prediction",
    label: "Prediction lab",
    index: "02",
    description: "Next-token analysis",
  },
  {
    id: "attention",
    label: "Attention observatory",
    index: "03",
    description: "Transformer interpretability",
  },
  {
    id: "coastal",
    label: "Coastal intelligence",
    index: "04",
    description: "Coastal science workspace",
  },
];

function App() {
  const [workspace, setWorkspace] = useState<Workspace>("overview");
  const [prompt, setPrompt] = useState("coastal");
  const [temperature, setTemperature] = useState(1);
  const [topK, setTopK] = useState(5);

  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [modelInfoError, setModelInfoError] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [predictionLoading, setPredictionLoading] = useState(false);
  const [predictionError, setPredictionError] = useState<string | null>(null);
  const [attentionPrompt, setAttentionPrompt] = useState("coastal");
  const [attentionBlock, setAttentionBlock] = useState(0);
  const [attentionHead, setAttentionHead] = useState(0);
  const [selectedAttentionCell, setSelectedAttentionCell] = useState<{
    row: number;
    column: number;
  } | null>(null);

  const [researchQuestion, setResearchQuestion] = useState("");
  const [researchHistory, setResearchHistory] = useState<ResearchResponse[]>([]);
  const [researchLoading, setResearchLoading] = useState(false);
  const [researchError, setResearchError] = useState<string | null>(null);

  const [attentionData, setAttentionData] = useState<AttentionResponse | null>(
    null,
  );
  const [attentionLoading, setAttentionLoading] = useState(false);
  const [attentionError, setAttentionError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;

    getModelInfo()
      .then((data) => {
        if (!cancelled) {
          setModelInfo(data);
          setModelInfoError(null);
        }
      })
      .catch((error: unknown) => {
        if (!cancelled) {
          setModelInfoError(
            error instanceof Error
              ? error.message
              : "Unable to load model information.",
          );
        }
      });

    return () => {
      cancelled = true;
    };
  }, []);

  async function runPrediction() {
    if (!prompt.trim()) {
      setPredictionError("Enter a prompt before running a prediction.");
      setPrediction(null);
      return;
    }

    setPredictionLoading(true);
    setPredictionError(null);
    setPrediction(null);

    try {
      const result = await predictNextToken(prompt, topK, temperature);
      setPrediction(result);
    } catch (error: unknown) {
      setPredictionError(
        error instanceof Error
          ? error.message
          : "Unable to generate a prediction.",
      );
    } finally {
      setPredictionLoading(false);
    }
  }

  async function runResearchQuery() {
    const question = researchQuestion.trim();

    if (!question) {
      setResearchError("Enter a scientific question first.");
      return;
    }

    setResearchLoading(true);
    setResearchError(null);

    try {
      const result = await askResearchQuestion(question, 3, 400);
      setResearchHistory((previous) => [...previous, result]);
      setResearchQuestion("");
    } catch (error: unknown) {
      setResearchError(
        error instanceof Error
          ? error.message
          : "Unable to complete your research question.",
      );
    } finally {
      setResearchLoading(false);
    }
  }

  async function runAttentionAnalysis() {
    if (!attentionPrompt.trim()) {
      setAttentionError("Enter text to inspect its attention weights.");
      setAttentionData(null);
      return;
    }

    setAttentionLoading(true);
    setAttentionError(null);
    setAttentionData(null);

    try {
      const result = await getAttention(attentionPrompt, attentionBlock);

      setAttentionData(result);

      // Keep the selected head valid for the returned model.
      if (attentionHead >= result.number_of_heads) {
        setAttentionHead(0);
      }
    } catch (error: unknown) {
      setAttentionError(
        error instanceof Error
          ? error.message
          : "Unable to retrieve attention weights.",
      );
    } finally {
      setAttentionLoading(false);
    }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a
          className="brand"
          href="#overview"
          onClick={() => setWorkspace("overview")}
        >
          <span className="brand-mark">
            <svg viewBox="0 0 44 44" fill="none" aria-hidden="true">
              <path
                d="M5 28C11 22 15 22 21 28S31 34 39 26"
                stroke="currentColor"
                strokeWidth="2.2"
                strokeLinecap="round"
              />
              <path
                d="M5 20C11 14 15 14 21 20S31 26 39 18"
                stroke="currentColor"
                strokeWidth="2.2"
                strokeLinecap="round"
                opacity=".7"
              />
              <path
                d="M22 5V13M18 9H26"
                stroke="#71E1D7"
                strokeWidth="2"
                strokeLinecap="round"
              />
            </svg>
          </span>
          <span className="brand-copy">
            <strong>
              coast<span>MIND</span>
            </strong>
            <small>COASTAL INTELLIGENCE</small>
          </span>
        </a>

        <div className="workspace-label">WORKSPACE</div>
        <nav className="navigation" aria-label="Main navigation">
          {workspaces.map((item) => (
            <button
              key={item.id}
              className={`nav-item ${workspace === item.id ? "active" : ""}`}
              onClick={() => setWorkspace(item.id)}
              aria-current={workspace === item.id ? "page" : undefined}
            >
              <span className="nav-index">{item.index}</span>
              <span>{item.label}</span>
              {workspace === item.id && <span className="nav-indicator" />}
            </button>
          ))}
        </nav>

        <div className="sidebar-bottom">
          <div className="system-card">
            <div className="system-card-top">
              <span className="status-dot" />
              <span>LOCAL ENVIRONMENT</span>
            </div>
            <strong>Research mode</strong>
            <p>Exploring model behaviour, one experiment at a time.</p>
            <div className="system-rule" />
            <div className="system-meta">
              <span>DEVICE</span>
              <span>CPU</span>
            </div>
            <div className="system-meta">
              <span>MODEL</span>
              <span>COASTMIND v0.1</span>
            </div>
          </div>
          <a
            className="github-link"
            href="https://github.com/hosea-ML/coastMIND"
            target="_blank"
            rel="noreferrer"
          >
            <span className="github-mark">↗</span>
            <span>Source repository</span>
            <span className="external-mark">↗</span>
          </a>
          <div className="sidebar-footer">
            BUILT FOR COASTAL SCIENCE <span>·</span> 2026
          </div>
        </div>
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumb">
            <span>COASTMIND</span>
            <span className="breadcrumb-slash">/</span>
            <strong>
              {workspaces.find((item) => item.id === workspace)?.description}
            </strong>
          </div>
          <div className="topbar-right">
            <div className="environment-badge">
              <span className="status-dot" /> LOCAL WORKSPACE
            </div>
            <div className="avatar" aria-label="CoastMind research workspace">
              CM
            </div>
          </div>
        </header>

        <div className="page-content">
          {workspace === "overview" && (
            <>
              <section className="hero-panel">
                <div className="hero-copy">
                  <div className="eyebrow">
                    <span className="eyebrow-line" /> RESEARCH WORKBENCH{" "}
                    <span className="eyebrow-divider">/</span> 001
                  </div>
                  <h1>
                    Understand the coast.
                    <br />
                    <span>Understand the model.</span>
                  </h1>
                  <p className="hero-description">
                    An experimental environment for exploring machine learning,
                    model behaviour and the science of dynamic coastal systems.
                  </p>
                  <div className="hero-actions">
                    <button
                      className="button-primary"
                      onClick={() => setWorkspace("prediction")}
                    >
                      Open prediction lab <span>↗</span>
                    </button>
                    <button
                      className="button-secondary"
                      onClick={() => setWorkspace("attention")}
                    >
                      Explore attention <span>→</span>
                    </button>
                  </div>
                </div>
                <div className="hero-art" aria-hidden="true">
                  <div className="art-coordinate coordinate-top">
                    6° 25' N <span>04° 30' E</span>
                  </div>
                  <svg viewBox="0 0 430 390" className="coast-art" fill="none">
                    <defs>
                      <linearGradient
                        id="oceanFill"
                        x1="0"
                        y1="0"
                        x2="1"
                        y2="1"
                      >
                        <stop offset="0%" stopColor="#153E50" />
                        <stop offset="100%" stopColor="#0C1B2A" />
                      </linearGradient>
                      <pattern
                        id="gridPattern"
                        width="26"
                        height="26"
                        patternUnits="userSpaceOnUse"
                      >
                        <path
                          d="M26 0H0V26"
                          stroke="#7BC8CF"
                          strokeWidth=".45"
                          opacity=".25"
                        />
                      </pattern>
                    </defs>
                    <rect width="430" height="390" fill="url(#gridPattern)" />
                    <path
                      d="M0 0H205L193 27L211 49L189 69L199 91L170 117L184 145L158 164L166 189L141 205L150 228L123 245L132 270L106 289L115 315L83 340L92 362L62 390H0Z"
                      fill="url(#oceanFill)"
                    />
                    <path
                      d="M205 0L193 27L211 49L189 69L199 91L170 117L184 145L158 164L166 189L141 205L150 228L123 245L132 270L106 289L115 315L83 340L92 362L62 390"
                      stroke="#71E1D7"
                      strokeWidth="1.7"
                    />
                    {[0, 1, 2, 3, 4].map((n) => (
                      <path
                        key={n}
                        d={`M${225 + n * 12} 0C${210 + n * 15} 85 ${245 + n * 8} 125 ${215 + n * 13} 200S${255 + n * 10} 320 ${220 + n * 11} 390`}
                        stroke="#63B8C4"
                        strokeWidth=".7"
                        opacity={0.22 + n * 0.05}
                      />
                    ))}
                    <circle
                      cx="193"
                      cy="155"
                      r="34"
                      stroke="#71E1D7"
                      strokeWidth=".8"
                      strokeDasharray="3 5"
                      opacity=".8"
                    />
                    <circle
                      cx="193"
                      cy="155"
                      r="19"
                      fill="#71E1D7"
                      fillOpacity=".08"
                      stroke="#71E1D7"
                      strokeWidth=".8"
                    />
                    <circle cx="193" cy="155" r="4" fill="#71E1D7" />
                    <path
                      d="M193 155L260 114H334"
                      stroke="#71E1D7"
                      strokeWidth=".8"
                    />
                    <text
                      x="267"
                      y="105"
                      fill="#A4D8D9"
                      fontSize="9"
                      letterSpacing="1.5"
                    >
                      OBSERVATION POINT
                    </text>
                    <text x="267" y="129" fill="#E5F5F3" fontSize="12">
                      Coastal boundary
                    </text>
                    <path
                      d="M275 253L305 253L320 238H378"
                      stroke="#71E1D7"
                      strokeWidth=".8"
                      opacity=".75"
                    />
                    <text
                      x="275"
                      y="270"
                      fill="#91B6C3"
                      fontSize="9"
                      letterSpacing="1"
                    >
                      MORPHODYNAMICS
                    </text>
                    <text x="275" y="286" fill="#E5F5F3" fontSize="11">
                      Process / response
                    </text>
                    <path
                      d="M25 35H65M45 15V55"
                      stroke="#71E1D7"
                      strokeWidth=".8"
                      opacity=".6"
                    />
                    <text
                      x="20"
                      y="376"
                      fill="#91B6C3"
                      fontSize="9"
                      letterSpacing="1.4"
                    >
                      FIELD 001 / CONCEPTUAL
                    </text>
                  </svg>
                  <div className="art-coordinate coordinate-bottom">
                    COASTAL SYSTEMS <span>FIG. 001</span>
                  </div>
                </div>
              </section>

              <section className="section-heading">
                <div>
                  <div className="eyebrow">SYSTEM OVERVIEW</div>
                  <h2>Your research environment</h2>
                </div>
                <span className="section-note">
                  MODEL CONFIGURATION · LOCAL CHECKPOINT
                </span>
              </section>

              {modelInfoError && (
                <p className="control-help" role="alert">
                  Model information unavailable: {modelInfoError}
                </p>
              )}
              <section className="metrics-grid">
                <article className="metric-card">
                  <div className="metric-top">
                    <span>01 / VOCABULARY</span>
                    <span className="metric-glyph">Aa</span>
                  </div>
                  <div className="metric-value">
                    {modelInfo ? modelInfo.vocabulary_size : "—"}
                  </div>
                  <div className="metric-label">Unique characters</div>
                  <div className="metric-foot">Character-level tokenizer</div>
                </article>
                <article className="metric-card">
                  <div className="metric-top">
                    <span>02 / ARCHITECTURE</span>
                    <span className="metric-glyph">⌘</span>
                  </div>
                  <div className="metric-value">
                    {modelInfo ? modelInfo.number_of_layers : "—"}{" "}
                    <small>blocks</small>
                  </div>
                  <div className="metric-label">Transformer layers</div>
                  <div className="metric-foot">
                    {modelInfo
                      ? `${modelInfo.number_of_attention_heads} attention heads per block`
                      : "Loading model configuration…"}
                  </div>
                </article>
                <article className="metric-card">
                  <div className="metric-top">
                    <span>03 / REPRESENTATION</span>
                    <span className="metric-glyph">◇</span>
                  </div>
                  <div className="metric-value">
                    {modelInfo ? modelInfo.embedding_dimension : "—"}{" "}
                    <small>dim</small>
                  </div>
                  <div className="metric-label">Embedding dimension</div>
                  <div className="metric-foot">
                    Learned token + position embeddings
                  </div>
                </article>
                <article className="metric-card">
                  <div className="metric-top">
                    <span>04 / EXECUTION</span>
                    <span className="metric-glyph">⌁</span>
                  </div>
                  <div className="metric-value metric-value-text">
                    {modelInfo ? modelInfo.device.toUpperCase() : "—"}
                  </div>
                  <div className="metric-label">Inference device</div>
                  <div className="metric-foot">
                    <span className="status-dot" /> Local model execution
                  </div>
                </article>
              </section>

              <section className="lower-grid">
                <article className="panel experiment-panel">
                  <div className="panel-heading">
                    <div>
                      <div className="eyebrow">QUICK EXPERIMENT</div>
                      <h3>Probe the language model</h3>
                    </div>
                    <span className="panel-index">EXP / 001</span>
                  </div>
                  <p className="panel-description">
                    Start with a prompt and inspect which character the model
                    considers likely to come next.
                  </p>
                  <label className="field-label" htmlFor="overview-prompt">
                    INPUT PROMPT
                  </label>
                  <div className="prompt-input-wrap">
                    <span className="prompt-symbol">›</span>
                    <input
                      id="overview-prompt"
                      value={prompt}
                      onChange={(event) => setPrompt(event.target.value)}
                      maxLength={32}
                    />
                    <span className="input-count">{prompt.length}/32</span>
                  </div>
                  <button
                    className="button-primary experiment-button"
                    onClick={() => setWorkspace("prediction")}
                  >
                    Continue to prediction lab <span>→</span>
                  </button>
                </article>
                <article className="panel roadmap-panel">
                  <div className="panel-heading">
                    <div>
                      <div className="eyebrow">RESEARCH DIRECTION</div>
                      <h3>From language to coastlines</h3>
                    </div>
                    <span className="roadmap-symbol">↗</span>
                  </div>
                  <div className="roadmap-step">
                    <span className="roadmap-number">01</span>
                    <div>
                      <strong>Model interpretability</strong>
                      <p>Explore token probabilities and attention patterns.</p>
                    </div>
                    <span className="step-state current">ACTIVE</span>
                  </div>
                  <div className="roadmap-step">
                    <span className="roadmap-number">02</span>
                    <div>
                      <strong>Environmental data</strong>
                      <p>
                        Build a traceable foundation from real observations.
                      </p>
                    </div>
                    <span className="step-state">PLANNED</span>
                  </div>
                  <div className="roadmap-step">
                    <span className="roadmap-number">03</span>
                    <div>
                      <strong>Coastal process modelling</strong>
                      <p>Develop and validate scientific predictions.</p>
                    </div>
                    <span className="step-state">PLANNED</span>
                  </div>
                </article>
              </section>
              <footer className="page-footer">
                <span>COASTMIND / SCIENTIFIC WORKBENCH</span>
                <span>
                  EXPERIMENTAL SYSTEM <i /> v0.1.0
                </span>
              </footer>
            </>
          )}

          {workspace === "prediction" && (
            <section className="workspace-page">
              <div className="eyebrow">WORKSPACE / 002</div>
              <h1 className="page-title">
                Prediction <span>laboratory.</span>
              </h1>
              <p className="page-intro">
                Inspect next-character predictions and explore how sampling
                temperature changes the model's probability distribution.
              </p>
              <div className="lab-layout">
                <article className="panel lab-controls">
                  <div className="panel-heading">
                    <div>
                      <div className="eyebrow">EXPERIMENT INPUT</div>
                      <h3>Configure your probe</h3>
                    </div>
                    <span className="panel-index">01 / INPUT</span>
                  </div>
                  <label className="field-label" htmlFor="prediction-prompt">
                    PROMPT
                  </label>
                  <textarea
                    id="prediction-prompt"
                    value={prompt}
                    onChange={(event) => setPrompt(event.target.value)}
                    maxLength={32}
                    rows={3}
                  />
                  <div className="control-help">
                    Character-level input · maximum 32 characters
                  </div>
                  <div className="range-heading">
                    <label className="field-label" htmlFor="temperature">
                      TEMPERATURE
                    </label>
                    <output>{temperature.toFixed(1)}</output>
                  </div>
                  <input
                    id="temperature"
                    className="range-control"
                    type="range"
                    min="0.2"
                    max="2"
                    step="0.1"
                    value={temperature}
                    onChange={(event) =>
                      setTemperature(Number(event.target.value))
                    }
                  />
                  <div className="range-ends">
                    <span>More deterministic</span>
                    <span>More varied</span>
                  </div>
                  <label className="field-label" htmlFor="top-k">
                    TOP-K CANDIDATES
                  </label>
                  <select
                    id="top-k"
                    value={topK}
                    onChange={(event) => setTopK(Number(event.target.value))}
                  >
                    <option value={3}>3 candidates</option>
                    <option value={5}>5 candidates</option>
                    <option value={10}>10 candidates</option>
                  </select>
                  <div className="notice">
                    Live inference is connected to the local CoastMind model.
                    Predictions show next-character probabilities from the
                    current checkpoint.
                  </div>
                  <button
                    className="button-primary experiment-button"
                    onClick={runPrediction}
                    disabled={predictionLoading || !prompt.trim()}
                  >
                    {predictionLoading
                      ? "Running prediction…"
                      : "Run prediction"}
                    {!predictionLoading && <span>↗</span>}
                  </button>
                </article>
                <article className="panel results-panel">
                  <div className="panel-heading">
                    <div>
                      <div className="eyebrow">MODEL OUTPUT</div>
                      <h3>Next-character distribution</h3>
                    </div>
                    <span className="step-state">
                      {predictionLoading
                        ? "RUNNING"
                        : prediction
                          ? "LIVE RESULT"
                          : "READY"}
                    </span>
                  </div>

                  {predictionError && (
                    <p className="control-help" role="alert">
                      {predictionError}
                    </p>
                  )}

                  {predictionLoading ? (
                    <div className="empty-state">
                      <div className="empty-icon">…</div>
                      <h3>Running inference</h3>
                      <p>Waiting for CoastMind to return its predictions.</p>
                    </div>
                  ) : prediction ? (
                    <div className="prediction-results">
                      <p className="panel-description">
                        Predictions for <code>{prediction.prompt}</code>
                      </p>

                      {prediction.predictions.map((item, index) => {
                        const percentage = item.probability * 100;

                        const tokenLabel =
                          item.token === " "
                            ? "Space"
                            : item.token === "\n"
                              ? "Newline"
                              : item.token === "\t"
                                ? "Tab"
                                : item.token;

                        return (
                          <div className="prediction-row" key={item.token_id}>
                            <div className="prediction-row-heading">
                              <div className="prediction-token">
                                <span className="prediction-rank">
                                  {String(index + 1).padStart(2, "0")}
                                </span>

                                <strong>
                                  {tokenLabel === "Space"
                                    ? "␠"
                                    : tokenLabel === "Newline"
                                      ? "↵"
                                      : tokenLabel === "Tab"
                                        ? "⇥"
                                        : tokenLabel}
                                </strong>

                                <span className="prediction-token-label">
                                  {["Space", "Newline", "Tab"].includes(
                                    tokenLabel,
                                  )
                                    ? tokenLabel
                                    : "Character"}
                                </span>
                              </div>

                              <strong className="prediction-probability">
                                {percentage.toFixed(2)}%
                              </strong>
                            </div>

                            <div
                              className="prediction-probability-track"
                              role="progressbar"
                              aria-label={`${tokenLabel} probability`}
                              aria-valuemin={0}
                              aria-valuemax={100}
                              aria-valuenow={Number(percentage.toFixed(2))}
                            >
                              <div
                                className="prediction-probability-fill"
                                style={{
                                  width: `${Math.min(
                                    100,
                                    Math.max(0, percentage),
                                  )}%`,
                                }}
                              />
                            </div>

                            <div className="prediction-metadata">
                              <span>Token ID: {item.token_id}</span>
                              <span>Logit: {item.logit.toFixed(3)}</span>
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  ) : (
                    <div className="empty-state">
                      <div className="empty-icon">↗</div>
                      <h3>Ready to investigate</h3>
                      <p>
                        Run a prediction to inspect the model's next-character
                        probabilities.
                      </p>
                    </div>
                  )}
                </article>
              </div>

              <footer className="page-footer">
                <span>COASTMIND / PREDICTION LAB</span>
                <span>
                  LIVE INFERENCE <i /> CHARACTER LEVEL
                </span>
              </footer>
            </section>
          )}

          <article className="panel attention-panel">
            <div className="panel-heading">
              <div>
                <div className="eyebrow">ATTENTION INSPECTOR</div>
                <h3>Character-position matrix</h3>
              </div>
              <span className="step-state">
                {attentionLoading
                  ? "LOADING"
                  : attentionData
                    ? "LIVE DATA"
                    : "READY"}
              </span>
            </div>

            <p className="panel-description">
              Inspect attention weights computed by the selected Transformer
              block and attention head.
            </p>

            <div className="attention-controls">
              <label>
                <span>Input text</span>
                <input
                  value={attentionPrompt}
                  onChange={(event) => setAttentionPrompt(event.target.value)}
                  maxLength={32}
                  placeholder="Enter text, e.g. coastal"
                />
              </label>

              <label>
                <span>Transformer block</span>
                <select
                  value={attentionBlock}
                  onChange={(event) => {
                    setAttentionBlock(Number(event.target.value));
                    setAttentionData(null);
                  }}
                >
                  {Array.from(
                    { length: modelInfo?.number_of_layers ?? 2 },
                    (_, index) => (
                      <option key={index} value={index}>
                        Block {index}
                      </option>
                    ),
                  )}
                </select>
              </label>

              <label>
                <span>Attention head</span>
                <select
                  value={attentionHead}
                  onChange={(event) =>
                    setAttentionHead(Number(event.target.value))
                  }
                >
                  {Array.from(
                    {
                      length:
                        attentionData?.number_of_heads ??
                        modelInfo?.number_of_attention_heads ??
                        4,
                    },
                    (_, index) => (
                      <option key={index} value={index}>
                        Head {index}
                      </option>
                    ),
                  )}
                </select>
              </label>

              <button
                className="primary-button"
                onClick={runAttentionAnalysis}
                disabled={attentionLoading}
              >
                {attentionLoading ? "Analyzing..." : "Analyze attention"}
              </button>
            </div>

            {attentionError && (
              <p className="control-help" role="alert">
                {attentionError}
              </p>
            )}

            {attentionLoading ? (
              <div className="empty-state">
                <h3>Computing attention</h3>
                <p>Waiting for the model's attention matrices.</p>
              </div>
            ) : attentionData ? (
              <div className="attention-preview">
                <div className="heatmap-axis">
                  <span>TO ↓</span>
                  <span>FROM →</span>
                </div>

                <div className="heatmap-grid">
                  <div className="heatmap-corner" />

                  {attentionPrompt.split("").map((character, column) => (
                    <div key={`col-${column}`} className="heatmap-label">
                      {character === " " ? "␠" : character}
                      <small>{column}</small>
                    </div>
                  ))}

                  {attentionData.attention_weights[attentionHead].map(
                    (row, rowIndex) => (
                      <div key={`row-${rowIndex}`} className="heatmap-row">
                        <div className="heatmap-label">
                          {attentionPrompt[rowIndex] === " "
                            ? "␠"
                            : attentionPrompt[rowIndex]}
                          <small>{rowIndex}</small>
                        </div>

                        {row.map((weight, columnIndex) => (
                          <button
                            key={`${rowIndex}-${columnIndex}`}
                            type="button"
                            className={`heatmap-cell ${
                              selectedAttentionCell?.row === rowIndex &&
                              selectedAttentionCell?.column === columnIndex
                                ? "selected"
                                : ""
                            }`}
                            onClick={() =>
                              setSelectedAttentionCell({
                                row: rowIndex,
                                column: columnIndex,
                              })
                            }
                            aria-label={`Attention from token position ${rowIndex} to position ${columnIndex}: ${(weight * 100).toFixed(1)} percent`}
                            title={`Position ${rowIndex} → ${columnIndex}: ${(weight * 100).toFixed(1)}%`}
                            style={{
                              backgroundColor:
                                columnIndex > rowIndex
                                  ? "rgba(150,170,190,.035)"
                                  : `rgba(66,217,207,${0.06 + weight * 0.84})`,
                            }}
                          >
                            {weight >= 0.14 ? weight.toFixed(2) : ""}
                          </button>
                        ))}
                      </div>
                    ),
                  )}
                </div>
              </div>
            ) : (
              <div className="empty-state">
                <h3>Ready to inspect</h3>
                <p>
                  Choose an input and analyze it to load real attention weights
                  from CoastMind.
                </p>
              </div>
            )}

            {attentionData && selectedAttentionCell && (
              <div className="attention-cell-details">
                <div>
                  <span className="eyebrow">SELECTED CONNECTION</span>
                  <h3>
                    Position {selectedAttentionCell.row} →{" "}
                    {selectedAttentionCell.column}
                  </h3>
                  <p>
                    Source token:{" "}
                    {JSON.stringify(attentionPrompt[selectedAttentionCell.row])}
                  </p>
                  <p>
                    Destination token:{" "}
                    {JSON.stringify(
                      attentionPrompt[selectedAttentionCell.column],
                    )}
                  </p>
                </div>

                <div className="attention-cell-value">
                  <strong>
                    {(
                      attentionData.attention_weights[attentionHead][
                        selectedAttentionCell.row
                      ][selectedAttentionCell.column] * 100
                    ).toFixed(2)}
                    %
                  </strong>
                  <span>Attention weight</span>
                </div>
              </div>
            )}

            {attentionData && (
              <div className="heatmap-legend">
                <span>LOW ATTENTION</span>
                <div />
                <span>HIGH ATTENTION</span>
                <span className="step-state">
                  BLOCK {attentionData.block_index} / HEAD {attentionHead}
                </span>
              </div>
            )}
          </article>

          {workspace === "coastal" && (
            <section className="workspace-page">
              <div className="eyebrow">WORKSPACE / 004</div>
              <h1 className="page-title">
                Coastal <span>intelligence.</span>
              </h1>
              <p className="page-intro">
                A scientific workspace for coastal observations, environmental
                forcing and morphological response.
              </p>
              <article className="coastal-hero panel">
                <div className="eyebrow">SCIENTIFIC ROADMAP / PHASE 02</div>
                <h2>
                  From observations
                  <br />
                  to <span>coastal understanding.</span>
                </h2>
                <p>
                  Prepare to combine satellite observations, environmental time
                  series and validated process models to investigate shoreline
                  change, sediment dynamics and coastal vulnerability.
                </p>
                <div className="coastal-tags">
                  <span>REMOTE SENSING</span>
                  <span>ENVIRONMENTAL FORCING</span>
                  <span>MORPHODYNAMICS</span>
                </div>
              </article>
              <div className="coastal-cards">
                <article className="panel">
                  <span className="coastal-card-index">01 / OBSERVATION</span>
                  <h3>Earth observation</h3>
                  <p>
                    Shoreline position, spectral indices and change detection
                    from satellite imagery.
                  </p>
                  <span className="step-state">PLANNED</span>
                </article>
                <article className="panel">
                  <span className="coastal-card-index">02 / FORCING</span>
                  <h3>Environmental drivers</h3>
                  <p>
                    Wave, wind, rainfall, sea-surface conditions and other
                    measured forcings.
                  </p>
                  <span className="step-state">PLANNED</span>
                </article>
                <article className="panel">
                  <span className="coastal-card-index">03 / RESPONSE</span>
                  <h3>Process modelling</h3>
                  <p>
                    Evaluate predictions against observations, physical
                    constraints and uncertainty.
                  </p>
                  <span className="step-state">PLANNED</span>
                </article>
              </div>
              <article className="panel coastal-research-panel">
                <div className="panel-heading">
                  <div>
                    <div className="eyebrow">RETRIEVAL-AUGMENTED RESEARCH</div>
                    <h3>Ask CoastMind</h3>
                  </div>
                  <span className="panel-index">RAG / 001</span>
                </div>
                <p className="panel-description">
                  Ask a coastal science question. CoastMind retrieves relevant
                  passages from its current scientific knowledge base and uses
                  them to prepare an answer.
                </p>
                <label className="field-label" htmlFor="research-question">
                  SCIENTIFIC QUESTION
                </label>
                <textarea
                  id="research-question"
                  value={researchQuestion}
                  onChange={(event) => setResearchQuestion(event.target.value)}
                  rows={4}
                  maxLength={2000}
                  placeholder="e.g. What are the environmental effects of shoreline armoring?"
                />
                <div className="control-help">
                  Answers depend on the documents currently indexed in the knowledge base.
                </div>
                {researchError && (
                  <p className="control-help" role="alert">{researchError}</p>
                )}
                <button
                  className="button-primary experiment-button"
                  onClick={runResearchQuery}
                  disabled={researchLoading || !researchQuestion.trim()}
                >
                  {researchLoading ? "Researching..." : "Ask CoastMind"}
                  {!researchLoading && <span>↗</span>}
                </button>

                {researchLoading && (
                  <div className="empty-state">
                    <h3>Reviewing scientific sources</h3>
                    <p>Retrieving relevant passages and preparing an answer.</p>
                  </div>
                )}

                {researchHistory.map((item, index) => (
                  <section className="research-result" key={`${index}-${item.question}`}>
                    <div className="eyebrow">RESEARCH RESPONSE / {String(index + 1).padStart(2, "0")}</div>
                    <h3>{item.question}</h3>
                    <p className="research-answer" style={{ whiteSpace: "pre-wrap" }}>
                      {item.answer}
                    </p>
                    <div className="control-help">
                      Model: {item.model_name} · Retrieved passages: {item.retrieved_chunks}
                    </div>
                    {item.sources?.length > 0 && (
                      <div className="research-sources">
                        <strong>Sources retrieved</strong>
                        <ul>
                          {item.sources.map((source, sourceIndex) => (
                            <li key={`${source.url}-${sourceIndex}`}>
                              <a href={source.url} target="_blank" rel="noreferrer">
                                {source.title || source.source_name || source.url}
                              </a>
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </section>
                ))}
              </article>
            </section>
          )}
        </div>
      </main>
    </div>
  );
}

export default App;
