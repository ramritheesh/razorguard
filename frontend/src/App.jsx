import { useEffect, useMemo, useState } from "react";
import "./App.css";

const API_URL = "http://127.0.0.1:8000";

const DEMO_SCENARIOS = {
  safe: {
    name: "Safe Transaction",
    icon: "🟢",
    transaction: {
      customer_id: "CUST_00100",
      merchant_id: "MERCH_0051",
      device_id: "DEV_22950",
      merchant_category: "food",
      payment_method: "UPI",
      location: "Hyderabad",
      amount: 400,
      timestamp: "2026-01-26T14:30:00",
    },
  },
  suspicious: {
    name: "Suspicious Transaction",
    icon: "🟡",
    transaction: {
      customer_id: "CUST_00100",
      merchant_id: "MERCH_0051",
      device_id: "DEV_22950",
      merchant_category: "electronics",
      payment_method: "UPI",
      location: "Hyderabad",
      amount: 4000,
      timestamp: "2026-01-26T22:30:00",
    },
  },
  fraud: {
    name: "Fraud Transaction",
    icon: "🔴",
    transaction: {
      customer_id: "CUST_00100",
      merchant_id: "MERCH_0051",
      device_id: "DEV_NEW_99999",
      merchant_category: "electronics",
      payment_method: "UPI",
      location: "Mumbai",
      amount: 8500,
      timestamp: "2026-01-30T02:00:00",
    },
  },
};

function App() {
  const [selectedScenario, setSelectedScenario] = useState("fraud");
  const [transaction, setTransaction] = useState(DEMO_SCENARIOS.fraud.transaction);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [apiOnline, setApiOnline] = useState(false);
  const [activeSection, setActiveSection] = useState("overview");
  const [history, setHistory] = useState([]);

  useEffect(() => {
    const checkApi = async () => {
      try {
        const response = await fetch(`${API_URL}/health`);
        setApiOnline(response.ok);
      } catch {
        setApiOnline(false);
      }
    };

    checkApi();
    const timer = setInterval(checkApi, 10000);
    return () => clearInterval(timer);
  }, []);

  const selectScenario = (scenario) => {
    setSelectedScenario(scenario);
    setTransaction({ ...DEMO_SCENARIOS[scenario].transaction });
    setResult(null);
    setError("");
    document.getElementById("analyze")?.scrollIntoView({ behavior: "smooth" });
  };

  const handleChange = (event) => {
    const { name, value } = event.target;
    setTransaction((previous) => ({
      ...previous,
      [name]: name === "amount" ? Number(value) : value,
    }));
  };

  const analyzeTransaction = async () => {
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch(`${API_URL}/risk/score`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(transaction),
      });

      if (!response.ok) {
        const errorText = await response.text();
        throw new Error(`API error ${response.status}: ${errorText}`);
      }

      const data = await response.json();
      setResult(data);
      setApiOnline(true);

      const entry = {
        id: `${Date.now()}-${Math.random()}`,
        ...transaction,
        result: data,
        analyzedAt: new Date().toLocaleTimeString("en-IN", {
          hour: "2-digit",
          minute: "2-digit",
        }),
      };

      setHistory((previous) => [entry, ...previous].slice(0, 8));

      setTimeout(() => {
        document.getElementById("result")?.scrollIntoView({ behavior: "smooth" });
      }, 50);
    } catch (err) {
      console.error(err);
      setApiOnline(false);
      setError(
        "Unable to connect to RazorGuard API. Start FastAPI on http://127.0.0.1:8000 and try again."
      );
    } finally {
      setLoading(false);
    }
  };

  const getRiskClass = (level) => {
    if (level === "HIGH") return "risk-high";
    if (level === "MEDIUM") return "risk-medium";
    return "risk-low";
  };

  const getDecisionClass = (decision) => {
    if (decision === "BLOCK") return "decision-block";
    if (decision === "REVIEW") return "decision-review";
    return "decision-allow";
  };

  const formatFeatureName = (name) =>
    String(name)
      .replaceAll("_", " ")
      .replace(/\b\w/g, (letter) => letter.toUpperCase());

  const scrollTo = (id) => {
    setActiveSection(id);
    document.getElementById(id)?.scrollIntoView({ behavior: "smooth" });
  };

  const stats = useMemo(() => {
    const total = history.length;
    const blocked = history.filter((item) => item.result.decision === "BLOCK").length;
    const review = history.filter((item) => item.result.decision === "REVIEW").length;
    const allowed = history.filter((item) => item.result.decision === "ALLOW").length;
    const averageRisk = total
      ? Math.round(
          history.reduce((sum, item) => sum + Number(item.result.risk_score || 0), 0) / total
        )
      : 0;

    return { total, blocked, review, allowed, averageRisk };
  }, [history]);

  const renderRiskPill = (level) => (
    <span className={`table-pill ${getRiskClass(level)}`}>{level}</span>
  );

  return (
    <div className="app">
      <header className="header">
        <div className="brand">
          <div className="brand-icon">RG</div>
          <div>
            <h1>RazorGuard</h1>
            <p>AI-Powered Transaction Risk Engine</p>
          </div>
        </div>

        <div className={`system-status ${apiOnline ? "online" : "offline"}`}>
          <span className="status-dot" />
          {apiOnline ? "API ONLINE" : "API OFFLINE"}
        </div>
      </header>

      <div className="shell">
        <aside className="sidebar">
          <div className="sidebar-title">RISK INTELLIGENCE</div>

          {[
            ["overview", "Overview", "◈"],
            ["analyze", "Analyze", "◎"],
            ["activity", "Transactions", "◌"],
            ["intelligence", "Risk Engine", "◇"],
          ].map(([id, label, icon]) => (
            <button
              key={id}
              className={`nav-item ${activeSection === id ? "active" : ""}`}
              onClick={() => scrollTo(id)}
            >
              <span>{icon}</span>
              {label}
            </button>
          ))}

          <div className="sidebar-model">
            <span className="model-dot" />
            <div>
              <strong>LIVE MODEL</strong>
              <small>XGBoost + SHAP</small>
            </div>
          </div>
        </aside>

        <main className="main">
          <section id="overview" className="hero-section">
            <div className="hero-copy">
              <span className="eyebrow">REAL-TIME FRAUD DETECTION</span>
              <h2>
                Stop fraud before <span>it happens.</span>
              </h2>
              <p>
                RazorGuard analyzes transaction behavior, detects anomalies and
                explains every risk decision using XGBoost and SHAP.
              </p>
              <div className="hero-actions">
                <button className="primary-small" onClick={() => scrollTo("analyze")}>
                  Test a transaction →
                </button>
                <span className="hero-tech">FastAPI • React • ML</span>
              </div>
            </div>
          </section>

          <section className="metrics-grid">
            <div className="metric-card">
              <span>SESSION ANALYSES</span>
              <strong>{stats.total}</strong>
              <small>Transactions analyzed</small>
            </div>
            <div className="metric-card">
              <span>BLOCKED</span>
              <strong>{stats.blocked}</strong>
              <small>High-risk decisions</small>
            </div>
            <div className="metric-card">
              <span>ALLOWED</span>
              <strong>{stats.allowed}</strong>
              <small>Low-risk decisions</small>
            </div>
            <div className="metric-card">
              <span>AVG RISK</span>
              <strong>{stats.averageRisk}<em>/100</em></strong>
              <small>Current session</small>
            </div>
          </section>

          <section className="section-block" id="analyze">
            <div className="section-heading">
              <div>
                <span className="section-label">QUICK DEMO</span>
                <h3>Test RazorGuard</h3>
              </div>
              <span className="live-label">● LIVE MODEL</span>
            </div>

            <div className="scenario-grid">
              {Object.entries(DEMO_SCENARIOS).map(([key, scenario]) => (
                <button
                  key={key}
                  className={`scenario-card ${selectedScenario === key ? "selected" : ""}`}
                  onClick={() => selectScenario(key)}
                >
                  <span className="scenario-icon">{scenario.icon}</span>
                  <div>
                    <strong>{scenario.name}</strong>
                    <small>₹{scenario.transaction.amount.toLocaleString("en-IN")}</small>
                  </div>
                  <span className="scenario-arrow">→</span>
                </button>
              ))}
            </div>

            <div className="analysis-grid">
              <div className="card transaction-card">
                <div className="card-header">
                  <span className="section-label">TRANSACTION</span>
                  <h3>Transaction Details</h3>
                </div>

                <div className="form-grid">
                  {[
                    ["customer_id", "Customer ID"],
                    ["merchant_id", "Merchant ID"],
                    ["device_id", "Device ID"],
                  ].map(([name, label]) => (
                    <div className="form-group" key={name}>
                      <label>{label}</label>
                      <input name={name} value={transaction[name]} onChange={handleChange} />
                    </div>
                  ))}

                  <div className="form-group">
                    <label>Amount</label>
                    <input
                      type="number"
                      name="amount"
                      min="0"
                      value={transaction.amount}
                      onChange={handleChange}
                    />
                  </div>

                  <div className="form-group">
                    <label>Merchant Category</label>
                    <select
                      name="merchant_category"
                      value={transaction.merchant_category}
                      onChange={handleChange}
                    >
                      <option value="food">Food</option>
                      <option value="electronics">Electronics</option>
                      <option value="fashion">Fashion</option>
                      <option value="travel">Travel</option>
                      <option value="ecommerce">Ecommerce</option>
                    </select>
                  </div>

                  <div className="form-group">
                    <label>Payment Method</label>
                    <select
                      name="payment_method"
                      value={transaction.payment_method}
                      onChange={handleChange}
                    >
                      <option value="UPI">UPI</option>
                      <option value="Card">Card</option>
                      <option value="NetBanking">Net Banking</option>
                      <option value="Wallet">Wallet</option>
                    </select>
                  </div>

                  <div className="form-group">
                    <label>Location</label>
                    <select name="location" value={transaction.location} onChange={handleChange}>
                      <option value="Hyderabad">Hyderabad</option>
                      <option value="Mumbai">Mumbai</option>
                      <option value="Delhi">Delhi</option>
                      <option value="Bangalore">Bangalore</option>
                      <option value="Pune">Pune</option>
                      <option value="Kolkata">Kolkata</option>
                    </select>
                  </div>

                  <div className="form-group">
                    <label>Timestamp</label>
                    <input
                      type="datetime-local"
                      value={transaction.timestamp ? transaction.timestamp.slice(0, 16) : ""}
                      onChange={(event) =>
                        setTransaction((previous) => ({
                          ...previous,
                          timestamp: event.target.value,
                        }))
                      }
                    />
                  </div>
                </div>

                <button className="analyze-button" onClick={analyzeTransaction} disabled={loading}>
                  {loading ? (
                    <>
                      <span className="spinner" />
                      ANALYZING...
                    </>
                  ) : (
                    <>
                      ANALYZE TRANSACTION <span>→</span>
                    </>
                  )}
                </button>

                {error && <div className="error-box">{error}</div>}
              </div>

              <div className="card result-card" id="result">
                {!result && !loading && (
                  <div className="empty-state">
                    <div className="empty-icon">◈</div>
                    <h3>Awaiting Analysis</h3>
                    <p>Select a scenario and run the live model to see its decision.</p>
                  </div>
                )}

                {loading && (
                  <div className="empty-state">
                    <div className="loading-ring" />
                    <h3>Analyzing Transaction</h3>
                    <p>Running live features, XGBoost and SHAP...</p>
                  </div>
                )}

                {result && !loading && (
                  <div className="result-content">
                    <div className="result-top">
                      <div>
                        <span className="section-label">RISK ASSESSMENT</span>
                        <h3>Transaction Decision</h3>
                      </div>
                      <div className={`decision-badge ${getDecisionClass(result.decision)}`}>
                        {result.decision}
                      </div>
                    </div>

                    <div className="risk-score-container">
                      <div className={`risk-circle ${getRiskClass(result.risk_level)}`}>
                        <strong>{result.risk_score}</strong>
                        <span>/ 100</span>
                      </div>
                      <div className="risk-summary">
                        <span className={`risk-level ${getRiskClass(result.risk_level)}`}>
                          {result.risk_level} RISK
                        </span>
                        <p>Fraud probability</p>
                        <strong>{(result.fraud_probability * 100).toFixed(2)}%</strong>
                      </div>
                    </div>

                    <div className="result-section">
                      <h4>Why this decision?</h4>
                      <div className="reason-list">
                        {(result.reasons || []).map((reason, index) => (
                          <div className="reason" key={index}>
                            <span>⚠</span>
                            <p>{reason}</p>
                          </div>
                        ))}
                      </div>
                    </div>

                    {result.explanation?.available && (
                      <div className="result-section">
                        <div className="shap-heading">
                          <div>
                            <h4>AI Explanation</h4>
                            <p>Top factors influencing this prediction</p>
                          </div>
                          <span>SHAP</span>
                        </div>

                        <div className="factor-list">
                          {result.explanation.top_factors.map((factor, index) => {
                            const maxImportance =
                              result.explanation.top_factors[0]?.importance || 1;
                            const width = Math.min(
                              100,
                              (Math.abs(factor.importance) / maxImportance) * 100
                            );
                            const positive = factor.impact > 0;

                            return (
                              <div className="factor" key={`${factor.feature}-${index}`}>
                                <div className="factor-header">
                                  <span>{formatFeatureName(factor.feature)}</span>
                                  <strong className={positive ? "positive" : "negative"}>
                                    {positive ? "+" : ""}
                                    {Number(factor.impact).toFixed(3)}
                                  </strong>
                                </div>
                                <div className="factor-bar">
                                  <div
                                    className={positive ? "bar-positive" : "bar-negative"}
                                    style={{ width: `${width}%` }}
                                  />
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    )}

                    {result.features && (
                      <div className="result-section">
                        <h4>Behavioral Signals</h4>
                        <div className="signal-grid">
                          <div className="signal">
                            <span>Amount Ratio</span>
                            <strong>{Number(result.features.amount_ratio).toFixed(2)}×</strong>
                          </div>
                          <div className="signal">
                            <span>New Device</span>
                            <strong>{result.features.is_new_device ? "YES" : "NO"}</strong>
                          </div>
                          <div className="signal">
                            <span>New Location</span>
                            <strong>{result.features.is_new_location ? "YES" : "NO"}</strong>
                          </div>
                          <div className="signal">
                            <span>5-Min Velocity</span>
                            <strong>{result.features.transactions_last_5min}</strong>
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          </section>

          <section className="section-block" id="activity">
            <div className="section-heading">
              <div>
                <span className="section-label">SESSION ACTIVITY</span>
                <h3>Recent Transactions</h3>
              </div>
              <span className="muted-note">Only this browser session</span>
            </div>

            <div className="card activity-card">
              {history.length === 0 ? (
                <div className="empty-table">
                  Analyze a transaction above to populate the session activity feed.
                </div>
              ) : (
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Customer</th>
                        <th>Amount</th>
                        <th>Location</th>
                        <th>Risk</th>
                        <th>Probability</th>
                        <th>Decision</th>
                        <th>Time</th>
                      </tr>
                    </thead>
                    <tbody>
                      {history.map((item) => (
                        <tr key={item.id}>
                          <td>{item.customer_id}</td>
                          <td>₹{Number(item.amount).toLocaleString("en-IN")}</td>
                          <td>{item.location}</td>
                          <td>{renderRiskPill(item.result.risk_level)}</td>
                          <td>{(item.result.fraud_probability * 100).toFixed(2)}%</td>
                          <td>
                            <span className={`decision-text ${getDecisionClass(item.result.decision)}`}>
                              {item.result.decision}
                            </span>
                          </td>
                          <td>{item.analyzedAt}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </section>

          <section className="section-block" id="intelligence">
            <div className="section-heading">
              <div>
                <span className="section-label">MODEL INTELLIGENCE</span>
                <h3>Risk Engine</h3>
              </div>
            </div>

            <div className="intelligence-grid">
              <div className="card intelligence-card">
                <div className="engine-icon">AI</div>
                <div>
                  <h4>XGBoost Risk Classifier</h4>
                  <p>Scores transaction fraud probability using behavioral and contextual features.</p>
                </div>
                <span className="engine-status">ACTIVE</span>
              </div>

              <div className="card intelligence-card">
                <div className="engine-icon">SH</div>
                <div>
                  <h4>SHAP Explainability</h4>
                  <p>Shows the strongest positive and negative factors behind each prediction.</p>
                </div>
                <span className="engine-status">ACTIVE</span>
              </div>

              <div className="card intelligence-card">
                <div className="engine-icon">API</div>
                <div>
                  <h4>FastAPI Decision Layer</h4>
                  <p>Serves the model through a real-time REST endpoint for the frontend.</p>
                </div>
                <span className={`engine-status ${apiOnline ? "" : "status-off"}`}>
                  {apiOnline ? "ONLINE" : "OFFLINE"}
                </span>
              </div>
            </div>

            <div className="pattern-grid">
              <div className="card pattern-card">
                <span className="pattern-number">01</span>
                <h4>Behavioral Anomaly</h4>
                <p>Amount ratio, historical averages and transaction behavior identify deviations.</p>
              </div>
              <div className="card pattern-card">
                <span className="pattern-number">02</span>
                <h4>Identity Change</h4>
                <p>New devices and new locations increase risk when they break the customer profile.</p>
              </div>
              <div className="card pattern-card">
                <span className="pattern-number">03</span>
                <h4>Velocity Attack</h4>
                <p>Rapid transaction bursts can indicate automated or coordinated fraud activity.</p>
              </div>
            </div>
          </section>

          <footer>
            <strong>RazorGuard</strong>
            <span>XGBoost • SHAP • FastAPI • React</span>
          </footer>
        </main>
      </div>
    </div>
  );
}

export default App;
