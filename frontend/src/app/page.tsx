
"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import Link from "next/link";
import {
  Activity,
  AlertTriangle,
  ArrowDownRight,
  ArrowUpRight,
  Bell,
  CheckCircle2,
  Clock3,
  GitBranch,
  Radar,
  RefreshCw,
  ShieldAlert,
  Signal,
  Waves,
  Zap,
} from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import {
  getAlerts,
  getHistory,
  getMachines,
  getMachineRuns,
  type AlertEvent,
  type InferenceRecord,
  type MachineRun,
  type MachineSummary,
} from "@/lib/api";

type InvestigationEvidence = {
  evidence_id?: string;
  variable?: string;
  direction?: string;
  observed_value?: number;
  reference_value?: number;
  explanation?: string;
  evidence_source?: string;
};

type FailureHypothesis = {
  failure_mode?: string;
  evidence_score?: number;
  explanation?: string;
  supporting_evidence?: InvestigationEvidence[];
  conflicting_evidence?: InvestigationEvidence[];
  limitations?: string[];
};

type InvestigationReport = {
  hypotheses?: FailureHypothesis[];
  limitations?: string[];
};

const ALERT_THRESHOLD = 0.85;

function formatElapsed(seconds: number) {
  return `T+${seconds.toFixed(0)}s`;
}

function formatScore(score: number | null | undefined) {
  return score == null ? "--" : score.toFixed(3);
}

function formatLabel(value?: string | null) {
  return value ? value.replaceAll("_", " ") : "--";
}

function clamp(value: number, min = 0, max = 100) {
  return Math.min(max, Math.max(min, value));
}

function getHypotheses(record: InferenceRecord | null): FailureHypothesis[] {
  const report = record?.investigation_report as
    | InvestigationReport
    | undefined;

  return Array.isArray(report?.hypotheses) ? report.hypotheses : [];
}

function SectionLabel({
  number,
  children,
}: {
  number: string;
  children: React.ReactNode;
}) {
  return (
    <div className="cm-section-label">
      <span>{number}</span>
      {children}
    </div>
  );
}

function NavigationRail() {
  return (
    <aside className="cm-rail">
      <Link href="/" className="cm-brand" aria-label="CausalMind home">
        C<span>.</span>
      </Link>
      <Link
        href="/fleet"
        className="cm-rail-link cm-rail-fleet"
        title="Fleet Overview"
        aria-label="Fleet Overview"
      >
        <Activity size={19} />
      </Link>

      <div className="cm-rail-divider" />

      <a
        href="#overview"
        className="cm-rail-link cm-rail-active"
        title="Overview"
        aria-label="Overview"
      >
        <Radar size={19} />
      </a>

      <a
        href="#monitoring"
        className="cm-rail-link"
        title="Machine monitoring"
        aria-label="Machine monitoring"
      >
        <Activity size={19} />
      </a>

      <Link
        href="/investigation"
        className="cm-rail-link"
        title="Causal investigation"
        aria-label="Causal investigation"
      >
        <GitBranch size={19} />
      </Link>

      <a
        href="#events"
        className="cm-rail-link"
        title="Alert history"
        aria-label="Alert history"
      >
        <Bell size={19} />
      </a>

      <div className="cm-rail-bottom">
        <span>CM</span>
        <span>01</span>
      </div>
    </aside>
  );
}

function MetricCard({
  label,
  value,
  detail,
  icon,
  tone = "neutral",
  status,
}: {
  label: string;
  value: string;
  detail: string;
  icon: React.ReactNode;
  tone?: "neutral" | "amber" | "red" | "cyan" | "green";
  status?: string;
}) {
  return (
    <article className={`cm-metric-card cm-tone-${tone}`}>
      <div className="cm-metric-top">
        <span>{label}</span>
        <div className="cm-metric-icon">{icon}</div>
      </div>

      <div className="cm-metric-value">{value}</div>

      <div className="cm-metric-bottom">
        <span>{detail}</span>
        {status && <span className="cm-metric-status">{status}</span>}
      </div>
    </article>
  );
}

export default function Home() {
  const [machines, setMachines] = useState<MachineSummary[]>([]);
  const [machineRuns, setMachineRuns] = useState<MachineRun[]>([]);

  const [selectedMachineId, setSelectedMachineId] = useState("");
  const [selectedRunId, setSelectedRunId] = useState("");

  const [machinesLoading, setMachinesLoading] = useState(true);
  const [runsLoading, setRunsLoading] = useState(false);

  const [records, setRecords] = useState<InferenceRecord[]>([]);
  const [events, setEvents] = useState<AlertEvent[]>([]);

  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null);

  // --------------------------------------------------
  // MACHINE DISCOVERY
  // --------------------------------------------------

  useEffect(() => {
    let cancelled = false;

    async function loadMachines() {
      setMachinesLoading(true);

      try {
        const result = await getMachines();

        if (cancelled) return;

        setMachines(result);

        setSelectedMachineId((current) => {
          if (current && result.some((machine) => machine.machine_id === current)) {
            return current;
          }

          return result[0]?.machine_id ?? "";
        });
      } catch (err) {
        if (cancelled) return;

        setError(
          err instanceof Error
            ? err.message
            : "Unable to discover machines.",
        );
      } finally {
        if (!cancelled) {
          setMachinesLoading(false);
        }
      }
    }

    void loadMachines();

    return () => {
      cancelled = true;
    };
  }, []);

  // --------------------------------------------------
  // RUN DISCOVERY FOR SELECTED MACHINE
  // --------------------------------------------------

  useEffect(() => {
    if (!selectedMachineId) {
      setMachineRuns([]);
      setSelectedRunId("");
      setRunsLoading(false);
      return;
    }

    let cancelled = false;

    async function loadRuns() {
      setRunsLoading(true);
      setMachineRuns([]);
      setSelectedRunId("");

      try {
        const result = await getMachineRuns(selectedMachineId);

        if (cancelled) return;

        setMachineRuns(result);

        const machine = machines.find(
          (item) => item.machine_id === selectedMachineId,
        );

        const preferredRun = machine?.latest_run_id;

        const selectedRun =
          result.find((run) => run.run_id === preferredRun) ??
          result[0];

        setSelectedRunId(selectedRun?.run_id ?? "");
      } catch (err) {
        if (cancelled) return;

        setError(
          err instanceof Error
            ? err.message
            : "Unable to retrieve machine runs.",
        );
      } finally {
        if (!cancelled) {
          setRunsLoading(false);
        }
      }
    }

    void loadRuns();

    return () => {
      cancelled = true;
    };
  }, [selectedMachineId, machines]);

  // --------------------------------------------------
  // LOAD SELECTED MACHINE INFERENCE AND ALERTS
  // --------------------------------------------------

  const loadData = useCallback(
    async (showLoading = true) => {
      if (!selectedMachineId || !selectedRunId) {
        setRecords([]);
        setEvents([]);
        setLoading(false);
        setRefreshing(false);
        return;
      }

      if (showLoading) {
        setLoading(true);
      } else {
        setRefreshing(true);
      }

      setError(null);

      try {
        const [history, alerts] = await Promise.all([
          getHistory(selectedMachineId, selectedRunId, 100),
          getAlerts(selectedMachineId, selectedRunId, 100),
        ]);

        setRecords(history);
        setEvents(alerts);
        setLastUpdated(new Date());
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Unable to load machine data.",
        );
      } finally {
        setLoading(false);
        setRefreshing(false);
      }
    },
    [selectedMachineId, selectedRunId],
  );

  useEffect(() => {
    if (!selectedMachineId || !selectedRunId) {
      setRecords([]);
      setEvents([]);
      setLoading(false);
      return;
    }

    void loadData();

    const interval = window.setInterval(() => {
      void loadData(false);
    }, 10_000);

    return () => window.clearInterval(interval);
  }, [loadData, selectedMachineId, selectedRunId]);

  // --------------------------------------------------
  // SELECTED MACHINE CONTEXT
  // --------------------------------------------------

  const selectedMachine = machines.find(
    (machine) => machine.machine_id === selectedMachineId,
  );

  const selectedRun = machineRuns.find(
    (run) => run.run_id === selectedRunId,
  );

  const handleMachineChange = (machineId: string) => {
    setSelectedMachineId(machineId);
    setSelectedRunId("");
    setRecords([]);
    setEvents([]);
    setLastUpdated(null);
  };

  const handleRunChange = (runId: string) => {
    setSelectedRunId(runId);
    setRecords([]);
    setEvents([]);
    setLastUpdated(null);
  };

  // --------------------------------------------------
  // DERIVED INFERENCE VALUES
  // --------------------------------------------------

  const latest = records.length > 0 ? records[records.length - 1] : null;
  const previous = records.length > 1 ? records[records.length - 2] : null;

  const riskScore = latest?.failure_risk_score ?? 0;
  const riskPercent = clamp(riskScore * 100);

  const previousRisk = previous?.failure_risk_score ?? null;

  const riskDifference =
    previousRisk !== null ? riskScore - previousRisk : null;

  const hypotheses = getHypotheses(latest);

  const rankedHypotheses = useMemo(
    () =>
      [...hypotheses].sort(
        (a, b) => (b.evidence_score ?? 0) - (a.evidence_score ?? 0),
      ),
    [hypotheses],
  );

  const leadingHypothesis = latest?.leading_hypothesis
    ? hypotheses.find(
        (item) =>
          item.failure_mode?.toLowerCase() ===
          latest.leading_hypothesis?.toLowerCase(),
      )
    : undefined;

  const report = latest?.investigation_report as
    | InvestigationReport
    | undefined;

  const supportingEvidence =
    leadingHypothesis?.supporting_evidence ?? [];

  const conflictingEvidence =
    leadingHypothesis?.conflicting_evidence ?? [];

  const limitations = report?.limitations ?? [];

  const riskData = useMemo(
    () =>
      records.map((record) => ({
        time: formatElapsed(record.timestamp),
        risk: Number(record.failure_risk_score.toFixed(4)),
      })),
    [records],
  );

  const condition = latest
    ? latest.alert_active
      ? "ALERT ACTIVE"
      : formatLabel(latest.alert_state).toUpperCase()
    : "AWAITING INFERENCE";

  const riskTone = !latest
    ? "neutral"
    : riskScore >= ALERT_THRESHOLD
      ? "red"
      : riskScore >= 0.6
        ? "amber"
        : "green";

  const anomalyState = latest
    ? latest.anomaly_detected
      ? "ANOMALY DETECTED"
      : "NO ANOMALY"
    : "NO DATA";

  const activeEventCount = events.filter(
    (event) => event.to_state === "ACTIVE",
  ).length;

  const latestEvent = events.length > 0 ? events[events.length - 1] : null;

  const apiStatus = error
    ? "API UNAVAILABLE"
    : machinesLoading || loading || runsLoading
      ? "CONNECTING"
      : selectedMachineId && selectedRunId
        ? "API DATA SYNCED"
        : "NO MACHINE DATA";

  // --------------------------------------------------
  // RENDER
  // --------------------------------------------------

  return (
    <main className="cm-shell">
      <NavigationRail />

      <div className="cm-workspace">
        <header className="cm-topbar">
          <div className="cm-breadcrumb">
            <span>CAUSALMIND</span>
            <span className="cm-slash">/</span>
            OPERATIONS CENTER
          </div>

          <div className="cm-topbar-actions">
            <div className="cm-connection">
              <span
                className="cm-connection-dot"
                style={{
                  background: error
                    ? "#e36d62"
                    : loading || machinesLoading || runsLoading
                      ? "#e9a642"
                      : "#55c69a",
                }}
              />
              {apiStatus}
            </div>

            <div className="cm-run-identity">
              <label htmlFor="cm-machine-select">MACHINE</label>

              <select
                id="cm-machine-select"
                className="cm-run-select"
                value={selectedMachineId}
                onChange={(event) => handleMachineChange(event.target.value)}
                disabled={machinesLoading || machines.length === 0}
              >
                {machines.length === 0 && (
                  <option value="">
                    {machinesLoading ? "LOADING..." : "NO MACHINES"}
                  </option>
                )}

                {machines.map((machine) => (
                  <option
                    key={machine.machine_id}
                    value={machine.machine_id}
                  >
                    {machine.machine_id}
                  </option>
                ))}
              </select>

              <i />

              <label htmlFor="cm-run-select">RUN</label>

              <select
                id="cm-run-select"
                className="cm-run-select"
                value={selectedRunId}
                onChange={(event) => handleRunChange(event.target.value)}
                disabled={runsLoading || machineRuns.length === 0}
              >
                {machineRuns.length === 0 && (
                  <option value="">
                    {runsLoading ? "LOADING..." : "NO RUNS"}
                  </option>
                )}

                {machineRuns.map((run) => (
                  <option key={run.run_id} value={run.run_id}>
                    {run.run_id}
                  </option>
                ))}
              </select>
            </div>

            <button
              className="cm-refresh-button"
              onClick={() => void loadData(false)}
              disabled={
                loading ||
                refreshing ||
                !selectedMachineId ||
                !selectedRunId
              }
            >
              <RefreshCw
                size={14}
                className={refreshing ? "cm-spinning" : ""}
              />
              <span>{refreshing ? "SYNCING" : "REFRESH"}</span>
            </button>
          </div>
        </header>

        <section className="cm-page-heading" id="overview">
          <div>
            <div className="cm-eyebrow">
              <span className="cm-eyebrow-line" />
              INDUSTRIAL INTELLIGENCE PLATFORM
            </div>

            <h1>
              Operations <em>center.</em>
            </h1>

            <p>
              Predictive monitoring, anomaly detection and causal failure
              investigation.
            </p>
          </div>

          <div className="cm-heading-status">
            <div className="cm-heading-status-label">CURRENT MACHINE STATE</div>

            <div className="cm-heading-state">
              <span
                className={`cm-state-indicator ${
                  latest?.alert_active ? "cm-state-alert" : ""
                }`}
              />
              {condition}
            </div>

            <div className="cm-heading-subtext">
              {loading
                ? "Retrieving persisted inference"
                : latest
                  ? `Latest inference at ${formatElapsed(latest.timestamp)}`
                  : "No persisted inference available"}
            </div>
          </div>
        </section>

        {error && (
          <div className="cm-error">
            <AlertTriangle size={19} />
            <div>
              <strong>BACKEND DATA UNAVAILABLE</strong>
              <p>{error}</p>
            </div>
            <button onClick={() => void loadData()}>
              RETRY <RefreshCw size={13} />
            </button>
          </div>
        )}

        {!machinesLoading && machines.length === 0 && !error && (
          <div className="cm-error">
            <AlertTriangle size={19} />
            <div>
              <strong>NO PERSISTED MACHINES</strong>
              <p>
                No machines with persisted inference data were found.
              </p>
            </div>
          </div>
        )}

        {selectedMachine && (
          <div className="cm-machine-context">
            <span>SELECTED MACHINE</span>
            <strong>{selectedMachine.machine_id}</strong>
            <i />
            <span>AVAILABLE RUNS</span>
            <strong>{selectedMachine.run_count}</strong>
            <i />
            <span>SELECTED RUN</span>
            <strong>{selectedRunId || "--"}</strong>
          </div>
        )}

        <section
          className="cm-metrics-grid"
          aria-label="Machine intelligence metrics"
        >
          <MetricCard
            label="FAILURE RISK MODEL SCORE"
            value={formatScore(latest?.failure_risk_score)}
            detail="Model output · range 0–1"
            icon={<ShieldAlert size={18} />}
            tone={riskTone}
            status={
              latest
                ? riskScore >= ALERT_THRESHOLD
                  ? "ABOVE REFERENCE"
                  : "BELOW REFERENCE"
                : "WAITING"
            }
          />

          <MetricCard
            label="ANOMALY DETECTION"
            value={
              latest
                ? latest.anomaly_detected
                  ? "DETECTED"
                  : "NORMAL"
                : "--"
            }
            detail={latest?.detector_name ?? "Detector unavailable"}
            icon={<Radar size={18} />}
            tone={latest?.anomaly_detected ? "red" : "cyan"}
            status={latest ? anomalyState : "WAITING"}
          />

          <MetricCard
            label="ALERT LIFECYCLE"
            value={latest ? formatLabel(latest.alert_state).toUpperCase() : "--"}
            detail={
              latest?.alert_active
                ? "An active alert is recorded"
                : "No active alert recorded"
            }
            icon={<Bell size={18} />}
            tone={latest?.alert_active ? "red" : "green"}
            status={latest?.alert_active ? "ACTIVE" : "INACTIVE"}
          />

          <MetricCard
            label="CAUSAL HYPOTHESIS"
            value={
              latest?.leading_hypothesis
                ? formatLabel(latest.leading_hypothesis).toUpperCase()
                : "UNRESOLVED"
            }
            detail={
              latest?.leading_evidence_score != null
                ? `Evidence score ${latest.leading_evidence_score.toFixed(2)}`
                : "No leading hypothesis"
            }
            icon={<GitBranch size={18} />}
            tone="amber"
            status={latest ? "HEURISTIC" : "WAITING"}
          />
        </section>

        <section className="cm-primary-grid" id="monitoring">
          <article className="cm-panel cm-risk-panel">
            <div className="cm-panel-heading">
              <div>
                <SectionLabel number="01">FAILURE PREDICTION</SectionLabel>
                <h2>Machine risk <em>assessment.</em></h2>
              </div>

              <div className="cm-panel-index">01 / 04</div>
            </div>

            <div className="cm-risk-content">
              <div className="cm-risk-display">
                <div
                  className="cm-risk-orbit"
                  style={
                    {
                      "--risk-angle": `${riskPercent * 3.6}deg`,
                    } as React.CSSProperties
                  }
                >
                  <div className="cm-risk-orbit-inner">
                    <div className="cm-risk-number">
                      {latest ? riskScore.toFixed(2) : "--"}
                    </div>
                    <div className="cm-risk-caption">MODEL SCORE / 1.00</div>
                  </div>
                </div>

                <div className="cm-risk-summary">
                  <div className={`cm-risk-tag cm-risk-tag-${riskTone}`}>
                    {latest
                      ? riskScore >= ALERT_THRESHOLD
                        ? "HIGH MODEL SIGNAL"
                        : riskScore >= 0.6
                          ? "ELEVATED MODEL SIGNAL"
                          : "BELOW ALERT REFERENCE"
                      : "NO INFERENCE"}
                  </div>

                  <p>
                    {latest
                      ? "This is the failure prediction model output on a 0–1 scale. It is not a calibrated probability of physical failure."
                      : "Persisted model output will appear here after the first inference."}
                  </p>

                  {riskDifference !== null && (
                    <div className="cm-risk-change">
                      {riskDifference >= 0 ? (
                        <ArrowUpRight size={15} />
                      ) : (
                        <ArrowDownRight size={15} />
                      )}
                      <strong>
                        {riskDifference >= 0 ? "+" : ""}
                        {riskDifference.toFixed(3)}
                      </strong>
                      <span>score change since previous record</span>
                    </div>
                  )}
                </div>
              </div>

              <div className="cm-threshold-block">
                <div className="cm-threshold-heading">
                  <span>ALERT ACTIVATION REFERENCE</span>
                  <strong>{ALERT_THRESHOLD.toFixed(2)}</strong>
                </div>

                <div className="cm-threshold-track">
                  <div
                    className="cm-threshold-fill"
                    style={{ width: `${riskPercent}%` }}
                  />
                  <div className="cm-threshold-marker" />
                </div>

                <div className="cm-threshold-labels">
                  <span>0.00</span>
                  <span>0.50</span>
                  <span>0.85</span>
                  <span>1.00</span>
                </div>
              </div>
            </div>
          </article>

          <article className="cm-panel cm-condition-panel">
            <div className="cm-panel-heading">
              <div>
                <SectionLabel number="02">SYSTEM CONDITION</SectionLabel>
                <h2>Machine <em>status.</em></h2>
              </div>
              <Signal size={19} className="cm-panel-icon" />
            </div>

            <div className="cm-condition-main">
              <div className="cm-condition-icon">
                {latest?.alert_active ? (
                  <AlertTriangle size={24} />
                ) : (
                  <Activity size={24} />
                )}
              </div>

              <div>
                <div className="cm-condition-label">ALERT LIFECYCLE</div>
                <div className="cm-condition-value">
                  {latest ? formatLabel(latest.alert_state).toUpperCase() : "--"}
                </div>
              </div>
            </div>

            <div className="cm-condition-rows">
              <div>
                <span>Alert active</span>
                <strong>
                  {latest ? (latest.alert_active ? "YES" : "NO") : "--"}
                </strong>
              </div>

              <div>
                <span>Latest transition</span>
                <strong>
                  {latestEvent
                    ? `${formatLabel(latestEvent.from_state)} → ${formatLabel(latestEvent.to_state)}`
                    : "No event"}
                </strong>
              </div>

              <div>
                <span>Recovery observations</span>
                <strong>{latest?.recovery_observations ?? "--"}</strong>
              </div>

              <div>
                <span>Active since</span>
                <strong>
                  {latest?.active_since != null
                    ? formatElapsed(latest.active_since)
                    : "--"}
                </strong>
              </div>

              <div>
                <span>Detector</span>
                <strong>{latest?.detector_name ?? "--"}</strong>
              </div>
            </div>

            <div className="cm-condition-footer">
              <span className="cm-footer-dot" />
              {latest
                ? latest.alert_active
                  ? "ACTIVE ALERT IN PERSISTED STATE"
                  : "PERSISTED LIFECYCLE STATE"
                : "AWAITING DATA"}
            </div>
          </article>
        </section>

        <section className="cm-panel cm-chart-panel">
          <div className="cm-panel-heading">
            <div>
              <SectionLabel number="03">TEMPORAL ANALYSIS</SectionLabel>
              <h2>Failure risk <em>trajectory.</em></h2>
              <p className="cm-panel-description">
                Historical model scores across persisted inference records.
              </p>
            </div>

            <div className="cm-chart-summary">
              <span>RECORDS</span>
              <strong>{records.length}</strong>
            </div>
          </div>

          <div className="cm-chart-area">
            {riskData.length > 0 ? (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart
                  data={riskData}
                  margin={{ top: 14, right: 12, left: -18, bottom: 2 }}
                >
                  <defs>
                    <linearGradient
                      id="cmRiskGradient"
                      x1="0"
                      y1="0"
                      x2="0"
                      y2="1"
                    >
                      <stop offset="0%" stopColor="#e9a642" stopOpacity={0.3} />
                      <stop offset="95%" stopColor="#e9a642" stopOpacity={0.01} />
                    </linearGradient>
                  </defs>

                  <CartesianGrid
                    stroke="#27313b"
                    strokeDasharray="3 6"
                    vertical={false}
                  />

                  <XAxis
                    dataKey="time"
                    axisLine={false}
                    tickLine={false}
                    tick={{
                      fill: "#82909b",
                      fontSize: 10,
                      fontFamily: "monospace",
                    }}
                    minTickGap={35}
                  />

                  <YAxis
                    domain={[0, 1.1]}
                    ticks={[0, 0.25, 0.5, 0.75, 1]}
                    axisLine={false}
                    tickLine={false}
                    tick={{
                      fill: "#82909b",
                      fontSize: 10,
                      fontFamily: "monospace",
                    }}
                    tickFormatter={(value) => Number(value).toFixed(2)}
                  />

                  <Tooltip
                    contentStyle={{
                      background: "#111922",
                      border: "1px solid #34424d",
                      borderRadius: 4,
                      color: "#e8edf0",
                      fontSize: 12,
                    }}
                    formatter={(value) => [
                      Number(value).toFixed(3),
                      "Model risk score",
                    ]}
                    labelStyle={{ color: "#9aa8b2" }}
                  />

                  <ReferenceLine
                    y={ALERT_THRESHOLD}
                    stroke="#d17d56"
                    strokeDasharray="5 5"
                    label={{
                      value: "0.85 REFERENCE",
                      fill: "#d99470",
                      fontSize: 10,
                      position: "insideTopRight",
                    }}
                  />

                  <Area
                    type="monotone"
                    dataKey="risk"
                    stroke="#e9a642"
                    strokeWidth={2.5}
                    fill="url(#cmRiskGradient)"
                    activeDot={{
                      r: 5,
                      fill: "#e9a642",
                      stroke: "#111922",
                      strokeWidth: 2,
                    }}
                    dot={{
                      r: 2,
                      fill: "#e9a642",
                      stroke: "#111922",
                      strokeWidth: 1,
                    }}
                  />
                </AreaChart>
              </ResponsiveContainer>
            ) : (
              <div className="cm-chart-empty">
                <Activity size={24} />
                <strong>
                  {loading ? "LOADING INFERENCE HISTORY" : "NO INFERENCE HISTORY"}
                </strong>
                <span>
                  {loading
                    ? "Retrieving records from the API."
                    : "The chart will populate when inference records are persisted."}
                </span>
              </div>
            )}
          </div>

          <div className="cm-chart-footer">
            <span>
              <i className="cm-legend-risk" /> MODEL RISK SCORE
            </span>
            <span>
              <i className="cm-legend-threshold" /> ALERT REFERENCE
            </span>
            <span>ELAPSED SIMULATION TIME</span>
          </div>
        </section>

        <section className="cm-lower-grid">
          <article className="cm-panel cm-investigation-panel" id="investigation">
            <div className="cm-panel-heading">
              <div>
                <SectionLabel number="04">CAUSAL INTELLIGENCE</SectionLabel>
                <h2>Failure <em>investigation.</em></h2>
              </div>

              <Link
                href={`/investigation?machineId=${encodeURIComponent(selectedMachineId)}&runId=${encodeURIComponent(selectedRunId)}`}
                className="cm-text-link"
              >
                EXPLORE <GitBranch size={13} />
              </Link>
            </div>

            <div className="cm-leading-hypothesis">
              <div className="cm-hypothesis-icon">
                <GitBranch size={20} />
              </div>

              <div className="cm-leading-content">
                <span>LEADING HYPOTHESIS</span>
                <strong>
                  {latest?.leading_hypothesis
                    ? formatLabel(latest.leading_hypothesis).toUpperCase()
                    : "INSUFFICIENT EVIDENCE"}
                </strong>
                <p>
                  {latest?.investigation_summary ??
                    "Investigation results will appear after inference."}
                </p>
              </div>
            </div>

            <div className="cm-subsection-title">
              <span>HYPOTHESIS RANKING</span>
              <span>{rankedHypotheses.length} CANDIDATES</span>
            </div>

            {rankedHypotheses.length > 0 ? (
              <div className="cm-hypothesis-list">
                {rankedHypotheses.map((item, index) => {
                  const score = clamp((item.evidence_score ?? 0) * 100);

                  return (
                    <div
                      className="cm-hypothesis-row"
                      key={item.failure_mode ?? index}
                    >
                      <div className="cm-hypothesis-row-top">
                        <span>{formatLabel(item.failure_mode).toUpperCase()}</span>
                        <strong>
                          {(item.evidence_score ?? 0).toFixed(2)}
                        </strong>
                      </div>

                      <div className="cm-hypothesis-track">
                        <div style={{ width: `${score}%` }} />
                      </div>

                      <p>{item.explanation ?? "No explanation available."}</p>
                    </div>
                  );
                })}
              </div>
            ) : (
              <div className="cm-inline-empty">
                No hypothesis results are available for this inference.
              </div>
            )}

            <div className="cm-evidence-summary">
              <div>
                <span>SUPPORTING EVIDENCE</span>
                <strong>{supportingEvidence.length}</strong>
              </div>
              <div>
                <span>CONFLICTING EVIDENCE</span>
                <strong>{conflictingEvidence.length}</strong>
              </div>
              <div>
                <span>REPORT LIMITATIONS</span>
                <strong>{limitations.length}</strong>
              </div>
            </div>

            {supportingEvidence.length > 0 && (
              <div className="cm-evidence-preview">
                <div className="cm-subsection-title">
                  <span>SUPPORTING SIGNALS</span>
                  <span>LEADING HYPOTHESIS</span>
                </div>

                {supportingEvidence.slice(0, 3).map((item, index) => (
                  <div
                    className="cm-evidence-item"
                    key={item.evidence_id ?? `${item.variable}-${index}`}
                  >
                    <CheckCircle2 size={14} />
                    <div>
                      <strong>{formatLabel(item.variable)}</strong>
                      <span>
                        {item.explanation ??
                          item.direction ??
                          "Supporting evidence"}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            )}

            <div className="cm-investigation-disclaimer">
              Heuristic evidence ranking is not a confirmed physical root cause
              or calibrated failure probability.
            </div>
          </article>

          <article className="cm-panel cm-inference-panel">
            <div className="cm-panel-heading">
              <div>
                <SectionLabel number="05">MODEL OUTPUTS</SectionLabel>
                <h2>Inference <em>details.</em></h2>
              </div>
              <Zap size={18} className="cm-panel-icon" />
            </div>

            <p className="cm-panel-description">
              Persisted inference outputs. These are model and lifecycle
              values, not raw physical sensor measurements.
            </p>

            <div className="cm-output-list">
              <div className="cm-output-row">
                <div className="cm-output-icon">
                  <ShieldAlert size={16} />
                </div>
                <div className="cm-output-info">
                  <strong>Failure risk score</strong>
                  <span>Prediction model · scale 0–1</span>
                </div>
                <div className="cm-output-value">
                  {formatScore(latest?.failure_risk_score)}
                </div>
              </div>

              <div className="cm-output-row">
                <div className="cm-output-icon">
                  <Radar size={16} />
                </div>
                <div className="cm-output-info">
                  <strong>Anomaly score</strong>
                  <span>{latest?.detector_name ?? "Anomaly detector"}</span>
                </div>
                <div className="cm-output-value">
                  {latest?.anomaly_score.toFixed(4) ?? "--"}
                </div>
              </div>

              <div className="cm-output-row">
                <div className="cm-output-icon">
                  <Bell size={16} />
                </div>
                <div className="cm-output-info">
                  <strong>Alert status</strong>
                  <span>Lifecycle state</span>
                </div>
                <div className="cm-output-value">
                  {latest?.alert_active ? "ACTIVE" : latest ? "INACTIVE" : "--"}
                </div>
              </div>

              <div className="cm-output-row">
                <div className="cm-output-icon">
                  <Clock3 size={16} />
                </div>
                <div className="cm-output-info">
                  <strong>Recovery observations</strong>
                  <span>Consecutive recovery count</span>
                </div>
                <div className="cm-output-value">
                  {latest?.recovery_observations ?? "--"}
                </div>
              </div>
            </div>

            <div className="cm-output-footer">
              <Waves size={15} />
              <span>POSTGRESQL PERSISTED INFERENCE</span>
            </div>

            <Link
              href={`/investigation?machineId=${encodeURIComponent(selectedMachineId)}&runId=${encodeURIComponent(selectedRunId)}`}
              className="cm-investigation-button"
            >
              OPEN INVESTIGATION WORKSPACE
              <GitBranch size={15} />
            </Link>
          </article>
        </section>

        <section className="cm-panel cm-events-panel" id="events">
          <div className="cm-panel-heading">
            <div>
              <SectionLabel number="06">ALERT HISTORY</SectionLabel>
              <h2>Lifecycle <em>events.</em></h2>
            </div>

            <div className="cm-event-count">
              <span>{events.length}</span>
              <small>RECORDED EVENTS</small>
            </div>
          </div>

          {events.length > 0 ? (
            <div className="cm-event-list">
              {events.slice(-6).reverse().map((event, index) => (
                <div
                  className="cm-event-row"
                  key={`${event.timestamp}-${index}`}
                >
                  <div
                    className={`cm-event-marker ${
                      event.to_state === "ACTIVE"
                        ? "cm-event-marker-alert"
                        : "cm-event-marker-normal"
                    }`}
                  />

                  <div className="cm-event-time">
                    {formatElapsed(event.timestamp)}
                  </div>

                  <div className="cm-event-transition">
                    {event.from_state
                      ? `${formatLabel(event.from_state)} → ${formatLabel(event.to_state)}`
                      : `State: ${formatLabel(event.to_state)}`}
                  </div>

                  <div className="cm-event-reason">
                    {formatLabel(event.reason)}
                  </div>

                  <div className="cm-event-score">
                    {formatScore(event.score)}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div className="cm-inline-empty">
              {loading
                ? "Retrieving alert history..."
                : "No alert lifecycle transitions have been recorded for this run."}
            </div>
          )}

          <div className="cm-events-footer">
            <span>
              <i className="cm-legend-alert" /> ACTIVATION TRANSITIONS
            </span>
            <span>
              <i className="cm-legend-normal" /> OTHER TRANSITIONS
            </span>
            <span>{activeEventCount} ACTIVATIONS IN HISTORY</span>
          </div>
        </section>

        <footer className="cm-footer">
          <div className="cm-footer-brand">
            <span className="cm-footer-logo">C.</span>
            <span>CAUSALMIND</span>
            <i />
            INDUSTRIAL AI
          </div>

          <div className="cm-footer-meta">
            <span>
              {refreshing ? "SYNCHRONIZING" : "AUTO REFRESH · 10 SECONDS"}
            </span>
            <i />
            <span>SYNTHETIC SIMULATOR DATA</span>
            <i />
            <span>
              {lastUpdated
                ? `UPDATED ${lastUpdated.toLocaleTimeString()}`
                : "WAITING FOR DATA"}
            </span>
          </div>
        </footer>
      </div>
    </main>
  );  
}
