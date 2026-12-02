
"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  Activity,
  ArrowLeft,
  CheckCircle2,
  GitBranch,
  RefreshCw,
  ShieldAlert,
  TriangleAlert,
} from "lucide-react";

import { getHistory, type InferenceRecord } from "@/lib/api";
import CausalGraphExplorer from "@/components/CausalGraphExplorer";

type Evidence = {
  evidence_id?: string;
  variable?: string;
  direction?: string;
  observed_value?: number;
  reference_value?: number;
  explanation?: string;
  evidence_source?: string;
};

type Hypothesis = {
  failure_mode?: string;
  evidence_score?: number;
  explanation?: string;
  supporting_evidence?: Evidence[];
  conflicting_evidence?: Evidence[];
  relevant_relationship_ids?: string[];
  limitations?: string[];
};

type InvestigationReport = {
  hypotheses?: Hypothesis[];
  limitations?: string[];
};

function getReport(record: InferenceRecord | null) {
  return record?.investigation_report as
    | InvestigationReport
    | undefined;
}

function formatMode(value?: string) {
  return value?.replaceAll("_", " ") ?? "Unknown";
}

function formatValue(value?: number) {
  return value == null || !Number.isFinite(value)
    ? "--"
    : value.toFixed(3);
}

function EvidenceList({
  title,
  items,
  emptyMessage,
}: {
  title: string;
  items: Evidence[];
  emptyMessage: string;
}) {
  return (
    <section className="iw-section">
      <div className="iw-section-heading">{title}</div>

      {items.length === 0 ? (
        <div className="iw-empty">{emptyMessage}</div>
      ) : (
        items.map((item, index) => (
          <article
            className="iw-evidence"
            key={item.evidence_id ?? `${item.variable}-${index}`}
          >
            <div className="iw-evidence-top">
              <strong>{formatMode(item.variable)}</strong>
              <span>{item.direction ?? "EVIDENCE"}</span>
            </div>

            <p>{item.explanation ?? "No explanation supplied."}</p>

            <div className="iw-evidence-values">
              <span>OBSERVED: {formatValue(item.observed_value)}</span>
              <span>REFERENCE: {formatValue(item.reference_value)}</span>
            </div>

            {item.evidence_source && (
              <small>SOURCE: {item.evidence_source}</small>
            )}
          </article>
        ))
      )}
    </section>
  );
}

export default function InvestigationPage() {
  const [record, setRecord] = useState<InferenceRecord | null>(null);

  const [machineId, setMachineId] = useState("");
  const [runId, setRunId] = useState("");
  const [selectionReady, setSelectionReady] = useState(false);

  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [selectedFailureMode, setSelectedFailureMode] =
    useState<string | null>(null);

  // --------------------------------------------------
  // READ MACHINE AND RUN SELECTION FROM URL
  // --------------------------------------------------

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);

    setMachineId(params.get("machineId") || "machine-001");
    setRunId(params.get("runId") || "run-001");
    setSelectionReady(true);
  }, []);

  // --------------------------------------------------
  // LOAD INVESTIGATION FOR SELECTED MACHINE AND RUN
  // --------------------------------------------------

  const loadInvestigation = useCallback(
    async (initial = false) => {
      if (!selectionReady || !machineId || !runId) {
        return;
      }

      if (initial) {
        setLoading(true);
      } else {
        setRefreshing(true);
      }

      setError(null);

      try {
        const history = await getHistory(machineId, runId, 1);

        setRecord(
          history.length > 0 ? history[history.length - 1] : null,
        );

        setSelectedFailureMode(null);
      } catch (err) {
        setError(
          err instanceof Error
            ? err.message
            : "Unable to load investigation.",
        );
      } finally {
        setLoading(false);
        setRefreshing(false);
      }
    },
    [machineId, runId, selectionReady],
  );

  useEffect(() => {
    if (selectionReady) {
      void loadInvestigation(true);
    }
  }, [loadInvestigation, selectionReady]);

  // --------------------------------------------------
  // DERIVED INVESTIGATION DATA
  // --------------------------------------------------

  const report = getReport(record);

  const hypotheses = [...(report?.hypotheses ?? [])].sort(
    (a, b) => (b.evidence_score ?? 0) - (a.evidence_score ?? 0),
  );

  const leading = record?.leading_hypothesis
    ? hypotheses.find(
        (item) =>
          item.failure_mode?.toLowerCase() ===
          record.leading_hypothesis?.toLowerCase(),
      )
    : undefined;

  const selectedHypothesis =
    hypotheses.find(
      (item) => item.failure_mode === selectedFailureMode,
    ) ??
    leading ??
    hypotheses[0];

  const selectedIsLeading =
    selectedHypothesis?.failure_mode?.toLowerCase() ===
    record?.leading_hypothesis?.toLowerCase();

  const selectedRelationshipIds =
    selectedHypothesis?.relevant_relationship_ids ?? [];

  // --------------------------------------------------
  // RENDER
  // --------------------------------------------------

  return (
    <main className="iw-shell">
      <header className="iw-topbar">
        <Link href="/" className="iw-back">
          <ArrowLeft size={15} />
          MACHINE OVERVIEW
        </Link>

        <div className="iw-brand">
          CAUSALMIND <span>/</span> INVESTIGATION
        </div>

        <button
          className="iw-refresh"
          onClick={() => void loadInvestigation()}
          disabled={loading || refreshing || !selectionReady}
        >
          <RefreshCw size={14} />
          {refreshing ? "REFRESHING" : "REFRESH"}
        </button>
      </header>

      <div className="iw-content">
        <div className="iw-overline">
          <span>01</span> FAILURE ANALYSIS WORKSPACE
        </div>

        <div className="iw-title-row">
          <div>
            <h1>
              Investigation <em>report.</em>
            </h1>
            <p>
              Evidence-led assessment of potential industrial machine
              failure mechanisms.
            </p>
          </div>

          <div className="iw-machine-tag">
            <span>MACHINE</span>
            {machineId || "LOADING"}
            <small>RUN {runId || "LOADING"}</small>
          </div>
        </div>

        {error && (
          <div className="iw-error">
            <TriangleAlert size={17} />
            <div>
              <strong>INVESTIGATION DATA UNAVAILABLE</strong>
              <p>{error}</p>
            </div>
          </div>
        )}

        {loading ? (
          <div className="iw-loading">
            LOADING INVESTIGATION REPORT...
          </div>
        ) : !record ? (
          <div className="iw-loading">
            NO INFERENCE RECORD FOUND FOR {machineId} / {runId}.
            RUN AN INFERENCE FIRST.
          </div>
        ) : (
          <>
            <section className="iw-summary-grid">
              <div className="iw-summary-card">
                <span>FAILURE RISK SCORE</span>
                <strong className="iw-risk">
                  {(record.failure_risk_score * 100).toFixed(1)}%
                </strong>
                <small>Prediction model output</small>
              </div>

              <div className="iw-summary-card">
                <span>ANOMALY DETECTION</span>
                <strong>
                  {record.anomaly_detected
                    ? "DETECTED"
                    : "NOT DETECTED"}
                </strong>
                <small>
                  Score: {record.anomaly_score.toFixed(4)}
                </small>
              </div>

              <div className="iw-summary-card">
                <span>ALERT LIFECYCLE</span>
                <strong>{formatMode(record.alert_state)}</strong>
                <small>
                  {record.alert_active
                    ? "Alert active"
                    : "No active alert"}
                </small>
              </div>

              <div className="iw-summary-card">
                <span>LEADING HYPOTHESIS</span>
                <strong>
                  {record.leading_hypothesis
                    ? formatMode(record.leading_hypothesis)
                    : "UNRESOLVED"}
                </strong>
                <small>
                  Evidence score:{" "}
                  {record.leading_evidence_score?.toFixed(3) ?? "--"}
                </small>
              </div>
            </section>

            <section className="iw-conclusion">
              <div className="iw-conclusion-icon">
                <ShieldAlert size={21} />
              </div>

              <div>
                <span>INVESTIGATION SUMMARY</span>
                <p>{record.investigation_summary}</p>
              </div>
            </section>

            <div className="iw-section-title">
              <div>
                <span>02 / HYPOTHESIS ENGINE</span>
                <h2>
                  Failure mode <em>assessment.</em>
                </h2>
              </div>

              <span className="iw-count">
                {hypotheses.length.toString().padStart(2, "0")} CANDIDATES
              </span>
            </div>

            <div className="iw-explorer-intro">
              <div>
                <GitBranch size={17} />
                <span>
                  SELECT A FAILURE MODE TO EXPLORE ITS EVIDENCE
                </span>
              </div>

              <p>
                Candidate scores are heuristic evidence scores from the
                hypothesis engine, not calibrated failure probabilities.
              </p>
            </div>

            <section className="iw-hypotheses">
              {hypotheses.length === 0 ? (
                <div className="iw-empty">
                  NO HYPOTHESES RETURNED
                </div>
              ) : (
                hypotheses.map((item, index) => {
                  const isLeading =
                    item.failure_mode?.toLowerCase() ===
                    record.leading_hypothesis?.toLowerCase();

                  const isSelected =
                    selectedFailureMode === item.failure_mode;

                  const score = Math.max(
                    0,
                    Math.min(1, item.evidence_score ?? 0),
                  );

                  return (
                    <article
                      className={`iw-hypothesis ${
                        isLeading ? "iw-leading" : ""
                      } ${isSelected ? "iw-selected" : ""}`}
                      key={item.failure_mode ?? index}
                    >
                      <div className="iw-hypothesis-head">
                        <div className="iw-rank">
                          {String(index + 1).padStart(2, "0")}
                        </div>

                        <div className="iw-hypothesis-name">
                          <span>{formatMode(item.failure_mode)}</span>

                          {isLeading && (
                            <small>LEADING HYPOTHESIS</small>
                          )}

                          {isSelected && (
                            <small className="iw-selected-label">
                              SELECTED FOR REVIEW
                            </small>
                          )}
                        </div>

                        <strong>
                          {(item.evidence_score ?? 0).toFixed(3)}
                        </strong>
                      </div>

                      <div className="iw-score-track">
                        <div
                          style={{ width: `${score * 100}%` }}
                        />
                      </div>

                      <p className="iw-hypothesis-description">
                        {item.explanation ??
                          "No explanation available."}
                      </p>

                      <div className="iw-evidence-counts">
                        <span>
                          SUPPORTING:{" "}
                          {item.supporting_evidence?.length ?? 0}
                        </span>
                        <span>
                          CONFLICTING:{" "}
                          {item.conflicting_evidence?.length ?? 0}
                        </span>
                        <span>
                          RELATIONSHIPS:{" "}
                          {item.relevant_relationship_ids?.length ?? 0}
                        </span>
                      </div>

                      <button
                        type="button"
                        className="iw-inspect-button"
                        onClick={() =>
                          setSelectedFailureMode(item.failure_mode ?? null)
                        }
                        aria-pressed={isSelected}
                      >
                        {isSelected ? (
                          <>
                            <CheckCircle2 size={13} />
                            VIEWING EVIDENCE
                          </>
                        ) : (
                          "INSPECT EVIDENCE"
                        )}
                      </button>
                    </article>
                  );
                })
              )}
            </section>

            <div className="iw-section-title">
              <div>
                <span>03 / EVIDENCE REVIEW</span>
                <h2>
                  Diagnostic <em>evidence.</em>
                </h2>
              </div>

              <span className="iw-count">
                {selectedHypothesis
                  ? formatMode(selectedHypothesis.failure_mode)
                  : "NO HYPOTHESIS SELECTED"}
              </span>
            </div>

            {selectedHypothesis && (
              <section className="iw-selected-summary">
                <div>
                  <span>SELECTED FAILURE MODE</span>
                  <h3>
                    {formatMode(selectedHypothesis.failure_mode)}
                  </h3>
                  <p>
                    {selectedHypothesis.explanation ??
                      "No hypothesis explanation available."}
                  </p>
                </div>

                <div className="iw-selected-score">
                  <span>HEURISTIC SCORE</span>
                  <strong>
                    {(selectedHypothesis.evidence_score ?? 0).toFixed(3)}
                  </strong>
                  <small>
                    {selectedIsLeading
                      ? "LEADING CANDIDATE"
                      : "ALTERNATIVE CANDIDATE"}
                  </small>
                </div>
              </section>
            )}

            <section className="iw-evidence-grid">
              <EvidenceList
                title="SUPPORTING EVIDENCE"
                items={selectedHypothesis?.supporting_evidence ?? []}
                emptyMessage="No supporting evidence was returned for this hypothesis."
              />

              <EvidenceList
                title="CONFLICTING EVIDENCE"
                items={selectedHypothesis?.conflicting_evidence ?? []}
                emptyMessage="No conflicting evidence was returned for this hypothesis."
              />
            </section>

            <section className="iw-section iw-relationships">
              <div className="iw-section-heading">
                <GitBranch size={16} />
                RELEVANT CAUSAL RELATIONSHIPS
              </div>

              {selectedRelationshipIds.length > 0 ? (
                <div className="iw-relationship-list">
                  {selectedRelationshipIds.map((id) => (
                    <span key={id}>
                      {id.replaceAll("_", " ")}
                    </span>
                  ))}
                </div>
              ) : (
                <div className="iw-empty">
                  No relationships available for this hypothesis.
                </div>
              )}

              <p className="iw-relationship-note">
                These identifiers refer to relationships considered by
                the existing simulator-based hypothesis engine. They
                do not establish real-world causation.
              </p>
            </section>

            <div className="iw-section-title">
              <div>
                <span>04 / CAUSAL STRUCTURE</span>
                <h2>
                  Simulator <em>relationship graph.</em>
                </h2>
              </div>

              <span className="iw-count">
                INTERACTIVE EXPLORER
              </span>
            </div>

            <CausalGraphExplorer
              relationshipIds={selectedRelationshipIds}
            />

            {selectedHypothesis?.limitations &&
              selectedHypothesis.limitations.length > 0 && (
                <section className="iw-section iw-limitations">
                  <div className="iw-section-heading">
                    <TriangleAlert size={16} />
                    SELECTED HYPOTHESIS LIMITATIONS
                  </div>

                  {selectedHypothesis.limitations.map(
                    (item, index) => (
                      <div
                        className="iw-limitation"
                        key={`${index}-${item}`}
                      >
                        <span>!</span>
                        {item}
                      </div>
                    ),
                  )}
                </section>
              )}

            <section className="iw-section iw-limitations">
              <div className="iw-section-heading">
                <Activity size={16} />
                MODEL LIMITATIONS & INTERPRETATION
              </div>

              {(report?.limitations ?? []).map(
                (item, index) => (
                  <div
                    className="iw-limitation"
                    key={`${index}-${item}`}
                  >
                    <span>!</span>
                    {item}
                  </div>
                ),
              )}

              {(!report?.limitations ||
                report.limitations.length === 0) && (
                <div className="iw-empty">
                  No limitations were returned.
                </div>
              )}
            </section>

            <footer className="iw-footer">
              <span>CAUSALMIND / {machineId}</span>
              <span>
                SIMULATOR TIME: T+{record.timestamp.toFixed(0)}s
              </span>
              <span>
                SYNTHETIC DATA / NOT INDUSTRIALLY VALIDATED
              </span>
            </footer>
          </>
        )}
      </div>
    </main>
  );
}
