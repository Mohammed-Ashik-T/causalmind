
const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export interface SensorObservation {
  time_seconds: number;
  temperature_c: number;
  vibration_mm_s: number;
  motor_current_a: number;
  operating_load: number;
  lubrication_quality: number;
  cooling_effectiveness: number;
  bearing_health: number;
}

export interface InferenceRecord {
  timestamp: number;
  failure_risk_score: number;
  anomaly_score: number;
  anomaly_detected: boolean;
  detector_name: string;
  alert_state: string;
  alert_active: boolean;
  active_since: number | null;
  recovery_started_at: number | null;
  recovery_observations: number;
  transition: string | null;
  leading_hypothesis: string | null;
  leading_evidence_score: number | null;
  investigation_summary: string;
  investigation_report: Record<string, unknown>;
}

export interface AlertEvent {
  timestamp: number;
  from_state: string | null;
  to_state: string;
  score: number;
  reason: string;
}

export interface FleetAlert extends AlertEvent {
  machine_id: string;
  run_id: string;
  recorded_at: string;
}

export interface MachineSummary {
  machine_id: string;
  created_at: string;
  run_count: number;
  latest_run_id: string | null;
  latest_inference: LatestInference | null;
}

export interface LatestInference {
  timestamp: number;
  failure_risk_score: number;
  anomaly_score: number;
  anomaly_detected: boolean;
  detector_name: string;
  alert_state: string;
  alert_active: boolean;
  active_since: number | null;
  leading_hypothesis: string | null;
  leading_evidence_score: number | null;
  investigation_summary: string;
}

export interface MachineRun {
  run_id: string;
  created_at: string;
  latest_inference: LatestInference | null;
}

interface MachinesResponse {
  total_machines: number;
  machines: MachineSummary[];
}

interface MachineRunsResponse {
  machine_id: string;
  total_runs: number;
  runs: MachineRun[];
}

interface HistoryResponse {
  machine_id: string;
  run_id: string;
  limit: number;
  before_timestamp: number | null;
  records: InferenceRecord[];
}

interface AlertsResponse {
  machine_id: string;
  run_id: string;
  limit: number;
  before_timestamp: number | null;
  events: AlertEvent[];
}

interface FleetAlertsResponse {
  total_alerts: number;
  limit: number;
  alerts: FleetAlert[];
}

async function request<T>(
  path: string,
  options: RequestInit = {},
): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...options,
    cache: "no-store",
    headers: {
      "Content-Type": "application/json",
      ...options.headers,
    },
  });

  if (!response.ok) {
    const body = await response.json().catch(() => null);

    const detail =
      body && typeof body.detail === "string"
        ? body.detail
        : `API request failed: ${response.status}`;

    throw new Error(detail);
  }

  return response.json() as Promise<T>;
}

function machineRunPath(
  machineId: string,
  runId: string,
): string {
  return (
    `/api/v1/machines/${encodeURIComponent(machineId)}` +
    `/runs/${encodeURIComponent(runId)}`
  );
}

// --------------------------------------------------
// FLEET DISCOVERY
// --------------------------------------------------

export async function getMachines(): Promise<MachineSummary[]> {
  const result = await request<MachinesResponse>(
    "/api/v1/machines",
  );

  return result.machines;
}

export async function getMachineRuns(
  machineId: string,
): Promise<MachineRun[]> {
  const result = await request<MachineRunsResponse>(
    `/api/v1/machines/${encodeURIComponent(machineId)}/runs`,
  );

  return result.runs;
}

export async function getFleetAlerts(
  limit = 100,
): Promise<FleetAlert[]> {
  const result = await request<FleetAlertsResponse>(
    `/api/v1/alerts?limit=${limit}`,
  );

  return result.alerts;
}

// --------------------------------------------------
// MACHINE INFERENCE HISTORY
// --------------------------------------------------

export async function getHistory(
  machineId: string,
  runId: string,
  limit = 100,
): Promise<InferenceRecord[]> {
  const result = await request<HistoryResponse>(
    `${machineRunPath(machineId, runId)}/history?limit=${limit}`,
  );

  return result.records;
}

// --------------------------------------------------
// MACHINE ALERT HISTORY
// --------------------------------------------------

export async function getAlerts(
  machineId: string,
  runId: string,
  limit = 100,
): Promise<AlertEvent[]> {
  const result = await request<AlertsResponse>(
    `${machineRunPath(machineId, runId)}/alerts?limit=${limit}`,
  );

  return result.events;
}

// --------------------------------------------------
// MACHINE INFERENCE
// --------------------------------------------------

export async function runInference(
  machineId: string,
  runId: string,
  observations: SensorObservation[],
): Promise<unknown> {
  if (observations.length < 60) {
    throw new Error(
      "At least 60 sensor observations are required for inference.",
    );
  }

  return request(
    `${machineRunPath(machineId, runId)}/infer`,
    {
      method: "POST",
      body: JSON.stringify({ observations }),
    },
  );
}
