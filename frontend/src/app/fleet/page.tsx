
"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  Activity,
  AlertTriangle,
  ArrowDownRight,
  ArrowLeft,
  ArrowRight,
  CheckCircle2,
  Clock3,
  Cpu,
  RefreshCw,
  ShieldAlert,
  ShieldCheck,
  Workflow,
} from "lucide-react";

import {
  getMachines,
  getFleetAlerts,
  type MachineSummary,
  type FleetAlert,
} from "@/lib/api";

function formatMode(value?: string | null) {
  if (!value) return "Unknown";

  return value.replaceAll("_", " ");
}

function formatDate(value?: string | null) {
  if (!value) return "--";

  const date = new Date(value);

  if (Number.isNaN(date.getTime())) return "--";

  return date.toLocaleString();
}

function riskLevel(value?: number | null) {
  if (value == null || !Number.isFinite(value)) return "UNKNOWN";
  if (value >= 0.75) return "HIGH";
  if (value >= 0.4) return "MODERATE";
  return "LOW";
}

function riskColor(value?: number | null) {
  if (value == null || !Number.isFinite(value)) {
    return "text-slate-400";
  }

  if (value >= 0.75) return "text-rose-400";
  if (value >= 0.4) return "text-amber-400";
  return "text-emerald-400";
}

function machineStatus(machine: MachineSummary) {
  const latest = machine.latest_inference;

  if (!latest) return "NO DATA";
  if (latest.alert_active) return "ALERT ACTIVE";
  if (latest.anomaly_detected) return "ANOMALY";
  return "OPERATIONAL";
}

function statusStyle(status: string) {
  switch (status) {
    case "ALERT ACTIVE":
      return "border-rose-400/30 bg-rose-400/10 text-rose-300";
    case "ANOMALY":
      return "border-amber-400/30 bg-amber-400/10 text-amber-300";
    case "OPERATIONAL":
      return "border-emerald-400/30 bg-emerald-400/10 text-emerald-300";
    default:
      return "border-slate-500/30 bg-slate-500/10 text-slate-400";
  }
}

function StatCard({
  label,
  value,
  description,
  icon: Icon,
  accent,
}: {
  label: string;
  value: string | number;
  description: string;
  icon: typeof Activity;
  accent: string;
}) {
  return (
    <div className="rounded-2xl border border-white/10 bg-[#111c2b] p-5">
      <div className="flex items-start justify-between">
        <div>
          <p className="text-xs font-semibold tracking-[0.16em] text-slate-400">
            {label}
          </p>
          <p className={`mt-4 text-3xl font-semibold tracking-tight ${accent}`}>
            {value}
          </p>
          <p className="mt-2 text-xs text-slate-500">{description}</p>
        </div>

        <div className="rounded-xl border border-white/10 bg-white/[0.04] p-3 text-slate-300">
          <Icon size={19} />
        </div>
      </div>
    </div>
  );
}

export default function FleetPage() {
  const [machines, setMachines] = useState<MachineSummary[]>([]);
  const [alerts, setAlerts] = useState<FleetAlert[]>([]);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastUpdated, setLastUpdated] = useState<Date | null>(null);

  const loadFleet = useCallback(async (initial = false) => {
    if (initial) {
      setLoading(true);
    } else {
      setRefreshing(true);
    }

    setError(null);

    try {
      const [machineData, alertData] = await Promise.all([
        getMachines(),
        getFleetAlerts(20),
      ]);

      setMachines(machineData);
      setAlerts(alertData);
      setLastUpdated(new Date());
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Unable to load fleet information.",
      );
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void loadFleet(true);
  }, [loadFleet]);

  useEffect(() => {
    const interval = window.setInterval(() => {
      void loadFleet();
    }, 15000);

    return () => window.clearInterval(interval);
  }, [loadFleet]);

  const activeAlerts = machines.filter(
    (machine) => machine.latest_inference?.alert_active,
  ).length;

  const anomalyMachines = machines.filter(
    (machine) =>
      !machine.latest_inference?.alert_active &&
      machine.latest_inference?.anomaly_detected,
  ).length;

  const operationalMachines = machines.filter(
    (machine) =>
      machine.latest_inference &&
      !machine.latest_inference.alert_active &&
      !machine.latest_inference.anomaly_detected,
  ).length;

  const highRiskMachines = machines.filter(
    (machine) =>
      (machine.latest_inference?.failure_risk_score ?? 0) >= 0.75,
  ).length;

  const fleetAverageRisk =
    machines.filter((machine) => machine.latest_inference).length > 0
      ? machines.reduce(
          (total, machine) =>
            total +
            (machine.latest_inference?.failure_risk_score ?? 0),
          0,
        ) /
        machines.filter((machine) => machine.latest_inference).length
      : null;

  return (
    <main className="min-h-screen bg-[#09111e] text-slate-100">
      <div className="mx-auto max-w-[1440px] px-5 py-6 sm:px-8 lg:px-10">
        {/* HEADER */}
        <header className="flex flex-wrap items-center justify-between gap-4 border-b border-white/10 pb-6">
          <div>
            <Link
              href="/"
              className="mb-5 inline-flex items-center gap-2 text-xs font-semibold tracking-wider text-slate-400 transition hover:text-white"
            >
              <ArrowLeft size={14} />
              MACHINE DASHBOARD
            </Link>

            <div className="flex items-center gap-3">
              <div className="rounded-xl border border-cyan-400/20 bg-cyan-400/10 p-3 text-cyan-300">
                <Workflow size={22} />
              </div>

              <div>
                <div className="text-xs font-semibold tracking-[0.24em] text-cyan-300">
                  CAUSALMIND
                </div>
                <h1 className="mt-1 text-2xl font-semibold tracking-tight sm:text-3xl">
                  Fleet overview
                </h1>
              </div>
            </div>

            <p className="mt-3 max-w-2xl text-sm leading-6 text-slate-400">
              Machine health, predictive risk and alert activity across
              registered assets.
            </p>
          </div>

          <button
            type="button"
            onClick={() => void loadFleet()}
            disabled={loading || refreshing}
            className="inline-flex items-center gap-2 rounded-xl border border-white/10 bg-white/[0.04] px-4 py-3 text-xs font-semibold tracking-wider text-slate-200 transition hover:bg-white/[0.08] disabled:cursor-not-allowed disabled:opacity-50"
          >
            <RefreshCw
              size={14}
              className={refreshing ? "animate-spin" : ""}
            />
            {refreshing ? "REFRESHING" : "REFRESH"}
          </button>
        </header>

        {/* ERROR */}
        {error && (
          <div className="mt-6 flex gap-3 rounded-xl border border-rose-400/30 bg-rose-400/10 p-4 text-rose-200">
            <AlertTriangle size={19} className="mt-0.5 shrink-0" />
            <div>
              <p className="text-sm font-semibold">
                FLEET DATA UNAVAILABLE
              </p>
              <p className="mt-1 text-sm text-rose-200/80">{error}</p>
            </div>
          </div>
        )}

        {loading ? (
          <div className="mt-16 flex flex-col items-center justify-center gap-4 text-center">
            <RefreshCw size={25} className="animate-spin text-cyan-300" />
            <p className="text-xs font-semibold tracking-[0.2em] text-slate-400">
              LOADING FLEET DATA
            </p>
          </div>
        ) : (
          <>
            {/* FLEET SUMMARY */}
            <section className="mt-8">
              <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
                <div>
                  <p className="text-xs font-semibold tracking-[0.2em] text-slate-500">
                    FLEET INTELLIGENCE
                  </p>
                  <h2 className="mt-1 text-lg font-semibold">
                    Operational snapshot
                  </h2>
                </div>

                <span className="text-xs text-slate-500">
                  {lastUpdated
                    ? `Updated ${lastUpdated.toLocaleTimeString()}`
                    : "Awaiting data"}
                </span>
              </div>

              <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
                <StatCard
                  label="REGISTERED MACHINES"
                  value={machines.length}
                  description="Machines recorded in the database"
                  icon={Cpu}
                  accent="text-white"
                />

                <StatCard
                  label="ACTIVE ALERTS"
                  value={activeAlerts}
                  description="Machines with active alert states"
                  icon={ShieldAlert}
                  accent="text-rose-300"
                />

                <StatCard
                  label="HIGH FAILURE RISK"
                  value={highRiskMachines}
                  description="Latest model score at or above 75%"
                  icon={ArrowDownRight}
                  accent="text-amber-300"
                />

                <StatCard
                  label="AVERAGE FAILURE RISK"
                  value={
                    fleetAverageRisk == null
                      ? "--"
                      : `${(fleetAverageRisk * 100).toFixed(1)}%`
                  }
                  description="Average across machines with inference data"
                  icon={Activity}
                  accent="text-cyan-300"
                />
              </div>
            </section>

            {/* STATUS DISTRIBUTION */}
            <section className="mt-6 grid gap-4 sm:grid-cols-3">
              <div className="flex items-center justify-between rounded-xl border border-emerald-400/20 bg-emerald-400/[0.06] p-4">
                <div>
                  <p className="text-xs tracking-wider text-emerald-300/70">
                    OPERATIONAL
                  </p>
                  <p className="mt-2 text-2xl font-semibold text-emerald-300">
                    {operationalMachines}
                  </p>
                </div>
                <ShieldCheck className="text-emerald-300" size={22} />
              </div>

              <div className="flex items-center justify-between rounded-xl border border-amber-400/20 bg-amber-400/[0.06] p-4">
                <div>
                  <p className="text-xs tracking-wider text-amber-300/70">
                    ANOMALY DETECTED
                  </p>
                  <p className="mt-2 text-2xl font-semibold text-amber-300">
                    {anomalyMachines}
                  </p>
                </div>
                <AlertTriangle className="text-amber-300" size={22} />
              </div>

              <div className="flex items-center justify-between rounded-xl border border-rose-400/20 bg-rose-400/[0.06] p-4">
                <div>
                  <p className="text-xs tracking-wider text-rose-300/70">
                    ACTIVE ALERT STATE
                  </p>
                  <p className="mt-2 text-2xl font-semibold text-rose-300">
                    {activeAlerts}
                  </p>
                </div>
                <ShieldAlert className="text-rose-300" size={22} />
              </div>
            </section>

            {/* MACHINE REGISTRY */}
            <section className="mt-10">
              <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
                <div>
                  <p className="text-xs font-semibold tracking-[0.2em] text-slate-500">
                    ASSET REGISTRY
                  </p>
                  <h2 className="mt-1 text-xl font-semibold">
                    Registered machines
                  </h2>
                </div>

                <span className="rounded-full border border-white/10 bg-white/[0.04] px-3 py-1.5 text-xs text-slate-400">
                  {machines.length} {machines.length === 1 ? "MACHINE" : "MACHINES"}
                </span>
              </div>

              {machines.length === 0 ? (
                <div className="rounded-2xl border border-dashed border-white/15 bg-white/[0.02] p-10 text-center">
                  <Cpu size={30} className="mx-auto text-slate-500" />
                  <h3 className="mt-4 font-semibold">
                    No registered machines
                  </h3>
                  <p className="mt-2 text-sm text-slate-500">
                    Machines will appear here after their first inference
                    has been successfully persisted.
                  </p>
                </div>
              ) : (
                <div className="grid gap-4 lg:grid-cols-2">
                  {machines.map((machine) => {
                    const latest = machine.latest_inference;
                    const status = machineStatus(machine);
                    const risk = latest?.failure_risk_score;

                    const investigationUrl = machine.latest_run_id
                      ? `/investigation?machineId=${encodeURIComponent(
                          machine.machine_id,
                        )}&runId=${encodeURIComponent(
                          machine.latest_run_id,
                        )}`
                      : null;

                    return (
                      <article
                        key={machine.machine_id}
                        className="rounded-2xl border border-white/10 bg-[#111c2b] p-5 transition hover:border-cyan-300/30"
                      >
                        <div className="flex flex-wrap items-start justify-between gap-3">
                          <div className="flex items-center gap-3">
                            <div className="rounded-xl border border-cyan-400/20 bg-cyan-400/10 p-3 text-cyan-300">
                              <Cpu size={21} />
                            </div>

                            <div>
                              <h3 className="font-semibold">
                                {machine.machine_id}
                              </h3>
                              <p className="mt-1 text-xs text-slate-500">
                                {machine.run_count}{" "}
                                {machine.run_count === 1 ? "run" : "runs"} recorded
                              </p>
                            </div>
                          </div>

                          <span
                            className={`rounded-full border px-3 py-1.5 text-[10px] font-bold tracking-wider ${statusStyle(
                              status,
                            )}`}
                          >
                            {status}
                          </span>
                        </div>

                        <div className="mt-6 grid grid-cols-2 gap-4">
                          <div className="rounded-xl border border-white/[0.07] bg-white/[0.025] p-4">
                            <p className="text-[10px] font-semibold tracking-wider text-slate-500">
                              FAILURE RISK
                            </p>
                            <p
                              className={`mt-2 text-2xl font-semibold ${riskColor(
                                risk,
                              )}`}
                            >
                              {risk == null
                                ? "--"
                                : `${(risk * 100).toFixed(1)}%`}
                            </p>
                            <p className="mt-1 text-[10px] text-slate-500">
                              {riskLevel(risk)} RISK
                            </p>
                          </div>

                          <div className="rounded-xl border border-white/[0.07] bg-white/[0.025] p-4">
                            <p className="text-[10px] font-semibold tracking-wider text-slate-500">
                              ANOMALY SCORE
                            </p>
                            <p className="mt-2 text-2xl font-semibold text-slate-100">
                              {latest?.anomaly_score.toFixed(3) ?? "--"}
                            </p>
                            <p className="mt-1 text-[10px] text-slate-500">
                              {latest?.anomaly_detected
                                ? "ANOMALY DETECTED"
                                : latest
                                  ? "NO ANOMALY DETECTED"
                                  : "NO INFERENCE"}
                            </p>
                          </div>
                        </div>

                        <div className="mt-4 space-y-3 border-t border-white/[0.07] pt-4">
                          <div className="flex items-center justify-between gap-3 text-xs">
                            <span className="text-slate-500">
                              Latest run
                            </span>
                            <span className="font-medium text-slate-300">
                              {machine.latest_run_id ?? "--"}
                            </span>
                          </div>

                          <div className="flex items-center justify-between gap-3 text-xs">
                            <span className="text-slate-500">
                              Leading hypothesis
                            </span>
                            <span className="max-w-[60%] truncate text-right font-medium text-slate-300">
                              {formatMode(
                                latest?.leading_hypothesis,
                              )}
                            </span>
                          </div>

                          <div className="flex items-center justify-between gap-3 text-xs">
                            <span className="text-slate-500">
                              Alert lifecycle
                            </span>
                            <span className="font-medium text-slate-300">
                              {formatMode(latest?.alert_state)}
                            </span>
                          </div>
                        </div>

                        {investigationUrl ? (
                          <Link
                            href={investigationUrl}
                            className="mt-5 flex items-center justify-between rounded-xl border border-cyan-400/20 bg-cyan-400/[0.07] px-4 py-3 text-xs font-semibold tracking-wider text-cyan-200 transition hover:bg-cyan-400/[0.13]"
                          >
                            OPEN INVESTIGATION
                            <ArrowRight size={15} />
                          </Link>
                        ) : (
                          <div className="mt-5 rounded-xl border border-white/10 bg-white/[0.03] px-4 py-3 text-center text-xs text-slate-500">
                            No inference run available yet
                          </div>
                        )}
                      </article>
                    );
                  })}
                </div>
              )}
            </section>

            {/* FLEET ALERT ACTIVITY */}
            <section className="mt-10">
              <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
                <div>
                  <p className="text-xs font-semibold tracking-[0.2em] text-slate-500">
                    EVENT MONITOR
                  </p>
                  <h2 className="mt-1 text-xl font-semibold">
                    Fleet alert activity
                  </h2>
                </div>

                <span className="text-xs text-slate-500">
                  Latest {alerts.length} events
                </span>
              </div>

              <div className="overflow-hidden rounded-2xl border border-white/10 bg-[#111c2b]">
                {alerts.length === 0 ? (
                  <div className="p-8 text-center">
                    <CheckCircle2
                      size={25}
                      className="mx-auto text-emerald-300"
                    />
                    <p className="mt-3 text-sm font-medium text-slate-300">
                      No alert events recorded
                    </p>
                    <p className="mt-1 text-xs text-slate-500">
                      New alert lifecycle transitions will appear here.
                    </p>
                  </div>
                ) : (
                  <div className="divide-y divide-white/[0.07]">
                    {alerts.map((alert, index) => (
                      <div
                        key={`${alert.machine_id}-${alert.run_id}-${alert.timestamp}-${index}`}
                        className="flex flex-wrap items-center justify-between gap-4 p-4 transition hover:bg-white/[0.025] sm:px-5"
                      >
                        <div className="flex min-w-0 items-center gap-3">
                          <div className="rounded-lg border border-amber-400/20 bg-amber-400/10 p-2.5 text-amber-300">
                            <AlertTriangle size={17} />
                          </div>

                          <div className="min-w-0">
                            <p className="truncate text-sm font-semibold text-slate-200">
                              {alert.machine_id}
                              <span className="mx-2 text-slate-600">/</span>
                              {alert.run_id}
                            </p>

                            <p className="mt-1 text-xs text-slate-500">
                              {formatMode(alert.from_state)}{" "}
                              <ArrowRight
                                size={11}
                                className="mx-1 inline"
                              />
                              {formatMode(alert.to_state)}
                            </p>
                          </div>
                        </div>

                        <div className="flex flex-wrap items-center gap-5 text-xs">
                          <div>
                            <p className="text-[10px] tracking-wider text-slate-500">
                              SCORE
                            </p>
                            <p className="mt-1 font-semibold text-slate-200">
                              {alert.score.toFixed(3)}
                            </p>
                          </div>

                          <div>
                            <p className="text-[10px] tracking-wider text-slate-500">
                              SIMULATOR TIME
                            </p>
                            <p className="mt-1 text-slate-300">
                              T+{alert.timestamp.toFixed(0)}s
                            </p>
                          </div>

                          <div>
                            <p className="text-[10px] tracking-wider text-slate-500">
                              RECORDED
                            </p>
                            <p className="mt-1 text-slate-400">
                              {formatDate(alert.recorded_at)}
                            </p>
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </section>

            {/* FOOTER */}
            <footer className="mt-12 flex flex-wrap items-center justify-between gap-3 border-t border-white/10 py-6 text-[10px] tracking-[0.12em] text-slate-500">
              <span>CAUSALMIND / FLEET INTELLIGENCE</span>
              <span>
                {machines.length} REGISTERED{" "}
                {machines.length === 1 ? "MACHINE" : "MACHINES"}
              </span>
              <span>SYNTHETIC DATA / NOT INDUSTRIALLY VALIDATED</span>
            </footer>
          </>
        )}
      </div>
    </main>
  );
}
