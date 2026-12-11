"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  History,
  Lock,
  RefreshCw,
  RotateCcw,
  Save,
  ShieldCheck,
  ShieldX,
} from "lucide-react";
import {
  fetchAnalytics,
  fetchAuditLogs,
  listConfigVersions,
  rollbackConfigVersion,
  saveConfigVersion,
} from "@/lib/api";
import type {
  AnalyticsSummary,
  AuditLogEntry,
  ConfigVersion,
  Principal,
  RuntimeConfigData,
} from "@/lib/types";

interface AdminConsoleProps {
  token: string | null;
  principal: Principal | null;
}

export function AdminConsole({ token, principal }: AdminConsoleProps) {
  const isAdmin =
    principal?.roles.includes("admin") || principal?.roles.includes("platform_engineer");

  const [analytics, setAnalytics] = useState<AnalyticsSummary | null>(null);
  const [versions, setVersions] = useState<ConfigVersion[]>([]);
  const [auditLogs, setAuditLogs] = useState<AuditLogEntry[]>([]);
  const [draftConfig, setDraftConfig] = useState<RuntimeConfigData | null>(null);
  const [configNote, setConfigNote] = useState("");
  const [auditFilter, setAuditFilter] = useState<"all" | "allowed" | "blocked">("all");
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [notice, setNotice] = useState<{ kind: "ok" | "err"; text: string } | null>(null);

  const loadAdminData = useCallback(async () => {
    if (!isAdmin) return;
    setLoading(true);
    try {
      const [an, cfgs, logs] = await Promise.all([
        fetchAnalytics(token),
        listConfigVersions(token),
        fetchAuditLogs(token),
      ]);
      setAnalytics(an);
      setVersions(cfgs);
      setAuditLogs(logs);
      const active = cfgs.find((v) => v.is_active) || cfgs[0];
      if (active) setDraftConfig(active.config);
    } catch (err) {
      setNotice({
        kind: "err",
        text: err instanceof Error ? err.message : "Failed to load governance data",
      });
    } finally {
      setLoading(false);
    }
  }, [token, isAdmin]);

  useEffect(() => {
    loadAdminData();
  }, [loadAdminData]);

  if (!isAdmin) {
    return (
      <div className="flex flex-col items-center justify-center rounded-2xl border border-slate-200 bg-white p-12 text-center shadow-xs">
        <Lock className="mb-3 h-8 w-8 text-amber-600" />
        <h2 className="text-base font-semibold text-slate-900">Admin Role Required</h2>
        <p className="mt-1 max-w-md text-xs text-slate-500">
          Analytics, versioned pipeline configuration, and security audit logs are restricted to{" "}
          <span className="font-mono">admin</span> or{" "}
          <span className="font-mono">platform_engineer</span> roles. Switch to{" "}
          <strong>Platform Admin</strong> in the header switcher to inspect this console.
        </p>
      </div>
    );
  }

  const handleSaveConfig = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!draftConfig) return;
    setSaving(true);
    setNotice(null);
    try {
      const saved = await saveConfigVersion(
        token,
        draftConfig,
        configNote.trim() || "Updated via UI",
      );
      setConfigNote("");
      setNotice({ kind: "ok", text: `Activated configuration v${saved.version}.` });
      await loadAdminData();
    } catch (err) {
      setNotice({
        kind: "err",
        text: err instanceof Error ? err.message : "Failed to save config",
      });
    } finally {
      setSaving(false);
    }
  };

  const handleRollback = async (ver: number) => {
    setSaving(true);
    setNotice(null);
    try {
      const rb = await rollbackConfigVersion(token, ver);
      setNotice({ kind: "ok", text: `Rolled back to v${ver} (new active v${rb.version}).` });
      await loadAdminData();
    } catch (err) {
      setNotice({
        kind: "err",
        text: err instanceof Error ? err.message : "Rollback failed",
      });
    } finally {
      setSaving(false);
    }
  };

  const filteredLogs = auditLogs.filter((l) => {
    if (auditFilter === "allowed") return l.allowed;
    if (auditFilter === "blocked") return !l.allowed;
    return true;
  });

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <div>
          <h1 className="text-base font-semibold text-slate-900">
            Observability, Versioned Config & Audit Log
          </h1>
          <p className="text-xs text-slate-500">
            Live metrics, retrieval/model configuration control with 1-click rollback, and ACL audit
            trail.
          </p>
        </div>
        <button
          type="button"
          onClick={loadAdminData}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh
        </button>
      </div>

      {notice && (
        <div
          className={`flex items-center justify-between rounded-xl border px-4 py-2.5 text-xs font-medium ${
            notice.kind === "ok"
              ? "border-emerald-200 bg-emerald-50 text-emerald-900"
              : "border-rose-200 bg-rose-50 text-rose-900"
          }`}
        >
          <span>{notice.text}</span>
          <button type="button" onClick={() => setNotice(null)} className="underline">
            Dismiss
          </button>
        </div>
      )}

      {/* KPI Grid */}
      {analytics && (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <div className="rounded-2xl border border-slate-200/80 bg-white p-4 shadow-xs">
            <div className="text-xs font-medium text-slate-500">Queries & Corpus</div>
            <div className="mt-1.5 text-2xl font-semibold tracking-tight text-slate-900">
              {analytics.total_queries}
            </div>
            <div className="mt-1 text-[11px] text-slate-500">
              {analytics.total_documents} docs &middot; {analytics.total_chunks} chunks
            </div>
          </div>

          <div className="rounded-2xl border border-slate-200/80 bg-white p-4 shadow-xs">
            <div className="flex items-center justify-between text-xs font-medium text-slate-500">
              <span>Latency (p95)</span>
              <Activity className="h-3.5 w-3.5 text-indigo-600" />
            </div>
            <div className="mt-1.5 text-2xl font-semibold tracking-tight text-slate-900">
              {Math.round(analytics.p95_ttft_ms)} ms
            </div>
            <div className="mt-1 text-[11px] text-slate-500">
              TTFT &middot; {Math.round(analytics.p95_total_ms)} ms total answer
            </div>
          </div>

          <div className="rounded-2xl border border-slate-200/80 bg-white p-4 shadow-xs">
            <div className="text-xs font-medium text-slate-500">Honesty & Router</div>
            <div className="mt-1.5 text-2xl font-semibold tracking-tight text-slate-900">
              {Math.round(analytics.refusal_rate * 100)}%
            </div>
            <div className="mt-1 text-[11px] text-slate-500">
              Refusal rate &middot; {Math.round(analytics.fallback_rate * 100)}% fallback
            </div>
          </div>

          <div className="rounded-2xl border border-slate-200/80 bg-white p-4 shadow-xs">
            <div className="text-xs font-medium text-slate-500">Cost & Feedback</div>
            <div className="mt-1.5 text-2xl font-semibold tracking-tight text-slate-900">
              ${analytics.total_estimated_cost_usd.toFixed(4)}
            </div>
            <div className="mt-1 text-[11px] text-slate-500">
              +{analytics.feedback_up} / -{analytics.feedback_down} votes &middot;{" "}
              {analytics.total_prompt_tokens + analytics.total_completion_tokens} tok
            </div>
          </div>
        </div>
      )}

      {/* Versioned Config & Rollback */}
      <div className="grid gap-5 lg:grid-cols-[1.2fr_1fr]">
        {draftConfig && (
          <form
            onSubmit={handleSaveConfig}
            className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs"
          >
            <div className="flex items-center gap-2 border-b border-slate-100 pb-3">
              <Save className="h-4 w-4 text-indigo-600" />
              <h2 className="text-sm font-semibold text-slate-900">
                Active Pipeline Configuration
              </h2>
            </div>

            <div className="mt-4 grid gap-3 sm:grid-cols-3">
              {(
                [
                  ["chunk_size", "Chunk Size"],
                  ["chunk_overlap", "Chunk Overlap"],
                  ["vector_top_k", "Vector Top-K"],
                  ["keyword_top_k", "BM25 Top-K"],
                  ["rerank_top_n", "Rerank Top-N"],
                  ["min_rerank_score", "Min Rerank Score"],
                  ["min_vector_score", "Min Vector Score"],
                ] as const
              ).map(([key, label]) => (
                <div key={key}>
                  <label className="mb-1 block text-[11px] font-medium text-slate-600">
                    {label}
                  </label>
                  <input
                    type="number"
                    step={key === "min_rerank_score" || key === "min_vector_score" ? "0.01" : "1"}
                    value={draftConfig[key] ?? (key === "min_vector_score" ? 0.64 : 0)}
                    onChange={(e) =>
                      setDraftConfig({
                        ...draftConfig,
                        [key]:
                          key === "min_rerank_score" || key === "min_vector_score"
                            ? parseFloat(e.target.value) || 0
                            : parseInt(e.target.value, 10) || 0,
                      })
                    }
                    className="w-full rounded-lg border border-slate-200 px-2.5 py-1.5 font-mono text-xs focus:border-indigo-500 focus:outline-none"
                  />
                </div>
              ))}
            </div>

            <div className="mt-3 grid gap-3 sm:grid-cols-2">
              <div>
                <label className="mb-1 block text-[11px] font-medium text-slate-600">
                  Fast Model (Rewrite & Simple QA)
                </label>
                <input
                  type="text"
                  value={draftConfig.fast_model}
                  onChange={(e) =>
                    setDraftConfig({ ...draftConfig, fast_model: e.target.value })
                  }
                  className="w-full rounded-lg border border-slate-200 px-2.5 py-1.5 font-mono text-xs focus:border-indigo-500 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium text-slate-600">
                  Strong Model (Complex QA)
                </label>
                <input
                  type="text"
                  value={draftConfig.strong_model}
                  onChange={(e) =>
                    setDraftConfig({ ...draftConfig, strong_model: e.target.value })
                  }
                  className="w-full rounded-lg border border-slate-200 px-2.5 py-1.5 font-mono text-xs focus:border-indigo-500 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium text-slate-600">
                  Fallback Model (Gemini)
                </label>
                <input
                  type="text"
                  value={draftConfig.fallback_model}
                  onChange={(e) =>
                    setDraftConfig({ ...draftConfig, fallback_model: e.target.value })
                  }
                  className="w-full rounded-lg border border-slate-200 px-2.5 py-1.5 font-mono text-xs focus:border-indigo-500 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium text-slate-600">
                  Groq Fallback Model
                </label>
                <input
                  type="text"
                  value={draftConfig.groq_fallback_model ?? "qwen/qwen3.8-27b"}
                  onChange={(e) =>
                    setDraftConfig({ ...draftConfig, groq_fallback_model: e.target.value })
                  }
                  className="w-full rounded-lg border border-slate-200 px-2.5 py-1.5 font-mono text-xs focus:border-indigo-500 focus:outline-none"
                />
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium text-slate-600">
                  Presidio PII Mode
                </label>
                <select
                  value={draftConfig.pii_mode}
                  onChange={(e) =>
                    setDraftConfig({
                      ...draftConfig,
                      pii_mode: e.target.value as RuntimeConfigData["pii_mode"],
                    })
                  }
                  className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs focus:border-indigo-500 focus:outline-none"
                >
                  <option value="redact">Redact (mask PII)</option>
                  <option value="block">Block request on PII</option>
                  <option value="off">Off</option>
                </select>
              </div>
            </div>

            <div className="mt-4 flex gap-2">
              <input
                type="text"
                placeholder="Release note (e.g. Tighten min_rerank_score)"
                value={configNote}
                onChange={(e) => setConfigNote(e.target.value)}
                className="flex-1 rounded-lg border border-slate-200 px-3 py-1.5 text-xs focus:border-indigo-500 focus:outline-none"
              />
              <button
                type="submit"
                disabled={saving}
                className="rounded-lg bg-indigo-600 px-4 py-1.5 text-xs font-semibold text-white transition hover:bg-indigo-700 disabled:opacity-50"
              >
                Save New Version
              </button>
            </div>
          </form>
        )}

        <section className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs">
          <div className="flex items-center gap-2 border-b border-slate-100 pb-3">
            <History className="h-4 w-4 text-indigo-600" />
            <h2 className="text-sm font-semibold text-slate-900">Config Version History</h2>
          </div>

          <div className="mt-3 max-h-80 space-y-2 overflow-y-auto pr-1">
            {versions.map((v) => (
              <div
                key={v.version}
                className={`flex items-center justify-between gap-2 rounded-xl border p-3 text-xs ${
                  v.is_active
                    ? "border-indigo-300 bg-indigo-50/50"
                    : "border-slate-200/80 bg-slate-50/40"
                }`}
              >
                <div>
                  <div className="flex items-center gap-2">
                    <span className="font-mono font-semibold text-slate-900">
                      v{v.version}
                    </span>
                    {v.is_active && (
                      <span className="rounded-full bg-indigo-600 px-2 py-0.5 text-[10px] font-semibold text-white">
                        Active
                      </span>
                    )}
                    <span className="text-[11px] text-slate-500">by {v.created_by}</span>
                  </div>
                  <div className="mt-1 text-[11px] text-slate-600">
                    {v.note || "No note"} &middot; top_n={v.config.rerank_top_n}, min_score=
                    {v.config.min_rerank_score}
                  </div>
                </div>
                {!v.is_active && (
                  <button
                    type="button"
                    disabled={saving}
                    onClick={() => handleRollback(v.version)}
                    className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-[11px] font-medium text-slate-700 transition hover:bg-slate-100"
                  >
                    <RotateCcw className="h-3 w-3" />
                    Rollback
                  </button>
                )}
              </div>
            ))}
          </div>
        </section>
      </div>

      {/* Audit Log */}
      <section className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
          <h2 className="text-sm font-semibold text-slate-900">
            Security & Access Audit Log ({filteredLogs.length})
          </h2>
          <div className="flex items-center gap-1 rounded-lg bg-slate-100 p-1 text-xs">
            {(["all", "allowed", "blocked"] as const).map((tab) => (
              <button
                key={tab}
                type="button"
                onClick={() => setAuditFilter(tab)}
                className={`rounded-md px-2.5 py-1 capitalize transition ${
                  auditFilter === tab
                    ? "bg-white font-semibold text-slate-900 shadow-2xs"
                    : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {tab}
              </button>
            ))}
          </div>
        </div>

        <div className="mt-3 max-h-80 overflow-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-100 text-[11px] uppercase tracking-wider text-slate-500">
              <tr>
                <th className="py-2 pr-4">Status</th>
                <th className="py-2 pr-4">Event</th>
                <th className="py-2 pr-4">User</th>
                <th className="py-2 pr-4">Resource</th>
                <th className="py-2">Time</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {filteredLogs.map((log) => (
                <tr key={log.id} className="hover:bg-slate-50/70">
                  <td className="py-2 pr-4">
                    {log.allowed ? (
                      <span className="inline-flex items-center gap-1 rounded bg-emerald-50 px-1.5 py-0.5 text-[10px] font-semibold text-emerald-700">
                        <ShieldCheck className="h-3 w-3" />
                        Allowed
                      </span>
                    ) : (
                      <span className="inline-flex items-center gap-1 rounded bg-rose-50 px-1.5 py-0.5 text-[10px] font-semibold text-rose-700">
                        <ShieldX className="h-3 w-3" />
                        Blocked
                      </span>
                    )}
                  </td>
                  <td className="py-2 pr-4 font-mono text-[11px] text-slate-800">
                    {log.event_type}
                  </td>
                  <td className="py-2 pr-4 font-mono text-[11px] text-slate-600">
                    {log.user_id}
                  </td>
                  <td className="max-w-xs truncate py-2 pr-4 font-mono text-[11px] text-slate-500">
                    {log.resource_type}:{log.resource_id}
                  </td>
                  <td className="py-2 font-mono text-[10px] text-slate-400">
                    {new Date(log.created_at).toLocaleTimeString()}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
