"use client";

import React, { useState } from "react";
import {
  Activity,
  ChevronDown,
  Database,
  MessageSquare,
  Shield,
  ShieldCheck,
  UserCheck,
} from "lucide-react";
import type { PersonaPreset, Principal } from "@/lib/types";

export type NavTab = "chat" | "sources" | "admin";

export const PERSONA_PRESETS: PersonaPreset[] = [
  {
    id: "admin",
    label: "Platform Admin",
    subtitle: "Full access + config & audit logs",
    user_id: "admin1",
    roles: ["admin", "knowledge_manager", "employee"],
    groups: ["hr", "eng", "finance"],
  },
  {
    id: "km",
    label: "Knowledge Manager",
    subtitle: "Ingest & manage collections",
    user_id: "km1",
    roles: ["knowledge_manager", "employee"],
    groups: ["eng"],
  },
  {
    id: "hr",
    label: "HR Specialist",
    subtitle: "Employee + group:hr documents",
    user_id: "hr1",
    roles: ["employee"],
    groups: ["hr"],
  },
  {
    id: "employee",
    label: "Standard Employee",
    subtitle: "Public documents only",
    user_id: "emp1",
    roles: ["employee"],
    groups: [],
  },
];

interface AppShellProps {
  activeTab: NavTab;
  onTabChange: (tab: NavTab) => void;
  principal: Principal | null;
  backendOnline: boolean | null;
  vectorBackend: string | null;
  onSelectPreset: (preset: PersonaPreset) => Promise<void>;
  onCustomLogin: (userId: string, roles: string[], groups: string[]) => Promise<void>;
  children: React.ReactNode;
}

export function AppShell({
  activeTab,
  onTabChange,
  principal,
  backendOnline,
  vectorBackend,
  onSelectPreset,
  onCustomLogin,
  children,
}: AppShellProps) {
  const [menuOpen, setMenuOpen] = useState(false);
  const [customUser, setCustomUser] = useState("");
  const [customRoles, setCustomRoles] = useState("employee");
  const [customGroups, setCustomGroups] = useState("");
  const [switching, setSwitching] = useState(false);

  const isAdmin =
    principal?.roles.includes("admin") || principal?.roles.includes("platform_engineer");
  const isKM = isAdmin || principal?.roles.includes("knowledge_manager");

  const handlePreset = async (preset: PersonaPreset) => {
    setSwitching(true);
    try {
      await onSelectPreset(preset);
      setMenuOpen(false);
    } finally {
      setSwitching(false);
    }
  };

  const handleCustomSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!customUser.trim()) return;
    setSwitching(true);
    try {
      await onCustomLogin(
        customUser.trim(),
        customRoles
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean),
        customGroups
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean),
      );
      setMenuOpen(false);
    } finally {
      setSwitching(false);
    }
  };

  const navItems: { id: NavTab; label: string; icon: React.ReactNode; badge?: string }[] = [
    { id: "chat", label: "Ask & Verify", icon: <MessageSquare className="h-4 w-4" /> },
    {
      id: "sources",
      label: "Knowledge",
      icon: <Database className="h-4 w-4" />,
      badge: isKM ? undefined : "Read",
    },
    {
      id: "admin",
      label: "Governance",
      icon: <Shield className="h-4 w-4" />,
      badge: isAdmin ? undefined : "Restricted",
    },
  ];

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 text-slate-900">
      <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/90 backdrop-blur-md">
        <div className="mx-auto flex h-14 max-w-7xl items-center justify-between gap-4 px-4 sm:px-6">
          <div className="flex items-center gap-6">
            <div className="flex items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600 text-white shadow-sm">
                <ShieldCheck className="h-4 w-4" />
              </div>
              <div className="leading-tight">
                <span className="text-sm font-semibold tracking-tight text-slate-900">
                  SentinelRAG
                </span>
                <span className="hidden text-[11px] text-slate-500 sm:block">
                  Grounded &middot; ACL-Aware
                </span>
              </div>
            </div>

            <nav aria-label="Main sections" className="flex items-center gap-1 rounded-lg bg-slate-100/80 p-1">
              {navItems.map((item) => {
                const active = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => onTabChange(item.id)}
                    className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500 ${
                      active
                        ? "bg-white text-slate-900 shadow-xs"
                        : "text-slate-600 hover:text-slate-900"
                    }`}
                  >
                    {item.icon}
                    <span>{item.label}</span>
                    {item.badge && (
                      <span className="rounded bg-slate-200/80 px-1.5 py-0.5 text-[10px] font-medium text-slate-600">
                        {item.badge}
                      </span>
                    )}
                  </button>
                );
              })}
            </nav>
          </div>

          <div className="flex items-center gap-3">
            <div
              className="hidden items-center gap-1.5 rounded-full border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium sm:flex"
              title="FastAPI Backend Status"
            >
              <Activity
                className={`h-3.5 w-3.5 ${
                  backendOnline === true
                    ? "text-emerald-600"
                    : backendOnline === false
                      ? "text-rose-600"
                      : "text-slate-400"
                }`}
              />
              <span className="text-slate-700">
                {backendOnline === true
                  ? `API Online${vectorBackend ? ` · ${vectorBackend === "milvus" ? "Milvus" : "SQLite"}` : ""}`
                  : backendOnline === false
                    ? "API Offline"
                    : "Connecting..."}
              </span>
            </div>

            <div className="relative">
              <button
                type="button"
                onClick={() => setMenuOpen((o) => !o)}
                aria-expanded={menuOpen}
                className="flex items-center gap-2 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-left text-xs shadow-2xs transition hover:border-slate-300 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
              >
                <UserCheck className="h-3.5 w-3.5 text-indigo-600" />
                <div className="leading-tight">
                  <div className="font-semibold text-slate-800">
                    {principal?.user_id || "Signing in..."}
                  </div>
                  <div className="hidden max-w-[160px] truncate text-[10px] text-slate-500 sm:block">
                    {principal
                      ? [...principal.roles, ...principal.groups.map((g) => `grp:${g}`)].join(", ") ||
                        "public"
                      : "dev auth"}
                  </div>
                </div>
                <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
              </button>

              {menuOpen && (
                <div className="absolute right-0 mt-2 w-80 rounded-xl border border-slate-200 bg-white p-3 shadow-lg">
                  <div className="mb-2 flex items-center justify-between">
                    <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                      Switch Identity / ACL Persona
                    </span>
                    <button
                      type="button"
                      onClick={() => setMenuOpen(false)}
                      className="text-xs text-slate-400 hover:text-slate-600"
                    >
                      Close
                    </button>
                  </div>
                  <div className="space-y-1.5">
                    {PERSONA_PRESETS.map((p) => {
                      const active = principal?.user_id === p.user_id;
                      return (
                        <button
                          key={p.id}
                          type="button"
                          disabled={switching}
                          onClick={() => handlePreset(p)}
                          className={`w-full rounded-lg border px-2.5 py-2 text-left transition ${
                            active
                              ? "border-indigo-300 bg-indigo-50/70"
                              : "border-slate-200/80 hover:border-slate-300 hover:bg-slate-50"
                          }`}
                        >
                          <div className="flex items-center justify-between text-xs font-semibold text-slate-900">
                            <span>{p.label}</span>
                            <span className="font-mono text-[10px] text-slate-500">
                              {p.user_id}
                            </span>
                          </div>
                          <div className="mt-0.5 text-[11px] text-slate-500">{p.subtitle}</div>
                        </button>
                      );
                    })}
                  </div>

                  <form
                    onSubmit={handleCustomSubmit}
                    className="mt-3 space-y-2 border-t border-slate-100 pt-3"
                  >
                    <div className="text-[11px] font-semibold text-slate-600">
                      Custom Dev JWT
                    </div>
                    <input
                      type="text"
                      placeholder="user_id (e.g. alice)"
                      value={customUser}
                      onChange={(e) => setCustomUser(e.target.value)}
                      className="w-full rounded-md border border-slate-200 px-2.5 py-1.5 text-xs focus:border-indigo-500 focus:outline-none"
                    />
                    <div className="grid grid-cols-2 gap-2">
                      <input
                        type="text"
                        placeholder="roles (employee)"
                        value={customRoles}
                        onChange={(e) => setCustomRoles(e.target.value)}
                        className="rounded-md border border-slate-200 px-2 py-1 text-xs focus:border-indigo-500 focus:outline-none"
                      />
                      <input
                        type="text"
                        placeholder="groups (hr,eng)"
                        value={customGroups}
                        onChange={(e) => setCustomGroups(e.target.value)}
                        className="rounded-md border border-slate-200 px-2 py-1 text-xs focus:border-indigo-500 focus:outline-none"
                      />
                    </div>
                    <button
                      type="submit"
                      disabled={switching || !customUser.trim()}
                      className="w-full rounded-md bg-slate-900 py-1.5 text-xs font-medium text-white transition hover:bg-slate-800 disabled:opacity-50"
                    >
                      Mint & Switch Token
                    </button>
                  </form>
                </div>
              )}
            </div>
          </div>
        </div>
      </header>

      <main className="mx-auto flex w-full max-w-7xl flex-1 flex-col px-4 py-5 sm:px-6">
        {children}
      </main>
    </div>
  );
}
