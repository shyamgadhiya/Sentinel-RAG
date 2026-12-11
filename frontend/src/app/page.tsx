"use client";

import React, { useCallback, useEffect, useState } from "react";
import { AppShell, NavTab, PERSONA_PRESETS } from "@/components/AppShell";
import { ChatWorkspace } from "@/components/ChatWorkspace";
import { SourcesConsole } from "@/components/SourcesConsole";
import { AdminConsole } from "@/components/AdminConsole";
import { checkHealth, fetchMe, listCollections, mintDevToken } from "@/lib/api";
import type { Collection, PersonaPreset, Principal } from "@/lib/types";

const TOKEN_STORAGE_KEY = "sentinelrag_dev_jwt";

export default function HomePage() {
  const [activeTab, setActiveTab] = useState<NavTab>("chat");
  const [token, setToken] = useState<string | null>(null);
  const [principal, setPrincipal] = useState<Principal | null>(null);
  const [collections, setCollections] = useState<Collection[]>([]);
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);
  const [vectorBackend, setVectorBackend] = useState<string | null>(null);

  const loadSession = useCallback(async (tok: string | null) => {
    try {
      const h = await checkHealth();
      setBackendOnline(true);
      setVectorBackend(h.vector_backend ?? null);
      const [me, cols] = await Promise.all([fetchMe(tok), listCollections(tok)]);
      setPrincipal(me);
      setCollections(cols);
    } catch {
      setBackendOnline(false);
    }
  }, []);

  const loginWithIdentity = useCallback(
    async (userId: string, roles: string[], groups: string[]) => {
      try {
        const jwt = await mintDevToken({ user_id: userId, roles, groups });
        localStorage.setItem(TOKEN_STORAGE_KEY, jwt);
        setToken(jwt);
        await loadSession(jwt);
      } catch {
        // Fallback to unauthenticated dev headers if dev-token endpoint is disabled.
        setToken(null);
        await loadSession(null);
      }
    },
    [loadSession],
  );

  useEffect(() => {
    const boot = async () => {
      const saved = localStorage.getItem(TOKEN_STORAGE_KEY);
      if (saved) {
        setToken(saved);
        try {
          const h = await checkHealth();
          setBackendOnline(true);
          setVectorBackend(h.vector_backend ?? null);
          const [me, cols] = await Promise.all([fetchMe(saved), listCollections(saved)]);
          setPrincipal(me);
          setCollections(cols);
          return;
        } catch {
          localStorage.removeItem(TOKEN_STORAGE_KEY);
        }
      }
      const defaultPreset = PERSONA_PRESETS[0];
      await loginWithIdentity(defaultPreset.user_id, defaultPreset.roles, defaultPreset.groups);
    };
    boot();
  }, [loginWithIdentity]);

  const handleSelectPreset = async (preset: PersonaPreset) => {
    await loginWithIdentity(preset.user_id, preset.roles, preset.groups);
  };

  return (
    <AppShell
      activeTab={activeTab}
      onTabChange={setActiveTab}
      principal={principal}
      backendOnline={backendOnline}
      vectorBackend={vectorBackend}
      onSelectPreset={handleSelectPreset}
      onCustomLogin={loginWithIdentity}
    >
      {activeTab === "chat" && (
        <ChatWorkspace token={token} principal={principal} collections={collections} />
      )}
      {activeTab === "sources" && (
        <SourcesConsole
          token={token}
          principal={principal}
          collections={collections}
          onRefreshCollections={async () => {
            const cols = await listCollections(token);
            setCollections(cols);
          }}
        />
      )}
      {activeTab === "admin" && <AdminConsole token={token} principal={principal} />}
    </AppShell>
  );
}
