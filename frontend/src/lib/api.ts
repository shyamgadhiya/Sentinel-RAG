import type {
  AnalyticsSummary,
  AuditLogEntry,
  ChatResponse,
  ChatTurn,
  Citation,
  Collection,
  ConfigVersion,
  DocumentItem,
  IngestionJob,
  Principal,
  RuntimeConfigData,
  SyncResult,
} from "./types";

export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/$/, "") || "http://localhost:8000";

function authHeaders(token?: string | null): HeadersInit {
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function apiFetch<T>(
  path: string,
  options: RequestInit = {},
  token?: string | null,
): Promise<T> {
  const isFormData = typeof FormData !== "undefined" && options.body instanceof FormData;
  const headers: Record<string, string> = {
    ...(!isFormData ? { "Content-Type": "application/json" } : {}),
    ...(options.headers as Record<string, string> | undefined),
    ...(authHeaders(token) as Record<string, string>),
  };

  const res = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers,
  });

  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      detail = errBody.detail || detail;
    } catch {
      // Ignore JSON parse failures on non-JSON errors.
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export async function checkHealth(): Promise<{ status: string; env?: string; vector_backend?: string }> {
  return apiFetch("/health");
}

export async function mintDevToken(payload: {
  user_id: string;
  email?: string;
  roles: string[];
  groups: string[];
}): Promise<string> {
  const res = await apiFetch<{ access_token: string }>("/api/v1/auth/dev-token", {
    method: "POST",
    body: JSON.stringify(payload),
  });
  return res.access_token;
}

export async function fetchMe(token: string | null): Promise<Principal> {
  return apiFetch("/api/v1/auth/me", {}, token);
}

export async function listCollections(token: string | null): Promise<Collection[]> {
  return apiFetch("/api/v1/admin/collections", {}, token);
}

export async function createCollection(
  token: string | null,
  body: { id: string; name: string; description: string; default_acl_allow: string[] },
): Promise<Collection> {
  return apiFetch(
    "/api/v1/admin/collections",
    { method: "POST", body: JSON.stringify(body) },
    token,
  );
}

export async function listDocuments(
  token: string | null,
  collectionId?: string,
): Promise<DocumentItem[]> {
  const qs = collectionId ? `?collection_id=${encodeURIComponent(collectionId)}` : "";
  return apiFetch(`/api/v1/documents${qs}`, {}, token);
}

export async function deleteDocument(token: string | null, documentId: string): Promise<void> {
  await apiFetch(`/api/v1/documents/${encodeURIComponent(documentId)}`, { method: "DELETE" }, token);
}

export async function uploadDocument(
  token: string | null,
  params: {
    file: File;
    collection_id: string;
    acl_allow: string;
    acl_deny: string;
    title?: string;
    background?: boolean;
  },
): Promise<{ operation: string; job_id?: string; document: DocumentItem | null }> {
  const fd = new FormData();
  fd.append("file", params.file);
  fd.append("collection_id", params.collection_id);
  fd.append("acl_allow", params.acl_allow);
  fd.append("acl_deny", params.acl_deny);
  if (params.title) fd.append("title", params.title);
  if (params.background) fd.append("background", "true");
  return apiFetch("/api/v1/ingest/upload", { method: "POST", body: fd }, token);
}

export async function syncDirectory(
  token: string | null,
  body: {
    collection_id: string;
    directory_path: string;
    acl_allow: string[];
    acl_deny: string[];
    delete_missing: boolean;
  },
): Promise<SyncResult> {
  return apiFetch("/api/v1/ingest/sync", { method: "POST", body: JSON.stringify(body) }, token);
}

export async function listJobs(token: string | null): Promise<IngestionJob[]> {
  return apiFetch("/api/v1/admin/jobs", {}, token);
}

export async function submitFeedback(
  token: string | null,
  body: { trace_id: string; conversation_id?: string; rating: "up" | "down"; comment?: string },
): Promise<void> {
  await apiFetch("/api/v1/feedback", { method: "POST", body: JSON.stringify(body) }, token);
}

export async function fetchAnalytics(token: string | null): Promise<AnalyticsSummary> {
  return apiFetch("/api/v1/admin/analytics", {}, token);
}

export async function fetchAuditLogs(token: string | null): Promise<AuditLogEntry[]> {
  return apiFetch("/api/v1/admin/audit-logs?limit=100", {}, token);
}

export async function listConfigVersions(token: string | null): Promise<ConfigVersion[]> {
  return apiFetch("/api/v1/admin/config", {}, token);
}

export async function saveConfigVersion(
  token: string | null,
  config: RuntimeConfigData,
  note: string,
): Promise<ConfigVersion> {
  return apiFetch(
    "/api/v1/admin/config",
    { method: "POST", body: JSON.stringify({ config, note }) },
    token,
  );
}

export async function rollbackConfigVersion(
  token: string | null,
  version: number,
): Promise<ConfigVersion> {
  return apiFetch(`/api/v1/admin/config/rollback/${version}`, { method: "POST" }, token);
}

export async function streamChat(
  token: string | null,
  body: {
    query: string;
    conversation_id: string;
    history: ChatTurn[];
    collection_ids?: string[] | null;
  },
  callbacks: {
    onMeta: (meta: { trace_id: string; rewritten_query?: string | null; citations: Citation[] }) => void;
    onToken: (delta: string) => void;
    onDone: (finalPayload: ChatResponse) => void;
  },
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch(`${API_BASE}/api/v1/chat/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(authHeaders(token) as Record<string, string>),
    },
    body: JSON.stringify(body),
    signal,
  });

  if (!res.ok || !res.body) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch {
      // Ignore parse failures.
    }
    throw new Error(detail);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const processFrame = (rawFrame: string) => {
    const normalized = rawFrame.replace(/\r\n/g, "\n").trim();
    if (!normalized) return;
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of normalized.split("\n")) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (!dataLines.length) return;
    const data = JSON.parse(dataLines.join("\n"));
    if (eventName === "meta") {
      callbacks.onMeta(data);
    } else if (eventName === "token") {
      callbacks.onToken(data.text || "");
    } else if (eventName === "done") {
      callbacks.onDone(data as ChatResponse);
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const frames = buffer.replace(/\r\n/g, "\n").split("\n\n");
    buffer = frames.pop() ?? "";
    for (const frame of frames) {
      processFrame(frame);
    }
  }
  if (buffer.trim()) {
    processFrame(buffer);
  }
}
