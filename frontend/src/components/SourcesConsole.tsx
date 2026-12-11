"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  FolderPlus,
  FolderSync,
  Loader2,
  Lock,
  RefreshCw,
  Trash2,
  Upload,
} from "lucide-react";
import {
  createCollection,
  deleteDocument,
  listDocuments,
  listJobs,
  syncDirectory,
  uploadDocument,
} from "@/lib/api";
import type {
  Collection,
  DocumentItem,
  IngestionJob,
  Principal,
  SyncResult,
} from "@/lib/types";

interface SourcesConsoleProps {
  token: string | null;
  principal: Principal | null;
  collections: Collection[];
  onRefreshCollections: () => Promise<void>;
}

const ACL_SUGGESTIONS = ["public", "group:hr", "group:eng", "group:finance", "role:employee"];

export function SourcesConsole({
  token,
  principal,
  collections,
  onRefreshCollections,
}: SourcesConsoleProps) {
  const isKM =
    principal?.roles.includes("admin") ||
    principal?.roles.includes("platform_engineer") ||
    principal?.roles.includes("knowledge_manager");

  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [jobs, setJobs] = useState<IngestionJob[]>([]);
  const [loading, setLoading] = useState(false);
  const [notice, setNotice] = useState<{ kind: "ok" | "err"; text: string } | null>(null);

  // Upload state
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploadCollection, setUploadCollection] = useState("default");
  const [aclAllow, setAclAllow] = useState("public");
  const [aclDeny, setAclDeny] = useState("");
  const [docTitle, setDocTitle] = useState("");
  const [uploading, setUploading] = useState(false);

  // Sync state
  const [syncDir, setSyncDir] = useState("");
  const [syncCollection, setSyncCollection] = useState("default");
  const [syncAclAllow, setSyncAclAllow] = useState("public");
  const [deleteMissing, setDeleteMissing] = useState(true);
  const [syncing, setSyncing] = useState(false);
  const [lastSync, setLastSync] = useState<SyncResult | null>(null);

  // New collection state
  const [newColId, setNewColId] = useState("");
  const [newColName, setNewColName] = useState("");
  const [newColDesc, setNewColDesc] = useState("");

  const loadData = useCallback(async () => {
    setLoading(true);
    try {
      const [docRows, jobRows] = await Promise.all([
        listDocuments(token),
        isKM ? listJobs(token).catch(() => []) : Promise.resolve([]),
      ]);
      setDocs(docRows);
      setJobs(jobRows);
    } catch (err) {
      setNotice({
        kind: "err",
        text: err instanceof Error ? err.message : "Failed to load documents",
      });
    } finally {
      setLoading(false);
    }
  }, [token, isKM]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const hasActiveJob = jobs.some((j) => j.status === "running" || j.status === "queued");

  useEffect(() => {
    if (!hasActiveJob || !isKM) return;
    const timer = setInterval(() => {
      loadData();
    }, 2000);
    return () => clearInterval(timer);
  }, [hasActiveJob, isKM, loadData]);

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile) return;
    setUploading(true);
    setNotice(null);
    try {
      const res = await uploadDocument(token, {
        file: selectedFile,
        collection_id: uploadCollection,
        acl_allow: aclAllow,
        acl_deny: aclDeny,
        title: docTitle || undefined,
        background: true,
      });
      setNotice({
        kind: "ok",
        text:
          res.operation === "queued"
            ? `Queued "${selectedFile.name}" for parsing & indexing (live status below).`
            : `Document "${res.document?.title}" ${res.operation} (${res.document?.chunk_count ?? 0} chunks).`,
      });
      setSelectedFile(null);
      setDocTitle("");
      await loadData();
    } catch (err) {
      setNotice({
        kind: "err",
        text: err instanceof Error ? err.message : "Upload failed",
      });
    } finally {
      setUploading(false);
    }
  };

  const handleSync = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!syncDir.trim()) return;
    setSyncing(true);
    setNotice(null);
    try {
      const res = await syncDirectory(token, {
        collection_id: syncCollection,
        directory_path: syncDir.trim(),
        acl_allow: syncAclAllow
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean),
        acl_deny: [],
        delete_missing: deleteMissing,
      });
      setLastSync(res);
      setNotice({
        kind: "ok",
        text: `Delta sync finished: ${res.indexed} indexed, ${res.updated} updated, ${res.skipped} skipped, ${res.deleted} deleted.`,
      });
      await loadData();
    } catch (err) {
      setNotice({
        kind: "err",
        text: err instanceof Error ? err.message : "Directory sync failed",
      });
    } finally {
      setSyncing(false);
    }
  };

  const handleCreateCollection = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newColId.trim() || !newColName.trim()) return;
    setNotice(null);
    try {
      await createCollection(token, {
        id: newColId.trim(),
        name: newColName.trim(),
        description: newColDesc.trim(),
        default_acl_allow: ["public"],
      });
      setNewColId("");
      setNewColName("");
      setNewColDesc("");
      await onRefreshCollections();
      setNotice({ kind: "ok", text: "Collection created." });
    } catch (err) {
      setNotice({
        kind: "err",
        text: err instanceof Error ? err.message : "Failed to create collection",
      });
    }
  };

  const handleDelete = async (doc: DocumentItem) => {
    setNotice(null);
    try {
      await deleteDocument(token, doc.id);
      setNotice({ kind: "ok", text: `Deleted "${doc.title}" from vector & keyword indexes.` });
      await loadData();
    } catch (err) {
      setNotice({
        kind: "err",
        text: err instanceof Error ? err.message : "Delete failed",
      });
    }
  };

  return (
    <div className="space-y-6">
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

      {!isKM && (
        <div className="flex items-center gap-2.5 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900">
          <Lock className="h-4 w-4 shrink-0 text-amber-600" />
          <span>
            Active identity (<strong>{principal?.user_id}</strong>) has read-only access. Switch
            to <strong>Knowledge Manager</strong> or <strong>Platform Admin</strong> in the header
            to upload, sync, or delete documents.
          </span>
        </div>
      )}

      <div className="grid gap-5 lg:grid-cols-3">
        {/* Upload Document Card */}
        <form
          onSubmit={handleUpload}
          className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs"
        >
          <div className="flex items-center gap-2">
            <Upload className="h-4 w-4 text-indigo-600" />
            <h2 className="text-sm font-semibold text-slate-900">Upload & Parse (Docling)</h2>
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Supports PDF, DOCX, PPTX, XLSX, HTML, Markdown, TXT, and scanned images.
          </p>

          <div className="mt-4 space-y-3">
            <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-slate-50/70 p-4 text-center transition hover:border-indigo-400 hover:bg-indigo-50/30">
              <span className="text-xs font-medium text-slate-700">
                {selectedFile ? selectedFile.name : "Choose a document to index"}
              </span>
              <span className="mt-0.5 text-[11px] text-slate-400">
                {selectedFile ? `${Math.ceil(selectedFile.size / 1024)} KB` : "Click to browse"}
              </span>
              <input
                type="file"
                className="sr-only"
                onChange={(e) => setSelectedFile(e.target.files?.[0] || null)}
              />
            </label>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="mb-1 block text-[11px] font-medium text-slate-600">
                  Collection
                </label>
                <select
                  value={uploadCollection}
                  onChange={(e) => setUploadCollection(e.target.value)}
                  className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs focus:border-indigo-500 focus:outline-none"
                >
                  {collections.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.name}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium text-slate-600">
                  Title Override
                </label>
                <input
                  type="text"
                  placeholder="Optional title"
                  value={docTitle}
                  onChange={(e) => setDocTitle(e.target.value)}
                  className="w-full rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs focus:border-indigo-500 focus:outline-none"
                />
              </div>
            </div>

            <div>
              <label className="mb-1 block text-[11px] font-medium text-slate-600">
                ACL Allow Principals (comma-separated)
              </label>
              <input
                type="text"
                value={aclAllow}
                onChange={(e) => setAclAllow(e.target.value)}
                className="w-full rounded-lg border border-slate-200 px-2.5 py-1.5 font-mono text-xs focus:border-indigo-500 focus:outline-none"
              />
              <div className="mt-1.5 flex flex-wrap gap-1">
                {ACL_SUGGESTIONS.map((tag) => (
                  <button
                    key={tag}
                    type="button"
                    onClick={() => setAclAllow(tag)}
                    className="rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-slate-600 hover:bg-slate-200"
                  >
                    {tag}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label className="mb-1 block text-[11px] font-medium text-slate-600">
                ACL Deny Principals (optional)
              </label>
              <input
                type="text"
                placeholder="e.g. user:contractor1"
                value={aclDeny}
                onChange={(e) => setAclDeny(e.target.value)}
                className="w-full rounded-lg border border-slate-200 px-2.5 py-1.5 font-mono text-xs focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <button
              type="submit"
              disabled={!isKM || !selectedFile || uploading}
              className="w-full rounded-lg bg-indigo-600 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {uploading ? "Parsing & Embedding..." : "Ingest Document"}
            </button>
          </div>
        </form>

        {/* Directory Delta Sync Card */}
        <form
          onSubmit={handleSync}
          className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs"
        >
          <div className="flex items-center gap-2">
            <FolderSync className="h-4 w-4 text-indigo-600" />
            <h2 className="text-sm font-semibold text-slate-900">Folder Delta Sync</h2>
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Re-indexes changed SHA-256 files, skips unchanged ones, and cleans deleted files.
          </p>

          <div className="mt-4 space-y-3">
            <div>
              <label className="mb-1 block text-[11px] font-medium text-slate-600">
                Local Folder Path
              </label>
              <input
                type="text"
                placeholder="C:\path\to\knowledge-docs"
                value={syncDir}
                onChange={(e) => setSyncDir(e.target.value)}
                className="w-full rounded-lg border border-slate-200 px-2.5 py-1.5 font-mono text-xs focus:border-indigo-500 focus:outline-none"
              />
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div>
                <label className="mb-1 block text-[11px] font-medium text-slate-600">
                  Collection
                </label>
                <select
                  value={syncCollection}
                  onChange={(e) => setSyncCollection(e.target.value)}
                  className="w-full rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs focus:border-indigo-500 focus:outline-none"
                >
                  {collections.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.name}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1 block text-[11px] font-medium text-slate-600">
                  ACL Allow
                </label>
                <input
                  type="text"
                  value={syncAclAllow}
                  onChange={(e) => setSyncAclAllow(e.target.value)}
                  className="w-full rounded-lg border border-slate-200 px-2.5 py-1.5 font-mono text-xs focus:border-indigo-500 focus:outline-none"
                />
              </div>
            </div>

            <label className="flex items-center gap-2 text-xs text-slate-700">
              <input
                type="checkbox"
                checked={deleteMissing}
                onChange={(e) => setDeleteMissing(e.target.checked)}
                className="rounded border-slate-300 text-indigo-600"
              />
              Delete documents removed from folder
            </label>

            {lastSync && (
              <div className="rounded-lg bg-slate-50 p-2.5 font-mono text-[11px] text-slate-700">
                +{lastSync.indexed} new &middot; ~{lastSync.updated} upd &middot; =
                {lastSync.skipped} skip &middot; -{lastSync.deleted} del
              </div>
            )}

            <button
              type="submit"
              disabled={!isKM || !syncDir.trim() || syncing}
              className="w-full rounded-lg bg-slate-900 py-2 text-xs font-semibold text-white transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {syncing ? "Syncing Folder..." : "Run Incremental Sync"}
            </button>
          </div>
        </form>

        {/* Create Collection Card */}
        <form
          onSubmit={handleCreateCollection}
          className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs"
        >
          <div className="flex items-center gap-2">
            <FolderPlus className="h-4 w-4 text-indigo-600" />
            <h2 className="text-sm font-semibold text-slate-900">Collections</h2>
          </div>
          <p className="mt-1 text-xs text-slate-500">
            Organize sources into logical namespaces filterable in chat.
          </p>

          <div className="mt-4 space-y-2.5">
            <input
              type="text"
              placeholder="Collection ID (e.g. hr-policies)"
              value={newColId}
              onChange={(e) => setNewColId(e.target.value)}
              className="w-full rounded-lg border border-slate-200 px-2.5 py-1.5 font-mono text-xs focus:border-indigo-500 focus:outline-none"
            />
            <input
              type="text"
              placeholder="Display Name (e.g. HR Policies)"
              value={newColName}
              onChange={(e) => setNewColName(e.target.value)}
              className="w-full rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs focus:border-indigo-500 focus:outline-none"
            />
            <input
              type="text"
              placeholder="Description (optional)"
              value={newColDesc}
              onChange={(e) => setNewColDesc(e.target.value)}
              className="w-full rounded-lg border border-slate-200 px-2.5 py-1.5 text-xs focus:border-indigo-500 focus:outline-none"
            />
            <button
              type="submit"
              disabled={!isKM || !newColId.trim() || !newColName.trim()}
              className="w-full rounded-lg border border-slate-200 bg-slate-50 py-2 text-xs font-semibold text-slate-800 transition hover:bg-slate-100 disabled:cursor-not-allowed disabled:opacity-40"
            >
              Create Collection
            </button>
          </div>

          <div className="mt-4 flex flex-wrap gap-1.5 border-t border-slate-100 pt-3">
            {collections.map((c) => (
              <span
                key={c.id}
                className="rounded-md bg-slate-100 px-2 py-1 text-[11px] font-medium text-slate-700"
              >
                {c.name}{" "}
                <span className="font-mono text-[10px] text-slate-400">({c.id})</span>
              </span>
            ))}
          </div>
        </form>
      </div>

      {/* Document Inventory */}
      <section className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs">
        <div className="flex items-center justify-between border-b border-slate-100 pb-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Accessible Document Inventory ({docs.length})
            </h2>
            <p className="text-xs text-slate-500">
              Filtered strictly by your current identity&apos;s ACL principals.
            </p>
          </div>
          <button
            type="button"
            onClick={loadData}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </div>

        <div className="mt-3 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-100 text-[11px] uppercase tracking-wider text-slate-500">
              <tr>
                <th className="py-2 pr-4">Document</th>
                <th className="py-2 pr-4">Collection</th>
                <th className="py-2 pr-4">Chunks</th>
                <th className="py-2 pr-4">ACL Allow / Deny</th>
                <th className="py-2 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {docs.length === 0 ? (
                <tr>
                  <td colSpan={5} className="py-8 text-center text-slate-500">
                    No accessible documents found for this persona.
                  </td>
                </tr>
              ) : (
                docs.map((doc) => (
                  <tr key={doc.id} className="hover:bg-slate-50/70">
                    <td className="py-2.5 pr-4">
                      <div className="font-semibold text-slate-900">{doc.title}</div>
                      <div className="max-w-xs truncate font-mono text-[10px] text-slate-400">
                        {doc.source_uri}
                      </div>
                    </td>
                    <td className="py-2.5 pr-4">
                      <span className="rounded bg-slate-100 px-2 py-0.5 font-mono text-[11px] text-slate-700">
                        {doc.collection_id}
                      </span>
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-slate-700">{doc.chunk_count}</td>
                    <td className="py-2.5 pr-4">
                      <div className="flex flex-wrap gap-1">
                        {doc.acl_allow.map((a) => (
                          <span
                            key={`a-${a}`}
                            className="rounded bg-emerald-50 px-1.5 py-0.5 font-mono text-[10px] text-emerald-700 ring-1 ring-emerald-200"
                          >
                            +{a}
                          </span>
                        ))}
                        {doc.acl_deny.map((d) => (
                          <span
                            key={`d-${d}`}
                            className="rounded bg-rose-50 px-1.5 py-0.5 font-mono text-[10px] text-rose-700 ring-1 ring-rose-200"
                          >
                            -{d}
                          </span>
                        ))}
                      </div>
                    </td>
                    <td className="py-2.5 text-right">
                      {isKM && (
                        <button
                          type="button"
                          onClick={() => handleDelete(doc)}
                          aria-label={`Delete ${doc.title}`}
                          className="rounded-md p-1.5 text-slate-400 transition hover:bg-rose-50 hover:text-rose-600"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      )}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Recent Sync Jobs */}
      {isKM && jobs.length > 0 && (
        <section className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-xs">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-slate-900">Recent Ingestion Jobs</h2>
            {hasActiveJob && (
              <span className="inline-flex items-center gap-1.5 rounded-full bg-indigo-50 px-2.5 py-0.5 text-[11px] font-medium text-indigo-700">
                <Loader2 className="h-3 w-3 animate-spin" />
                Processing in background...
              </span>
            )}
          </div>
          <div className="mt-3 space-y-2">
            {jobs.slice(0, 8).map((job) => (
              <div
                key={job.id}
                className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-100 bg-slate-50/70 px-3 py-2 text-xs"
              >
                <div className="flex items-center gap-2">
                  {job.status === "running" || job.status === "queued" ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-indigo-600" />
                  ) : job.status === "completed" ? (
                    <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
                  ) : (
                    <AlertCircle className="h-3.5 w-3.5 text-rose-600" />
                  )}
                  <span className="font-mono text-[11px] text-slate-800">{job.source_uri}</span>
                </div>
                <div className="text-[11px] text-slate-500">
                  {job.status} &middot; {job.documents_processed} docs &middot; {job.chunks_created}{" "}
                  chunks{job.error ? ` · ${job.error}` : ""}
                </div>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
