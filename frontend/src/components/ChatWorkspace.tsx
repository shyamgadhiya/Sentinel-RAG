"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Cpu,
  FileText,
  Layers,
  Loader2,
  Plus,
  Send,
  ShieldAlert,
  Sparkles,
  Square,
  ThumbsDown,
  ThumbsUp,
} from "lucide-react";
import { streamChat, submitFeedback } from "@/lib/api";
import type { ChatMessageItem, Citation, Collection, Principal } from "@/lib/types";

interface ChatWorkspaceProps {
  token: string | null;
  principal: Principal | null;
  collections: Collection[];
}

const STARTER_PROMPTS = [
  "Summarize the leave or vacation policy with page citations.",
  "What is our incident escalation SLA by support tier?",
  "What sensitive compensation policies do I have access to?",
  "What is the office Friday lunch menu? (Tests honest refusal)",
];

function renderAnswerWithCitations(
  text: string,
  citations: Citation[],
  onSelectCitation: (cit: Citation) => void,
) {
  const byId = new Map(citations.map((c) => [c.source_id, c]));
  const parts = text.split(/(\[S\d+\])/g);
  return parts.map((part, idx) => {
    const match = part.match(/^\[(S\d+)\]$/);
    if (!match) {
      return <React.Fragment key={idx}>{part}</React.Fragment>;
    }
    const cit = byId.get(match[1]);
    if (!cit) {
      return (
        <span
          key={idx}
          className="mx-0.5 inline-flex items-center rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[11px] font-medium text-slate-600"
        >
          {part}
        </span>
      );
    }
    return (
      <button
        key={idx}
        type="button"
        onClick={() => onSelectCitation(cit)}
        title={`${cit.document_title} (p. ${cit.page_number})`}
        className="mx-0.5 inline-flex items-center rounded bg-indigo-50 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-indigo-700 ring-1 ring-indigo-200 transition hover:bg-indigo-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-indigo-500"
      >
        {match[1]} &middot; p.{cit.page_number}
      </button>
    );
  });
}

export function ChatWorkspace({ token, principal, collections }: ChatWorkspaceProps) {
  const [conversationId, setConversationId] = useState(() => `conv-${Date.now()}`);
  const [messages, setMessages] = useState<ChatMessageItem[]>([]);
  const [input, setInput] = useState("");
  const [selectedCollections, setSelectedCollections] = useState<string[]>([]);
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [activeMessageId, setActiveMessageId] = useState<string | null>(null);
  const [selectedChunkId, setSelectedChunkId] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const endRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length]);

  const activeCitations = useMemo(() => {
    const target =
      messages.find((m) => m.id === activeMessageId && m.role === "assistant") ||
      [...messages].reverse().find((m) => m.role === "assistant" && (m.meta?.citations?.length ?? 0) > 0);
    return target?.meta?.citations ?? [];
  }, [messages, activeMessageId]);

  const toggleCollection = (id: string) => {
    setSelectedCollections((prev) =>
      prev.includes(id) ? prev.filter((c) => c !== id) : [...prev, id],
    );
  };

  const resetConversation = () => {
    abortRef.current?.abort();
    setMessages([]);
    setConversationId(`conv-${Date.now()}`);
    setError(null);
    setActiveMessageId(null);
    setSelectedChunkId(null);
  };

  const sendQuery = async (rawQuery?: string) => {
    const query = (rawQuery ?? input).trim();
    if (!query || streaming) return;

    setError(null);
    if (!rawQuery) setInput("");

    const history = messages
      .filter((m) => !m.streaming)
      .slice(-6)
      .map((m) => ({ role: m.role, content: m.content }));

    const userMsg: ChatMessageItem = {
      id: `u-${Date.now()}`,
      role: "user",
      content: query,
    };
    const assistantId = `a-${Date.now()}`;
    const assistantStub: ChatMessageItem = {
      id: assistantId,
      role: "assistant",
      content: "",
      streaming: true,
    };

    setMessages((prev) => [...prev, userMsg, assistantStub]);
    setActiveMessageId(assistantId);
    setSelectedChunkId(null);
    setStreaming(true);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await streamChat(
        token,
        {
          query,
          conversation_id: conversationId,
          history,
          collection_ids: selectedCollections.length ? selectedCollections : null,
        },
        {
          onMeta: (meta) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      meta: {
                        citations: meta.citations,
                        rewritten_query: meta.rewritten_query,
                        trace_id: meta.trace_id,
                        refused: false,
                        route_used: "",
                        fallback_used: false,
                        ttft_ms: 0,
                        total_ms: 0,
                        usage: { prompt_tokens: 0, completion_tokens: 0, estimated_cost_usd: 0 },
                        guardrail_flags: [],
                      },
                    }
                  : m,
              ),
            );
          },
          onToken: (delta) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, content: m.content + delta } : m,
              ),
            );
          },
          onDone: (finalPayload) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      content: finalPayload.answer,
                      streaming: false,
                      meta: {
                        citations: finalPayload.citations,
                        refused: finalPayload.refused,
                        refusal_reason: finalPayload.refusal_reason,
                        rewritten_query: finalPayload.rewritten_query,
                        route_used: finalPayload.route_used,
                        fallback_used: finalPayload.fallback_used,
                        trace_id: finalPayload.trace_id,
                        ttft_ms: finalPayload.ttft_ms,
                        total_ms: finalPayload.total_ms,
                        usage: finalPayload.usage,
                        guardrail_flags: finalPayload.guardrail_flags,
                      },
                    }
                  : m,
              ),
            );
          },
        },
        controller.signal,
      );
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        const msg = err instanceof Error ? err.message : "Failed to reach RAG backend";
        setError(msg);
        setMessages((prev) => prev.filter((m) => m.id !== assistantId || m.content.length > 0));
      } else {
        setMessages((prev) =>
          prev.map((m) => (m.id === assistantId ? { ...m, streaming: false } : m)),
        );
      }
    } finally {
      setStreaming(false);
      abortRef.current = null;
    }
  };

  const handleFeedback = async (msg: ChatMessageItem, rating: "up" | "down") => {
    if (!msg.meta?.trace_id) return;
    try {
      await submitFeedback(token, {
        trace_id: msg.meta.trace_id,
        conversation_id: conversationId,
        rating,
      });
      setMessages((prev) =>
        prev.map((m) => (m.id === msg.id ? { ...m, feedback: rating } : m)),
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not record feedback");
    }
  };

  return (
    <div className="grid flex-1 gap-5 lg:grid-cols-[1fr_360px]">
      {/* Main Chat Column */}
      <section className="flex min-h-[calc(100vh-8.5rem)] flex-col overflow-hidden rounded-2xl border border-slate-200/80 bg-white shadow-xs">
        {/* Toolbar */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-4 py-3">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="mr-1 inline-flex items-center gap-1 text-xs font-medium text-slate-500">
              <Layers className="h-3.5 w-3.5" />
              Collections:
            </span>
            <button
              type="button"
              onClick={() => setSelectedCollections([])}
              className={`rounded-full px-2.5 py-1 text-xs font-medium transition ${
                selectedCollections.length === 0
                  ? "bg-slate-900 text-white"
                  : "bg-slate-100 text-slate-600 hover:bg-slate-200"
              }`}
            >
              All
            </button>
            {collections.map((c) => {
              const selected = selectedCollections.includes(c.id);
              return (
                <button
                  key={c.id}
                  type="button"
                  onClick={() => toggleCollection(c.id)}
                  className={`rounded-full px-2.5 py-1 text-xs font-medium transition ${
                    selected
                      ? "bg-indigo-600 text-white"
                      : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                  }`}
                >
                  {c.name}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={resetConversation}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-medium text-slate-600 transition hover:bg-slate-50 hover:text-slate-900"
          >
            <Plus className="h-3.5 w-3.5" />
            New chat
          </button>
        </div>

        {/* Message Feed */}
        <div
          aria-live="polite"
          className="flex-1 space-y-5 overflow-y-auto px-4 py-5 sm:px-6"
        >
          {messages.length === 0 ? (
            <div className="mx-auto flex max-w-xl flex-col items-center justify-center py-10 text-center">
              <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-2xl bg-indigo-50 text-indigo-600 ring-1 ring-indigo-100">
                <Sparkles className="h-6 w-6" />
              </div>
              <h1 className="text-lg font-semibold tracking-tight text-slate-900">
                Ask across your private knowledge base
              </h1>
              <p className="mt-1.5 text-sm text-slate-500">
                Answers are grounded in hybrid retrieval + cross-encoder reranking, enforced by
                your active ACLs (
                <span className="font-mono text-xs text-slate-700">
                  {principal?.user_id || "anonymous"}
                </span>
                ), with page-level citations and honest refusals.
              </p>
              <div className="mt-6 grid w-full gap-2 sm:grid-cols-2">
                {STARTER_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    onClick={() => sendQuery(prompt)}
                    className="rounded-xl border border-slate-200 bg-slate-50/60 p-3 text-left text-xs font-medium text-slate-700 transition hover:border-indigo-300 hover:bg-indigo-50/40"
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            messages.map((msg) => {
              if (msg.role === "user") {
                return (
                  <div key={msg.id} className="flex justify-end">
                    <div className="max-w-[82%] rounded-2xl rounded-tr-sm bg-slate-900 px-4 py-2.5 text-sm leading-relaxed text-white shadow-xs">
                      {msg.content}
                    </div>
                  </div>
                );
              }

              const meta = msg.meta;
              const isSelected = activeMessageId === msg.id;

              return (
                <article
                  key={msg.id}
                  onClick={() => setActiveMessageId(msg.id)}
                  className={`rounded-2xl border p-4 transition ${
                    isSelected
                      ? "border-indigo-200 bg-white shadow-xs"
                      : "border-slate-200/80 bg-slate-50/40 hover:border-slate-300"
                  }`}
                >
                  {meta?.rewritten_query && (
                    <div className="mb-2.5 inline-flex items-center gap-1.5 rounded-md bg-slate-100 px-2 py-1 text-[11px] text-slate-600">
                      <span className="font-semibold text-slate-700">Rewritten query:</span>
                      <span>{meta.rewritten_query}</span>
                    </div>
                  )}

                  {meta?.refused && (
                    <div className="mb-3 flex items-start gap-2 rounded-xl border border-amber-200 bg-amber-50/80 px-3 py-2 text-xs text-amber-900">
                      {meta.refusal_reason === "guardrail_blocked" ? (
                        <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
                      ) : (
                        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                      )}
                      <div>
                        <span className="font-semibold">
                          {meta.refusal_reason === "guardrail_blocked"
                            ? "Blocked by Guardrails"
                            : "Honest Refusal — Insufficient Accessible Evidence"}
                        </span>
                        <p className="mt-0.5 text-amber-800/90">
                          No matching authorized chunks passed the relevance gate, so no answer was
                          fabricated.
                        </p>
                      </div>
                    </div>
                  )}

                  <div className="whitespace-pre-wrap text-sm leading-relaxed text-slate-800">
                    {msg.content ? (
                      renderAnswerWithCitations(msg.content, meta?.citations ?? [], (cit) => {
                        setActiveMessageId(msg.id);
                        setSelectedChunkId(cit.chunk_id);
                      })
                    ) : (
                      <span className="inline-flex items-center gap-2 text-xs text-slate-500">
                        <Loader2 className="h-3.5 w-3.5 animate-spin text-indigo-600" />
                        Searching authorized documents & reranking...
                      </span>
                    )}
                    {msg.streaming && msg.content && (
                      <span className="ml-1 inline-block h-4 w-1.5 animate-pulse bg-indigo-500 align-middle" />
                    )}
                  </div>

                  {!msg.streaming && meta && (
                    <div className="mt-3.5 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-2.5 text-[11px] text-slate-500">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="inline-flex items-center gap-1 rounded bg-slate-100 px-1.5 py-0.5 font-mono text-slate-700">
                          <Cpu className="h-3 w-3 text-slate-500" />
                          {meta.route_used || "pipeline"}
                        </span>
                        {meta.fallback_used && (
                          <span className="rounded bg-amber-100 px-1.5 py-0.5 font-medium text-amber-800">
                            Fallback used
                          </span>
                        )}
                        <span>
                          TTFT {Math.round(meta.ttft_ms)}ms &middot; Total{" "}
                          {Math.round(meta.total_ms)}ms
                        </span>
                        {meta.usage.prompt_tokens > 0 && (
                          <span>
                            {meta.usage.prompt_tokens + meta.usage.completion_tokens} tok ($
                            {meta.usage.estimated_cost_usd.toFixed(5)})
                          </span>
                        )}
                        {meta.guardrail_flags.map((flag) => (
                          <span
                            key={flag}
                            className="rounded bg-emerald-50 px-1.5 py-0.5 font-mono text-[10px] text-emerald-700 ring-1 ring-emerald-200"
                          >
                            {flag}
                          </span>
                        ))}
                      </div>

                      <div className="flex items-center gap-1">
                        <button
                          type="button"
                          aria-label="Helpful answer"
                          onClick={(e) => {
                            e.stopPropagation();
                            handleFeedback(msg, "up");
                          }}
                          className={`rounded-md p-1.5 transition ${
                            msg.feedback === "up"
                              ? "bg-emerald-100 text-emerald-700"
                              : "text-slate-400 hover:bg-slate-100 hover:text-slate-700"
                          }`}
                        >
                          <ThumbsUp className="h-3.5 w-3.5" />
                        </button>
                        <button
                          type="button"
                          aria-label="Unhelpful answer"
                          onClick={(e) => {
                            e.stopPropagation();
                            handleFeedback(msg, "down");
                          }}
                          className={`rounded-md p-1.5 transition ${
                            msg.feedback === "down"
                              ? "bg-rose-100 text-rose-700"
                              : "text-slate-400 hover:bg-slate-100 hover:text-slate-700"
                          }`}
                        >
                          <ThumbsDown className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                  )}
                </article>
              );
            })
          )}
          <div ref={endRef} />
        </div>

        {/* Error Toast + Composer */}
        <div className="border-t border-slate-100 bg-white p-3 sm:p-4">
          {error && (
            <div className="mb-2.5 flex items-center justify-between rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
              <span>{error}</span>
              <button
                type="button"
                onClick={() => setError(null)}
                className="font-semibold text-rose-700 hover:underline"
              >
                Dismiss
              </button>
            </div>
          )}

          <form
            onSubmit={(e) => {
              e.preventDefault();
              sendQuery();
            }}
            className="flex items-end gap-2 rounded-xl border border-slate-200 bg-slate-50/70 p-2 focus-within:border-indigo-400 focus-within:bg-white focus-within:ring-2 focus-within:ring-indigo-100"
          >
            <textarea
              rows={1}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  sendQuery();
                }
              }}
              placeholder="Ask a question about your documents (Enter to send, Shift+Enter for newline)..."
              className="max-h-36 flex-1 resize-none bg-transparent px-2 py-1.5 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none"
            />
            {streaming ? (
              <button
                type="button"
                onClick={() => abortRef.current?.abort()}
                className="inline-flex h-9 items-center gap-1.5 rounded-lg bg-rose-600 px-3 text-xs font-medium text-white transition hover:bg-rose-700"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
                Stop
              </button>
            ) : (
              <button
                type="submit"
                disabled={!input.trim()}
                className="inline-flex h-9 items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 text-xs font-medium text-white shadow-xs transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-40"
              >
                <Send className="h-3.5 w-3.5" />
                Send
              </button>
            )}
          </form>
        </div>
      </section>

      {/* Right Evidence & Citations Drawer */}
      <aside className="flex flex-col rounded-2xl border border-slate-200/80 bg-white p-4 shadow-xs lg:max-h-[calc(100vh-8.5rem)]">
        <div className="flex items-center justify-between border-b border-slate-100 pb-3">
          <div className="flex items-center gap-2">
            <BookOpen className="h-4 w-4 text-indigo-600" />
            <h2 className="text-sm font-semibold text-slate-900">Sources & Evidence</h2>
          </div>
          <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
            {activeCitations.length} cited
          </span>
        </div>

        <div className="mt-3 flex-1 space-y-2.5 overflow-y-auto pr-1">
          {activeCitations.length === 0 ? (
            <div className="flex h-48 flex-col items-center justify-center rounded-xl border border-dashed border-slate-200 p-4 text-center text-xs text-slate-500">
              <FileText className="mb-2 h-6 w-6 text-slate-300" />
              Page-level source snippets and reranker relevance scores will appear here when a
              grounded answer is generated.
            </div>
          ) : (
            activeCitations.map((cit) => {
              const highlighted = selectedChunkId === cit.chunk_id;
              const pct = Math.max(0, Math.min(100, Math.round(cit.score * 100)));
              return (
                <div
                  key={cit.chunk_id}
                  onClick={() => setSelectedChunkId(cit.chunk_id)}
                  className={`cursor-pointer rounded-xl border p-3 transition ${
                    highlighted
                      ? "border-indigo-400 bg-indigo-50/50 ring-2 ring-indigo-100"
                      : "border-slate-200/80 bg-slate-50/50 hover:border-slate-300"
                  }`}
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="flex items-center gap-1.5">
                      <span className="rounded bg-indigo-600 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-white">
                        {cit.source_id}
                      </span>
                      <span className="text-xs font-semibold text-slate-900">
                        {cit.document_title}
                      </span>
                    </div>
                    <span className="shrink-0 rounded-md bg-white px-1.5 py-0.5 font-mono text-[10px] font-medium text-slate-600 ring-1 ring-slate-200">
                      Page {cit.page_number}
                    </span>
                  </div>

                  <p className="mt-2 line-clamp-5 text-xs leading-relaxed text-slate-700">
                    {cit.snippet}
                  </p>

                  <div className="mt-2.5 flex items-center justify-between gap-2 text-[10px] text-slate-500">
                    <span className="truncate font-mono">{cit.source_uri}</span>
                    <span className="inline-flex shrink-0 items-center gap-1 font-medium text-emerald-700">
                      <CheckCircle2 className="h-3 w-3" />
                      {pct}% match
                    </span>
                  </div>
                </div>
              );
            })
          )}
        </div>
      </aside>
    </div>
  );
}
