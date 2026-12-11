export interface Principal {
  user_id: string;
  email?: string | null;
  roles: string[];
  groups: string[];
  auth_mode: string;
}

export interface Collection {
  id: string;
  name: string;
  description: string;
  default_acl_allow: string[];
  created_at: string;
}

export interface DocumentItem {
  id: string;
  collection_id: string;
  source_uri: string;
  title: string;
  file_ext: string;
  content_hash: string;
  acl_allow: string[];
  acl_deny: string[];
  status: string;
  chunk_count: number;
  metadata: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface SyncResult {
  job_id: string;
  collection_id: string;
  indexed: number;
  updated: number;
  skipped: number;
  deleted: number;
  failed: number;
  errors: string[];
}

export interface IngestionJob {
  id: string;
  collection_id: string;
  source_uri: string;
  status: string;
  documents_processed: number;
  chunks_created: number;
  error?: string | null;
  started_at: string;
  finished_at?: string | null;
}

export interface Citation {
  source_id: string;
  document_id: string;
  document_title: string;
  source_uri: string;
  page_number: number;
  chunk_id: string;
  snippet: string;
  score: number;
}

export interface TokenUsage {
  prompt_tokens: number;
  completion_tokens: number;
  estimated_cost_usd: number;
}

export interface ChatResponse {
  answer: string;
  citations: Citation[];
  refused: boolean;
  refusal_reason?: string | null;
  rewritten_query?: string | null;
  route_used: string;
  fallback_used: boolean;
  trace_id: string;
  ttft_ms: number;
  total_ms: number;
  usage: TokenUsage;
  guardrail_flags: string[];
}

export interface ChatTurn {
  role: "user" | "assistant";
  content: string;
}

export interface ChatMessageItem {
  id: string;
  role: "user" | "assistant";
  content: string;
  streaming?: boolean;
  meta?: Omit<ChatResponse, "answer">;
  feedback?: "up" | "down";
}

export interface RuntimeConfigData {
  chunk_size: number;
  chunk_overlap: number;
  vector_top_k: number;
  keyword_top_k: number;
  rerank_top_n: number;
  rrf_k: number;
  min_rerank_score: number;
  min_vector_score: number;
  fast_model: string;
  strong_model: string;
  fallback_model: string;
  groq_fallback_model: string;
  pii_mode: "redact" | "block" | "off";
}

export interface ConfigVersion {
  version: number;
  is_active: boolean;
  config: RuntimeConfigData;
  note: string;
  created_by: string;
  created_at: string;
}

export interface AnalyticsSummary {
  total_queries: number;
  refusal_rate: number;
  fallback_rate: number;
  p95_ttft_ms: number;
  p95_total_ms: number;
  total_prompt_tokens: number;
  total_completion_tokens: number;
  total_estimated_cost_usd: number;
  feedback_up: number;
  feedback_down: number;
  total_documents: number;
  total_chunks: number;
}

export interface AuditLogEntry {
  id: string;
  event_type: string;
  user_id: string;
  principals: string[];
  resource_type: string;
  resource_id: string;
  details: Record<string, unknown>;
  allowed: boolean;
  created_at: string;
}

export interface PersonaPreset {
  id: string;
  label: string;
  subtitle: string;
  user_id: string;
  roles: string[];
  groups: string[];
}
