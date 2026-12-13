export type DetailLevel = "low" | "medium" | "high";

export interface InferenceMetrics {
  latency_ms: number;
  prompt_tokens: number;
  completion_tokens: number;
  tokens_per_second?: number | null;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  api_status: "ok";
  provider?: "ollama" | "openai_compatible";
  ollama_reachable: boolean;
  configured_model: string;
  model_available: boolean;
  installed_models?: string[];
  ollama_base_url: string;
  detail?: string | null;
}

export interface ChatHistoryMessage {
  role: "user" | "assistant";
  content: string;
}

export interface ChatRequest {
  message: string;
  conversation_id?: string;
  history?: ChatHistoryMessage[];
  temperature?: number;
  model?: string;
}

export interface ChatResponse {
  success: boolean;
  response: string;
  model: string;
  conversation_id: string;
  metrics: InferenceMetrics;
}

export interface GenerateRequest {
  prompt: string;
  language: string;
  requirements?: string[];
  temperature?: number;
  model?: string;
}

export interface GenerateResponse {
  success: boolean;
  model: string;
  language: string;
  code?: string | null;
  verified?: boolean | null;
  verification_checker?: string | null;
  verification_warnings?: string[];
  response: string;
  metrics: InferenceMetrics;
}

export interface DebugRequest {
  code: string;
  language: string;
  error_message?: string;
  temperature?: number;
  model?: string;
}

export interface DebugResponse {
  success: boolean;
  model: string;
  language: string;
  bug_detected?: boolean | null;
  identified_issue: string;
  explanation: string;
  corrected_code?: string | null;
  edge_cases: string[];
  response: string;
  metrics: InferenceMetrics;
}

export interface ExplainRequest {
  code: string;
  language: string;
  detail_level: DetailLevel;
  temperature?: number;
  model?: string;
}

export interface ExplainResponse {
  success: boolean;
  model: string;
  language: string;
  detail_level: string;
  explanation: string;
  complexity?: string | null;
  response: string;
  metrics: InferenceMetrics;
}

export interface UnitTestsRequest {
  code: string;
  language: string;
  framework: string;
  temperature?: number;
  model?: string;
}

export interface TestsResponse {
  success: boolean;
  model: string;
  language: string;
  framework: string;
  test_code?: string | null;
  covered_cases: string[];
  response: string;
  metrics: InferenceMetrics;
}

export interface RagSourceCitation {
  score: number;
  repo_id: string;
  file_path: string;
  language: string;
  symbol?: string | null;
  chunk_strategy: string;
  start_line: number;
  end_line: number;
  content: string;
}

export interface RagIngestRequest {
  repo_path: string;
  repo_id?: string;
  chunk_size?: number;
  chunk_overlap?: number;
  replace_existing?: boolean;
}

export interface RagIngestResponse {
  success: boolean;
  repo_id: string;
  repo_path: string;
  collection_name: string;
  embedding_model: string;
  embedding_dim: number;
  files_scanned: number;
  files_indexed: number;
  files_skipped: number;
  skip_reasons: Record<string, number>;
  chunks_created: number;
  duplicate_chunks_skipped: number;
  duration_ms: number;
}

export interface RagIngestJobResponse {
  success: boolean;
  job_id: string;
  status: "queued" | "running" | "completed" | "failed";
  repo_id: string;
  repo_path: string;
  files_scanned: number;
  total_chunks: number;
  chunks_processed: number;
  result?: RagIngestResponse | null;
  error?: string | null;
}

export interface RagSearchRequest {
  query: string;
  top_k?: number;
  repo_id?: string;
  language?: string;
}

export interface RagSearchResponse {
  success: boolean;
  query: string;
  collection_name: string;
  embedding_model: string;
  embedding_dim: number;
  total_results: number;
  results: RagSourceCitation[];
  latency_ms: number;
}

export interface RagAskRequest {
  question: string;
  top_k?: number;
  repo_id?: string;
  language?: string;
  temperature?: number;
  model?: string;
}

export interface RagAskResponse {
  success: boolean;
  question: string;
  answer: string;
  grounded: boolean;
  model?: string | null;
  sources: RagSourceCitation[];
  retrieval_latency_ms: number;
  metrics?: InferenceMetrics | null;
}

export interface RagStatusResponse {
  success: boolean;
  qdrant_mode: string;
  storage_location: string;
  collection_name: string;
  collection_exists: boolean;
  embedding_model: string;
  vector_dimension?: number | null;
  points_count: number;
  indexed_repos: string[];
}

export interface RagDeleteResponse {
  success: boolean;
  repo_id: string;
  collection_name: string;
}

export interface ErrorEnvelope {
  success: false;
  error: {
    code: string;
    message: string;
    details?: unknown;
  };
}
