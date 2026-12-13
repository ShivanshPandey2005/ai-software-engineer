import type {
  ChatRequest,
  ChatResponse,
  DebugRequest,
  DebugResponse,
  ErrorEnvelope,
  ExplainRequest,
  ExplainResponse,
  GenerateRequest,
  GenerateResponse,
  HealthResponse,
  RagAskRequest,
  RagAskResponse,
  RagDeleteResponse,
  RagIngestJobResponse,
  RagIngestRequest,
  RagIngestResponse,
  RagSearchRequest,
  RagSearchResponse,
  RagStatusResponse,
  TestsResponse,
  UnitTestsRequest,
} from "@/types/api";

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_BASE_URL || "http://127.0.0.1:8000"
).replace(/\/+$/, "");

export class ApiClientError extends Error {
  status: number;
  code: string;
  details?: unknown;

  constructor(status: number, code: string, message: string, details?: unknown) {
    super(message);
    this.name = "ApiClientError";
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers: {
        "Content-Type": "application/json",
        ...(init?.headers ?? {}),
      },
      cache: "no-store",
    });
  } catch (err) {
    throw new ApiClientError(
      0,
      "network_error",
      `Cannot reach FastAPI backend at ${API_BASE_URL}. Ensure Uvicorn is running.`,
      err instanceof Error ? err.message : String(err),
    );
  }

  const rawText = await response.text();
  let parsed: unknown = null;
  if (rawText) {
    try {
      parsed = JSON.parse(rawText);
    } catch {
      throw new ApiClientError(
        response.status,
        "invalid_json",
        `Backend returned non-JSON response (HTTP ${response.status}).`,
      );
    }
  }

  if (!response.ok) {
    const errBody = parsed as Partial<ErrorEnvelope> | null;
    if (errBody?.error?.message) {
      throw new ApiClientError(
        response.status,
        errBody.error.code || "api_error",
        errBody.error.message,
        errBody.error.details,
      );
    }
    throw new ApiClientError(
      response.status,
      "http_error",
      `Request failed with HTTP ${response.status}.`,
      parsed,
    );
  }

  return parsed as T;
}

export const apiClient = {
  getHealth: (): Promise<HealthResponse> => requestJson("/health", { method: "GET" }),

  chat: (payload: ChatRequest): Promise<ChatResponse> =>
    requestJson("/api/v1/chat", { method: "POST", body: JSON.stringify(payload) }),

  generateCode: (payload: GenerateRequest): Promise<GenerateResponse> =>
    requestJson("/api/v1/generate", { method: "POST", body: JSON.stringify(payload) }),

  debugCode: (payload: DebugRequest): Promise<DebugResponse> =>
    requestJson("/api/v1/debug", { method: "POST", body: JSON.stringify(payload) }),

  explainCode: (payload: ExplainRequest): Promise<ExplainResponse> =>
    requestJson("/api/v1/explain", { method: "POST", body: JSON.stringify(payload) }),

  generateTests: (payload: UnitTestsRequest): Promise<TestsResponse> =>
    requestJson("/api/v1/tests", { method: "POST", body: JSON.stringify(payload) }),

  getRagStatus: (): Promise<RagStatusResponse> =>
    requestJson("/api/v1/rag/status", { method: "GET" }),

  ingestRepo: (payload: RagIngestRequest): Promise<RagIngestResponse> =>
    requestJson("/api/v1/rag/ingest", { method: "POST", body: JSON.stringify(payload) }),

  startIngestJob: (payload: RagIngestRequest): Promise<RagIngestJobResponse> =>
    requestJson("/api/v1/rag/ingest/jobs", { method: "POST", body: JSON.stringify(payload) }),

  getIngestJob: (jobId: string): Promise<RagIngestJobResponse> =>
    requestJson(`/api/v1/rag/ingest/jobs/${encodeURIComponent(jobId)}`, { method: "GET" }),

  searchCode: (payload: RagSearchRequest): Promise<RagSearchResponse> =>
    requestJson("/api/v1/rag/search", { method: "POST", body: JSON.stringify(payload) }),

  askRepo: (payload: RagAskRequest): Promise<RagAskResponse> =>
    requestJson("/api/v1/rag/ask", { method: "POST", body: JSON.stringify(payload) }),

  deleteRepo: (repoId: string): Promise<RagDeleteResponse> =>
    requestJson(`/api/v1/rag/repos/${encodeURIComponent(repoId)}`, { method: "DELETE" }),
};
