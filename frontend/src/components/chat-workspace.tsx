"use client";

import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { Bot, Loader2, RotateCcw, Send, Sparkles, User } from "lucide-react";

import { MarkdownRenderer } from "@/components/markdown-renderer";
import { ErrorBanner, MetricsBar } from "@/components/metrics-badges";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Select } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { ApiClientError, apiClient } from "@/lib/api";
import type { ChatHistoryMessage, InferenceMetrics } from "@/types/api";

interface ChatTurn {
  id: string;
  role: "user" | "assistant";
  content: string;
  model?: string;
  metrics?: InferenceMetrics;
}

interface StoredChatState {
  conversationId: string;
  turns: ChatTurn[];
}

const STORAGE_KEY = "caise_chat_history_v1";
const CHAT_EVENT = "caise-chat-storage-change";
const DEFAULT_CHAT_STATE: StoredChatState = {
  conversationId: "session-local",
  turns: [],
};

let cachedRaw: string | null = null;
let cachedSnapshot: StoredChatState = DEFAULT_CHAT_STATE;
let turnSeq = 0;

function createId(prefix: string): string {
  turnSeq += 1;
  return `${prefix}-${Date.now().toString(36)}-${turnSeq}`;
}

function getChatSnapshot(): StoredChatState {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw === cachedRaw) return cachedSnapshot;
    cachedRaw = raw;
    if (!raw) {
      cachedSnapshot = DEFAULT_CHAT_STATE;
      return cachedSnapshot;
    }
    const parsed = JSON.parse(raw) as Partial<StoredChatState>;
    cachedSnapshot = {
      conversationId:
        typeof parsed.conversationId === "string" && parsed.conversationId
          ? parsed.conversationId
          : "session-local",
      turns: Array.isArray(parsed.turns) ? parsed.turns : [],
    };
    return cachedSnapshot;
  } catch {
    return DEFAULT_CHAT_STATE;
  }
}

function getServerChatSnapshot(): StoredChatState {
  return DEFAULT_CHAT_STATE;
}

function subscribeChatStore(callback: () => void): () => void {
  const onStorage = (e: StorageEvent) => {
    if (e.key === null || e.key === STORAGE_KEY) callback();
  };
  window.addEventListener("storage", onStorage);
  window.addEventListener(CHAT_EVENT, callback);
  return () => {
    window.removeEventListener("storage", onStorage);
    window.removeEventListener(CHAT_EVENT, callback);
  };
}

function writeChatStore(next: StoredChatState): void {
  const normalized: StoredChatState = {
    conversationId: next.conversationId,
    turns: next.turns.slice(-20),
  };
  try {
    const serialized = JSON.stringify(normalized);
    cachedRaw = serialized;
    cachedSnapshot = normalized;
    localStorage.setItem(STORAGE_KEY, serialized);
  } catch {
    cachedSnapshot = normalized;
  }
  window.dispatchEvent(new Event(CHAT_EVENT));
}

function clearChatStore(): void {
  const fresh: StoredChatState = {
    conversationId: createId("session"),
    turns: [],
  };
  try {
    localStorage.removeItem(STORAGE_KEY);
  } catch {
    // noop
  }
  cachedRaw = null;
  cachedSnapshot = fresh;
  window.dispatchEvent(new Event(CHAT_EVENT));
}

const QUICK_PROMPTS = [
  "Explain Python decorators with a practical timing example.",
  "How do I avoid N+1 SQL queries in FastAPI with SQLAlchemy?",
  "Implement an LRU cache using collections.OrderedDict in Python.",
  "Compare asyncpg vs sqlite3 concurrency patterns in Python backends.",
];

export function ChatWorkspace({ selectedModel }: { selectedModel?: string }) {
  const session = useSyncExternalStore(
    subscribeChatStore,
    getChatSnapshot,
    getServerChatSnapshot,
  );
  const { turns, conversationId } = session;
  const [input, setInput] = useState("");
  const [temperature, setTemperature] = useState<string>("0.2");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const scrollEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    scrollEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [turns.length, loading]);

  const handleSend = async (overrideMessage?: string) => {
    const message = (overrideMessage ?? input).trim();
    if (!message || loading) return;

    const history: ChatHistoryMessage[] = turns.slice(-10).map((t) => ({
      role: t.role,
      content: t.content,
    }));

    const userTurn: ChatTurn = { id: createId("u"), role: "user", content: message };
    const nextTurns = [...turns, userTurn];
    writeChatStore({ conversationId, turns: nextTurns });
    if (!overrideMessage) setInput("");
    setError(null);
    setLoading(true);

    try {
      const res = await apiClient.chat({
        message,
        conversation_id: conversationId,
        history,
        temperature: Number(temperature),
        model: selectedModel || undefined,
      });
      writeChatStore({
        conversationId: res.conversation_id,
        turns: [
          ...nextTurns,
          {
            id: createId("a"),
            role: "assistant",
            content: res.response,
            model: res.model,
            metrics: res.metrics,
          },
        ],
      });
    } catch (err) {
      setError(
        err instanceof ApiClientError
          ? `${err.message} (${err.code})`
          : "Failed to communicate with FastAPI chat endpoint.",
      );
    } finally {
      setLoading(false);
    }
  };

  const handleClear = () => {
    clearChatStore();
    setError(null);
  };

  return (
    <div className="flex h-full flex-col">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border bg-card/50 px-4 py-2.5">
        <div className="flex items-center gap-2">
          <h2 className="text-sm font-semibold">AI Engineering Chat</h2>
          <Badge variant="outline" className="text-[11px]">
            Browser session history
          </Badge>
        </div>
        <div className="flex items-center gap-2">
          <label className="text-xs text-muted-foreground" htmlFor="chat-temp">
            Temp
          </label>
          <Select
            id="chat-temp"
            value={temperature}
            onChange={(e) => setTemperature(e.target.value)}
            disabled={loading}
          >
            <option value="0.0">0.0 (Deterministic)</option>
            <option value="0.2">0.2 (Coding)</option>
            <option value="0.5">0.5 (Balanced)</option>
          </Select>
          <Button variant="outline" size="sm" onClick={handleClear} disabled={loading || turns.length === 0}>
            <RotateCcw className="h-3.5 w-3.5" />
            New Chat
          </Button>
        </div>
      </div>

      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {turns.length === 0 ? (
          <div className="mx-auto flex max-w-2xl flex-col items-center justify-center py-12 text-center">
            <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-xl border border-primary/40 bg-primary/15 text-indigo-300">
              <Sparkles className="h-5 w-5" />
            </div>
            <h3 className="text-base font-semibold">Custom AI Software Engineer</h3>
            <p className="mt-1 max-w-md text-xs text-muted-foreground">
              Chat locally with fine-tuned Qwen2.5-Coder-1.5B via Ollama. Multi-turn context stays
              in your browser and sends sequentially (`concurrency=1`) to fit 8 GB unified memory.
            </p>
            <div className="mt-6 grid w-full gap-2 sm:grid-cols-2">
              {QUICK_PROMPTS.map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => void handleSend(q)}
                  className="rounded-lg border border-border bg-card/80 p-3 text-left text-xs text-foreground/90 transition hover:border-primary/60 hover:bg-accent cursor-pointer"
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        ) : (
          turns.map((turn) => (
            <div
              key={turn.id}
              className={`mx-auto flex max-w-4xl gap-3 rounded-lg border p-4 ${
                turn.role === "user"
                  ? "border-border/80 bg-secondary/40"
                  : "border-border bg-card/90"
              }`}
            >
              <div
                className={`mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-md border ${
                  turn.role === "user"
                    ? "border-border bg-background text-muted-foreground"
                    : "border-primary/40 bg-primary/15 text-indigo-300"
                }`}
              >
                {turn.role === "user" ? <User className="h-4 w-4" /> : <Bot className="h-4 w-4" />}
              </div>
              <div className="min-w-0 flex-1 space-y-2.5">
                <div className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                  {turn.role === "user" ? "Developer" : "Assistant"}
                </div>
                {turn.role === "user" ? (
                  <p className="whitespace-pre-wrap text-sm">{turn.content}</p>
                ) : (
                  <MarkdownRenderer content={turn.content} />
                )}
                {turn.metrics ? <MetricsBar metrics={turn.metrics} model={turn.model} /> : null}
              </div>
            </div>
          ))
        )}

        {loading ? (
          <div className="mx-auto flex max-w-4xl items-center gap-2 rounded-lg border border-border bg-card p-3 text-xs text-muted-foreground">
            <Loader2 className="h-4 w-4 animate-spin text-indigo-400" />
            <span>Running local Ollama inference ({selectedModel || "qwen2.5-coder"})...</span>
          </div>
        ) : null}

        <div className="mx-auto max-w-4xl">
          <ErrorBanner message={error} />
        </div>
        <div ref={scrollEndRef} />
      </div>

      <div className="border-t border-border bg-card/60 p-3">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void handleSend();
          }}
          className="mx-auto flex max-w-4xl gap-2"
        >
          <Textarea
            rows={2}
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                void handleSend();
              }
            }}
            placeholder="Ask a coding question, request an implementation, or paste a snippet (Enter to send, Shift+Enter for newline)..."
            className="min-h-[52px] resize-none font-sans"
          />
          <Button type="submit" disabled={loading || !input.trim()} className="self-end h-[52px] px-5">
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
            Send
          </Button>
        </form>
      </div>
    </div>
  );
}
