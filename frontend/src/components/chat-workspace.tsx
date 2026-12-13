"use client";

import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { Bot, Loader2, RotateCcw, Send, Sparkles, User } from "lucide-react";

import { MarkdownRenderer } from "@/components/markdown-renderer";
import { ErrorBanner, MetricsBar } from "@/components/metrics-badges";
import { Button } from "@/components/ui/button";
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
  "Write a Python function to parse and validate JSON safely.",
  "How do I avoid slow N+1 SQL queries in FastAPI?",
  "Implement an LRU Cache class in Python with O(1) lookup.",
  "Explain async and await in JavaScript with a clear example.",
];

export function ChatWorkspace({ selectedModel }: { selectedModel?: string }) {
  const session = useSyncExternalStore(
    subscribeChatStore,
    getChatSnapshot,
    getServerChatSnapshot,
  );
  const { turns, conversationId } = session;
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const scrollEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    scrollEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [turns.length, loading]);

  const handleSend = async (overrideMessage?: string) => {
    const message = (overrideMessage ?? input).trim();
    if (!message || loading) return;

    const recentTurns = turns.slice(-6);
    const boundedHistory: ChatHistoryMessage[] = [];
    let historyChars = 0;
    for (let i = recentTurns.length - 1; i >= 0; i -= 1) {
      const content = recentTurns[i].content.slice(0, 1800);
      if (boundedHistory.length > 0 && historyChars + content.length > 4200) break;
      boundedHistory.unshift({ role: recentTurns[i].role, content });
      historyChars += content.length;
    }
    const history = boundedHistory;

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
        temperature: 0.2,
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
          : "Could not reach the backend server.",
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
    <div className="mx-auto flex h-full max-w-3xl flex-col">
      {turns.length > 0 ? (
        <div className="flex items-center justify-between pb-3">
          <span className="text-xs text-muted-foreground">Local conversation</span>
          <Button variant="ghost" size="sm" onClick={handleClear} disabled={loading} className="h-7 text-xs">
            <RotateCcw className="h-3.5 w-3.5" />
            New Chat
          </Button>
        </div>
      ) : null}

      <div className="flex-1 overflow-y-auto space-y-4 pr-1">
        {turns.length === 0 ? (
          <div className="flex h-full flex-col items-center justify-center py-10 text-center">
            <div className="mb-4 flex h-12 w-12 items-center justify-center rounded-2xl border border-primary/40 bg-primary/15 text-indigo-300">
              <Sparkles className="h-6 w-6" />
            </div>
            <h1 className="text-lg font-semibold tracking-tight">
              How can I help you code today?
            </h1>
            <p className="mt-1.5 max-w-md text-xs leading-relaxed text-muted-foreground">
              Ask any programming question, build functions, or troubleshoot errors — everything runs privately on your Mac.
            </p>
            <div className="mt-6 grid w-full gap-2.5 sm:grid-cols-2">
              {QUICK_PROMPTS.map((q) => (
                <button
                  key={q}
                  type="button"
                  onClick={() => void handleSend(q)}
                  className="rounded-xl border border-border bg-card/80 p-3.5 text-left text-xs leading-relaxed text-foreground/90 transition hover:border-primary/60 hover:bg-accent cursor-pointer"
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
              className={`flex gap-3 rounded-xl border p-4 ${
                turn.role === "user"
                  ? "border-border/70 bg-secondary/40"
                  : "border-border bg-card/90"
              }`}
            >
              <div
                className={`mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border ${
                  turn.role === "user"
                    ? "border-border bg-background text-muted-foreground"
                    : "border-primary/40 bg-primary/15 text-indigo-300"
                }`}
              >
                {turn.role === "user" ? <User className="h-4 w-4" /> : <Bot className="h-4 w-4" />}
              </div>
              <div className="min-w-0 flex-1 space-y-2">
                <div className="text-[11px] font-medium text-muted-foreground">
                  {turn.role === "user" ? "You" : "AI Engineer"}
                </div>
                {turn.role === "user" ? (
                  <p className="whitespace-pre-wrap text-sm leading-relaxed">{turn.content}</p>
                ) : (
                  <MarkdownRenderer content={turn.content} />
                )}
                {turn.metrics ? <MetricsBar metrics={turn.metrics} model={turn.model} /> : null}
              </div>
            </div>
          ))
        )}

        {loading ? (
          <div className="flex items-center gap-2.5 rounded-xl border border-border bg-card p-3.5 text-xs text-muted-foreground">
            <Loader2 className="h-4 w-4 animate-spin text-indigo-400" />
            <span>Thinking...</span>
          </div>
        ) : null}

        <ErrorBanner message={error} />
        <div ref={scrollEndRef} />
      </div>

      <div className="pt-3">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void handleSend();
          }}
          className="flex gap-2 rounded-xl border border-border bg-card p-2 shadow-sm"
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
            placeholder="Ask anything about coding... (Enter to send, Shift+Enter for new line)"
            className="min-h-[48px] border-0 bg-transparent px-2 py-1.5 font-sans focus-visible:ring-0"
          />
          <Button type="submit" disabled={loading || !input.trim()} className="self-end h-10 px-4">
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
            Send
          </Button>
        </form>
      </div>
    </div>
  );
}
