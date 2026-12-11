"use client";

import { useState } from "react";
import { FileSearch2, Loader2, MessageSquareCode, Sparkles } from "lucide-react";

import { CitationList, type StudioTransferTarget } from "@/components/citation-list";
import { MarkdownRenderer } from "@/components/markdown-renderer";
import { ErrorBanner, MetricsBar } from "@/components/metrics-badges";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Select } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { ApiClientError, apiClient } from "@/lib/api";
import { SUPPORTED_LANGUAGES } from "@/lib/utils";
import type { RagAskResponse, RagStatusResponse } from "@/types/api";

interface RagAskPanelProps {
  ragStatus: RagStatusResponse | null;
  selectedModel?: string;
  onSendToStudio: (target: StudioTransferTarget, code: string, language: string) => void;
  onOpenRepoManager: () => void;
}

const SAMPLE_QUESTIONS = [
  "Where is Ollama connectivity and model availability checked?",
  "How does repository ingestion block secrets and binary files?",
  "How does Python AST chunking preserve function and class line numbers?",
  "How are FastAPI exceptions converted into structured JSON errors?",
];

export function RagAskPanel({ ragStatus, selectedModel, onSendToStudio, onOpenRepoManager }: RagAskPanelProps) {
  const [question, setQuestion] = useState("");
  const [repoId, setRepoId] = useState<string>("");
  const [language, setLanguage] = useState<string>("");
  const [topK, setTopK] = useState<string>("5");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<RagAskResponse | null>(null);

  const repos = ragStatus?.indexed_repos ?? [];

  const handleAsk = async (overrideQuestion?: string) => {
    const q = (overrideQuestion ?? question).trim();
    if (!q || loading) return;
    if (overrideQuestion) setQuestion(overrideQuestion);
    setError(null);
    setLoading(true);
    try {
      const res = await apiClient.askRepo({
        question: q,
        top_k: Number(topK),
        repo_id: repoId || undefined,
        language: language || undefined,
        model: selectedModel || undefined,
      });
      setResult(res);
    } catch (err) {
      setError(
        err instanceof ApiClientError
          ? `${err.message} (${err.code})`
          : "Repository QA request failed.",
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="flex h-full flex-col overflow-y-auto p-4 space-y-4">
      <Card>
        <CardHeader className="pb-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <CardTitle className="flex items-center gap-2">
              <MessageSquareCode className="h-4 w-4 text-indigo-400" />
              Ask Indexed Repository (Grounded RAG)
            </CardTitle>
            {repos.length === 0 ? (
              <Button size="sm" variant="outline" onClick={onOpenRepoManager}>
                Index a Repository First
              </Button>
            ) : null}
          </div>
        </CardHeader>
        <CardContent className="space-y-3">
          <div className="grid gap-2 sm:grid-cols-3">
            <Select value={repoId} onChange={(e) => setRepoId(e.target.value)} aria-label="Repository Filter">
              <option value="">All Indexed Repos ({repos.length})</option>
              {repos.map((id) => (
                <option key={id} value={id}>
                  {id}
                </option>
              ))}
            </Select>
            <Select value={language} onChange={(e) => setLanguage(e.target.value)} aria-label="Language Filter">
              <option value="">All Languages</option>
              {SUPPORTED_LANGUAGES.map((l) => (
                <option key={l.value} value={l.value}>
                  {l.label}
                </option>
              ))}
            </Select>
            <Select value={topK} onChange={(e) => setTopK(e.target.value)} aria-label="Top K Chunks">
              <option value="3">Top 3 chunks</option>
              <option value="5">Top 5 chunks</option>
              <option value="8">Top 8 chunks</option>
            </Select>
          </div>

          <div className="flex flex-col gap-2 sm:flex-row">
            <Textarea
              rows={2}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask about architecture, functions, endpoints, or security guards in the indexed codebase..."
              className="flex-1"
            />
            <Button
              onClick={() => void handleAsk()}
              disabled={loading || !question.trim()}
              className="sm:self-end h-[58px] px-5"
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
              Ask Repo
            </Button>
          </div>

          <div className="flex flex-wrap gap-1.5">
            {SAMPLE_QUESTIONS.map((sample) => (
              <button
                key={sample}
                type="button"
                onClick={() => void handleAsk(sample)}
                className="rounded-md border border-border bg-secondary/50 px-2.5 py-1 text-[11px] text-muted-foreground hover:border-primary/50 hover:text-foreground cursor-pointer"
              >
                {sample}
              </button>
            ))}
          </div>

          <ErrorBanner message={error} />
        </CardContent>
      </Card>

      {result ? (
        <div className="grid gap-4 lg:grid-cols-5">
          <Card className="lg:col-span-3">
            <CardHeader>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <CardTitle>Grounded Answer</CardTitle>
                <Badge variant={result.grounded ? "success" : "warning"}>
                  {result.grounded ? "Grounded in Retrieved Chunks" : "No Matching Chunks"}
                </Badge>
              </div>
            </CardHeader>
            <CardContent className="space-y-4">
              <MetricsBar
                metrics={result.metrics}
                model={result.model}
                retrievalMs={result.retrieval_latency_ms}
              />
              <MarkdownRenderer content={result.answer} />
            </CardContent>
          </Card>

          <Card className="lg:col-span-2">
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <FileSearch2 className="h-4 w-4 text-cyan-400" />
                Retrieved Source Citations ({result.sources.length})
              </CardTitle>
            </CardHeader>
            <CardContent>
              {result.sources.length > 0 ? (
                <CitationList citations={result.sources} onSendToStudio={onSendToStudio} />
              ) : (
                <p className="text-xs text-muted-foreground">No source snippets retrieved.</p>
              )}
            </CardContent>
          </Card>
        </div>
      ) : null}
    </div>
  );
}
