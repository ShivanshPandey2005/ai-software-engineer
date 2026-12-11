"use client";

import { useState } from "react";
import { FileSearch2, FolderPlus, Loader2, SlidersHorizontal, Sparkles } from "lucide-react";

import { CitationList, type StudioTransferTarget } from "@/components/citation-list";
import { MarkdownRenderer } from "@/components/markdown-renderer";
import { ErrorBanner, MetricsBar } from "@/components/metrics-badges";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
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
  "Where is Ollama health checked?",
  "How are secrets and .env files skipped during indexing?",
  "How do API error responses work?",
];

export function RagAskPanel({
  ragStatus,
  selectedModel,
  onSendToStudio,
  onOpenRepoManager,
}: RagAskPanelProps) {
  const [question, setQuestion] = useState("");
  const [repoId, setRepoId] = useState<string>("");
  const [language, setLanguage] = useState<string>("");
  const [topK, setTopK] = useState<string>("5");
  const [showFilters, setShowFilters] = useState(false);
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
          : "Could not answer from codebase.",
      );
    } finally {
      setLoading(false);
    }
  };

  if (repos.length === 0) {
    return (
      <Card>
        <CardContent className="flex flex-col items-center justify-center py-12 text-center">
          <FolderPlus className="mb-3 h-8 w-8 text-indigo-400" />
          <h2 className="text-base font-semibold">No project added yet</h2>
          <p className="mt-1 max-w-md text-xs text-muted-foreground">
            Add a local project folder first so the AI can read your files and answer questions with exact line citations.
          </p>
          <Button className="mt-4" onClick={onOpenRepoManager}>
            Add Project Folder
          </Button>
        </CardContent>
      </Card>
    );
  }

  return (
    <div className="space-y-4">
      <Card>
        <CardContent className="space-y-3 p-4">
          <div className="flex flex-col gap-2 sm:flex-row">
            <Textarea
              rows={2}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  void handleAsk();
                }
              }}
              placeholder="Ask anything about your indexed codebase (e.g. Where is login checked?)"
              className="flex-1 font-sans text-sm"
            />
            <Button
              onClick={() => void handleAsk()}
              disabled={loading || !question.trim()}
              className="sm:self-end h-[54px] px-5"
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
              Ask
            </Button>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2">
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

            <button
              type="button"
              onClick={() => setShowFilters((v) => !v)}
              className="inline-flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground cursor-pointer"
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              Filters
            </button>
          </div>

          {showFilters ? (
            <div className="grid gap-2 border-t border-border/70 pt-3 sm:grid-cols-3">
              <Select value={repoId} onChange={(e) => setRepoId(e.target.value)} aria-label="Project Filter">
                <option value="">All Projects ({repos.length})</option>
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
              <Select value={topK} onChange={(e) => setTopK(e.target.value)} aria-label="Search Depth">
                <option value="3">Quick (3 snippets)</option>
                <option value="5">Standard (5 snippets)</option>
                <option value="8">Deep (8 snippets)</option>
              </Select>
            </div>
          ) : null}

          <ErrorBanner message={error} />
        </CardContent>
      </Card>

      {result ? (
        <div className="grid gap-4 lg:grid-cols-5">
          <Card className="lg:col-span-3">
            <CardContent className="space-y-3 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-sm font-semibold">Answer</span>
                <Badge variant={result.grounded ? "success" : "warning"}>
                  {result.grounded ? "From Your Files" : "No Matching Code"}
                </Badge>
              </div>
              <MarkdownRenderer content={result.answer} />
              <MetricsBar
                metrics={result.metrics}
                model={result.model}
                retrievalMs={result.retrieval_latency_ms}
              />
            </CardContent>
          </Card>

          <Card className="lg:col-span-2">
            <CardContent className="space-y-3 p-4">
              <div className="flex items-center gap-2 text-sm font-semibold">
                <FileSearch2 className="h-4 w-4 text-cyan-400" />
                Sources ({result.sources.length})
              </div>
              {result.sources.length > 0 ? (
                <CitationList citations={result.sources} onSendToStudio={onSendToStudio} />
              ) : (
                <p className="text-xs text-muted-foreground">No matching code sections found.</p>
              )}
            </CardContent>
          </Card>
        </div>
      ) : null}
    </div>
  );
}
