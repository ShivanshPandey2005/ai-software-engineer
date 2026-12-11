"use client";

import { useState } from "react";
import { Loader2, Search } from "lucide-react";

import { CitationList, type StudioTransferTarget } from "@/components/citation-list";
import { ErrorBanner } from "@/components/metrics-badges";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import { ApiClientError, apiClient } from "@/lib/api";
import { formatLatency, SUPPORTED_LANGUAGES } from "@/lib/utils";
import type { RagSearchResponse, RagStatusResponse } from "@/types/api";

interface RagSearchPanelProps {
  ragStatus: RagStatusResponse | null;
  onSendToStudio: (target: StudioTransferTarget, code: string, language: string) => void;
}

export function RagSearchPanel({ ragStatus, onSendToStudio }: RagSearchPanelProps) {
  const [query, setQuery] = useState("");
  const [repoId, setRepoId] = useState("");
  const [language, setLanguage] = useState("");
  const [topK, setTopK] = useState("5");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<RagSearchResponse | null>(null);

  const repos = ragStatus?.indexed_repos ?? [];

  const handleSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim() || loading) return;
    setError(null);
    setLoading(true);
    try {
      const res = await apiClient.searchCode({
        query: query.trim(),
        top_k: Number(topK),
        repo_id: repoId || undefined,
        language: language || undefined,
      });
      setResult(res);
    } catch (err) {
      setError(
        err instanceof ApiClientError
          ? `${err.message} (${err.code})`
          : "Semantic code search failed.",
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="flex h-full flex-col overflow-y-auto p-4 space-y-4">
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <Search className="h-4 w-4 text-cyan-400" />
            Semantic Code Search (Local Qdrant + FastEmbed)
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          <form onSubmit={(e) => void handleSearch(e)} className="flex flex-col gap-2 sm:flex-row">
            <Input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search functions, auth guards, FastAPI routes, SQL schemas..."
              className="flex-1"
            />
            <Select value={repoId} onChange={(e) => setRepoId(e.target.value)}>
              <option value="">All Repos</option>
              {repos.map((id) => (
                <option key={id} value={id}>
                  {id}
                </option>
              ))}
            </Select>
            <Select value={language} onChange={(e) => setLanguage(e.target.value)}>
              <option value="">All Languages</option>
              {SUPPORTED_LANGUAGES.map((l) => (
                <option key={l.value} value={l.value}>
                  {l.label}
                </option>
              ))}
            </Select>
            <Select value={topK} onChange={(e) => setTopK(e.target.value)}>
              <option value="5">Top 5</option>
              <option value="10">Top 10</option>
              <option value="15">Top 15</option>
            </Select>
            <Button type="submit" disabled={loading || !query.trim()}>
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Search className="h-4 w-4" />}
              Search
            </Button>
          </form>
          <ErrorBanner message={error} />
        </CardContent>
      </Card>

      {result ? (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
            <Badge variant="success">{result.total_results} matches</Badge>
            <Badge variant="outline" className="font-mono">
              {formatLatency(result.latency_ms)}
            </Badge>
            <Badge variant="outline" className="font-mono">
              {result.embedding_model} ({result.embedding_dim}-dim)
            </Badge>
          </div>
          {result.results.length > 0 ? (
            <CitationList citations={result.results} onSendToStudio={onSendToStudio} defaultExpanded />
          ) : (
            <Card>
              <CardContent className="p-4 text-xs text-muted-foreground">
                No matching chunks found in collection `{result.collection_name}`.
              </CardContent>
            </Card>
          )}
        </div>
      ) : null}
    </div>
  );
}
