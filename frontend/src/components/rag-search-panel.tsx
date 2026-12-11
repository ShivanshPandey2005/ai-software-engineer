"use client";

import { useState } from "react";
import { Loader2, Search, SlidersHorizontal } from "lucide-react";

import { CitationList, type StudioTransferTarget } from "@/components/citation-list";
import { ErrorBanner } from "@/components/metrics-badges";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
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
  const [showFilters, setShowFilters] = useState(false);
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
          : "Search failed.",
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-4">
      <Card>
        <CardContent className="space-y-3 p-4">
          <form onSubmit={(e) => void handleSearch(e)} className="flex flex-col gap-2 sm:flex-row">
            <Input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Find functions, API routes, database queries..."
              className="flex-1"
            />
            <Button type="button" variant="outline" onClick={() => setShowFilters((v) => !v)}>
              <SlidersHorizontal className="h-4 w-4" />
              Filters
            </Button>
            <Button type="submit" disabled={loading || !query.trim()}>
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Search className="h-4 w-4" />}
              Search
            </Button>
          </form>

          {showFilters ? (
            <div className="grid gap-2 border-t border-border/70 pt-3 sm:grid-cols-3">
              <Select value={repoId} onChange={(e) => setRepoId(e.target.value)}>
                <option value="">All Projects</option>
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
            </div>
          ) : null}

          <ErrorBanner message={error} />
        </CardContent>
      </Card>

      {result ? (
        <div className="space-y-3">
          <div className="flex items-center gap-2 text-xs text-muted-foreground">
            <Badge variant="success">{result.total_results} matches</Badge>
            <span>{formatLatency(result.latency_ms)}</span>
          </div>
          {result.results.length > 0 ? (
            <CitationList citations={result.results} onSendToStudio={onSendToStudio} defaultExpanded />
          ) : (
            <Card>
              <CardContent className="p-4 text-xs text-muted-foreground">
                No matching code found.
              </CardContent>
            </Card>
          )}
        </div>
      ) : null}
    </div>
  );
}
