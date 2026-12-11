"use client";

import { useState } from "react";
import { Database, FolderGit2, Loader2, RefreshCw, ShieldAlert, Trash2 } from "lucide-react";

import { ErrorBanner } from "@/components/metrics-badges";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { ApiClientError, apiClient } from "@/lib/api";
import { formatLatency } from "@/lib/utils";
import type { RagIngestResponse, RagStatusResponse } from "@/types/api";

interface RepoManagerProps {
  ragStatus: RagStatusResponse | null;
  onStatusChanged: () => Promise<void>;
  onAskRepo: () => void;
}

export function RepoManager({ ragStatus, onStatusChanged, onAskRepo }: RepoManagerProps) {
  const [repoPath, setRepoPath] = useState(".");
  const [repoId, setRepoId] = useState("custom_software");
  const [chunkSize, setChunkSize] = useState("1000");
  const [chunkOverlap, setChunkOverlap] = useState("150");
  const [replaceExisting, setReplaceExisting] = useState(true);
  const [ingesting, setIngesting] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [ingestResult, setIngestResult] = useState<RagIngestResponse | null>(null);

  const handleIngest = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!repoPath.trim() || ingesting) return;
    setError(null);
    setIngesting(true);
    try {
      const res = await apiClient.ingestRepo({
        repo_path: repoPath.trim(),
        repo_id: repoId.trim() || undefined,
        chunk_size: Number(chunkSize) || 1000,
        chunk_overlap: Number(chunkOverlap) || 150,
        replace_existing: replaceExisting,
      });
      setIngestResult(res);
      await onStatusChanged();
    } catch (err) {
      setError(
        err instanceof ApiClientError
          ? `${err.message} (${err.code})`
          : "Repository ingestion failed.",
      );
    } finally {
      setIngesting(false);
    }
  };

  const handleDelete = async (targetRepoId: string) => {
    if (deletingId) return;
    setError(null);
    setDeletingId(targetRepoId);
    try {
      await apiClient.deleteRepo(targetRepoId);
      await onStatusChanged();
    } catch (err) {
      setError(
        err instanceof ApiClientError
          ? `${err.message} (${err.code})`
          : "Failed to delete repository index.",
      );
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div className="flex h-full flex-col overflow-y-auto p-4 space-y-4">
      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <FolderGit2 className="h-4 w-4 text-indigo-400" />
              Index Local Repository
            </CardTitle>
            <CardDescription>
              Recursively scans source files locally via FastEmbed and skips `.git`, `node_modules`,
              `.venv`, binaries, `.env*`, and private keys.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={(e) => void handleIngest(e)} className="space-y-3">
              <div className="space-y-1">
                <label className="text-xs font-medium text-muted-foreground">Local Repository Path</label>
                <Input
                  value={repoPath}
                  onChange={(e) => setRepoPath(e.target.value)}
                  placeholder=". or /absolute/path/to/repository"
                />
              </div>
              <div className="grid gap-2 sm:grid-cols-3">
                <div className="space-y-1">
                  <label className="text-xs font-medium text-muted-foreground">Repo ID (optional)</label>
                  <Input
                    value={repoId}
                    onChange={(e) => setRepoId(e.target.value)}
                    placeholder="auto-slug"
                  />
                </div>
                <div className="space-y-1">
                  <label className="text-xs font-medium text-muted-foreground">Chunk Size (chars)</label>
                  <Input
                    type="number"
                    min={200}
                    max={4000}
                    value={chunkSize}
                    onChange={(e) => setChunkSize(e.target.value)}
                  />
                </div>
                <div className="space-y-1">
                  <label className="text-xs font-medium text-muted-foreground">Overlap (chars)</label>
                  <Input
                    type="number"
                    min={0}
                    max={1000}
                    value={chunkOverlap}
                    onChange={(e) => setChunkOverlap(e.target.value)}
                  />
                </div>
              </div>

              <label className="flex items-center gap-2 text-xs text-muted-foreground cursor-pointer">
                <input
                  type="checkbox"
                  checked={replaceExisting}
                  onChange={(e) => setReplaceExisting(e.target.checked)}
                  className="rounded border-border"
                />
                Replace existing chunks for this Repo ID cleanly before indexing
              </label>

              <ErrorBanner message={error} />

              <Button type="submit" disabled={ingesting || !repoPath.trim()} className="w-full">
                {ingesting ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Chunking, Embedding & Upserting...
                  </>
                ) : (
                  <>
                    <RefreshCw className="h-4 w-4" />
                    Ingest & Index Repository
                  </>
                )}
              </Button>
            </form>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Database className="h-4 w-4 text-cyan-400" />
              Qdrant Embedded Index Status
            </CardTitle>
            <CardDescription>
              Persistent local vector database storing code chunks and exact file/line citations.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3 text-xs">
            {ragStatus ? (
              <>
                <div className="grid grid-cols-2 gap-2 rounded-md border border-border bg-secondary/30 p-3">
                  <div>
                    <div className="text-muted-foreground">Mode / Collection</div>
                    <div className="font-mono font-medium">
                      {ragStatus.qdrant_mode} · {ragStatus.collection_name}
                    </div>
                  </div>
                  <div>
                    <div className="text-muted-foreground">Total Vectors</div>
                    <div className="font-mono font-medium text-emerald-300">
                      {ragStatus.points_count} chunks ({ragStatus.vector_dimension ?? "—"}-dim)
                    </div>
                  </div>
                  <div className="col-span-2">
                    <div className="text-muted-foreground">Embedding Model</div>
                    <div className="font-mono">{ragStatus.embedding_model}</div>
                  </div>
                  <div className="col-span-2">
                    <div className="text-muted-foreground">Storage Location</div>
                    <div className="truncate font-mono text-[11px]" title={ragStatus.storage_location}>
                      {ragStatus.storage_location}
                    </div>
                  </div>
                </div>

                <div className="space-y-2">
                  <div className="font-medium text-muted-foreground">
                    Indexed Repositories ({ragStatus.indexed_repos.length})
                  </div>
                  {ragStatus.indexed_repos.length === 0 ? (
                    <p className="text-muted-foreground">
                      No repositories indexed yet. Use the form on the left to ingest a folder.
                    </p>
                  ) : (
                    <div className="space-y-1.5">
                      {ragStatus.indexed_repos.map((id) => (
                        <div
                          key={id}
                          className="flex items-center justify-between rounded-md border border-border bg-background/60 px-3 py-2"
                        >
                          <span className="font-mono font-medium">{id}</span>
                          <div className="flex items-center gap-1.5">
                            <Button size="sm" variant="secondary" onClick={onAskRepo}>
                              Ask Repo
                            </Button>
                            <Button
                              size="sm"
                              variant="destructive"
                              onClick={() => void handleDelete(id)}
                              disabled={deletingId === id}
                            >
                              {deletingId === id ? (
                                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                              ) : (
                                <Trash2 className="h-3.5 w-3.5" />
                              )}
                            </Button>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </>
            ) : (
              <p className="text-muted-foreground">Waiting for backend `/api/v1/rag/status`...</p>
            )}
          </CardContent>
        </Card>
      </div>

      {ingestResult ? (
        <Card>
          <CardHeader>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <CardTitle>Last Ingestion Report (`{ingestResult.repo_id}`)</CardTitle>
              <Badge variant="success">{formatLatency(ingestResult.duration_ms)}</Badge>
            </div>
          </CardHeader>
          <CardContent className="space-y-3 text-xs">
            <div className="grid gap-2 sm:grid-cols-4">
              <div className="rounded border border-border p-2.5">
                <div className="text-muted-foreground">Files Indexed / Scanned</div>
                <div className="font-mono text-sm font-semibold">
                  {ingestResult.files_indexed} / {ingestResult.files_scanned}
                </div>
              </div>
              <div className="rounded border border-border p-2.5">
                <div className="text-muted-foreground">Chunks Stored</div>
                <div className="font-mono text-sm font-semibold text-emerald-300">
                  {ingestResult.chunks_created}
                </div>
              </div>
              <div className="rounded border border-border p-2.5">
                <div className="text-muted-foreground">Duplicates Skipped</div>
                <div className="font-mono text-sm font-semibold">
                  {ingestResult.duplicate_chunks_skipped}
                </div>
              </div>
              <div className="rounded border border-border p-2.5">
                <div className="text-muted-foreground">Verified Dim</div>
                <div className="font-mono text-sm font-semibold">
                  {ingestResult.embedding_dim}-dim
                </div>
              </div>
            </div>
            {Object.keys(ingestResult.skip_reasons).length > 0 ? (
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="inline-flex items-center gap-1 text-muted-foreground">
                  <ShieldAlert className="h-3.5 w-3.5 text-amber-400" /> Skip breakdown:
                </span>
                {Object.entries(ingestResult.skip_reasons).map(([reason, count]) => (
                  <Badge key={reason} variant="outline" className="font-mono">
                    {reason}: {count}
                  </Badge>
                ))}
              </div>
            ) : null}
          </CardContent>
        </Card>
      ) : null}
    </div>
  );
}
