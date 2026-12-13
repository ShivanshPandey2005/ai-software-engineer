"use client";

import { useEffect, useRef, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  FolderGit2,
  Loader2,
  RefreshCw,
  Trash2,
} from "lucide-react";

import { ErrorBanner } from "@/components/metrics-badges";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { ApiClientError, apiClient } from "@/lib/api";
import { formatLatency } from "@/lib/utils";
import type { RagIngestJobResponse, RagIngestResponse, RagStatusResponse } from "@/types/api";

interface RepoManagerProps {
  ragStatus: RagStatusResponse | null;
  onStatusChanged: () => Promise<void>;
  onAskRepo: () => void;
}

const PRESET_PATHS = [
  { label: "backend/app", value: "backend/app" },
  { label: "frontend/src", value: "frontend/src" },
  { label: "full repo (.)", value: "." },
];

export function RepoManager({ ragStatus, onStatusChanged, onAskRepo }: RepoManagerProps) {
  const [repoPath, setRepoPath] = useState("backend/app");
  const [repoId, setRepoId] = useState("");
  const [chunkSize, setChunkSize] = useState("1000");
  const [chunkOverlap, setChunkOverlap] = useState("150");
  const [replaceExisting, setReplaceExisting] = useState(true);
  const [showAdvanced, setShowAdvanced] = useState(false);

  const [ingesting, setIngesting] = useState(false);
  const [ingestJob, setIngestJob] = useState<RagIngestJobResponse | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [ingestResult, setIngestResult] = useState<RagIngestResponse | null>(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const handleIngest = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!repoPath.trim() || ingesting) return;
    setError(null);
    setIngesting(true);
    setIngestJob(null);
    try {
      let currentJob = await apiClient.startIngestJob({
        repo_path: repoPath.trim(),
        repo_id: repoId.trim() || undefined,
        chunk_size: Number(chunkSize) || 1000,
        chunk_overlap: Number(chunkOverlap) || 150,
        replace_existing: replaceExisting,
      });
      if (!mountedRef.current) return;
      setIngestJob(currentJob);

      while (currentJob.status === "queued" || currentJob.status === "running") {
        await new Promise((resolve) => window.setTimeout(resolve, 2000));
        if (!mountedRef.current) return;
        currentJob = await apiClient.getIngestJob(currentJob.job_id);
        if (!mountedRef.current) return;
        setIngestJob(currentJob);
      }

      if (currentJob.status === "failed") {
        setError(currentJob.error || "Could not index this folder.");
      } else if (currentJob.result) {
        setIngestResult(currentJob.result);
        await onStatusChanged();
      }
    } catch (err) {
      if (!mountedRef.current) return;
      setError(
        err instanceof ApiClientError
          ? `${err.message} (${err.code})`
          : "Could not index this folder.",
      );
    } finally {
      if (mountedRef.current) {
        setIngesting(false);
        setIngestJob(null);
      }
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
          : "Failed to remove project.",
      );
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div className="space-y-4">
      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <FolderGit2 className="h-4 w-4 text-indigo-400" />
              Add a Project Folder
            </CardTitle>
            <CardDescription>
              Reads local source files safely and skips `.env`, keys, `node_modules`, and `.venv`.
            </CardDescription>
          </CardHeader>
          <CardContent>
            <form onSubmit={(e) => void handleIngest(e)} className="space-y-3">
              <div className="space-y-1.5">
                <label className="text-xs font-medium text-muted-foreground">Folder Path</label>
                <Input
                  value={repoPath}
                  onChange={(e) => setRepoPath(e.target.value)}
                  placeholder="backend/app or /Users/you/projects/my-app"
                />
                <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                  {PRESET_PATHS.map((preset) => (
                    <button
                      key={preset.value}
                      type="button"
                      onClick={() => setRepoPath(preset.value)}
                      className="rounded-md border border-border/80 bg-background/60 px-2 py-0.5 text-[11px] text-muted-foreground transition hover:border-indigo-400/50 hover:text-foreground cursor-pointer"
                    >
                      {preset.label}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <button
                  type="button"
                  onClick={() => setShowAdvanced((v) => !v)}
                  className="inline-flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground cursor-pointer"
                >
                  {showAdvanced ? (
                    <ChevronDown className="h-3.5 w-3.5" />
                  ) : (
                    <ChevronRight className="h-3.5 w-3.5" />
                  )}
                  Advanced settings
                </button>

                {showAdvanced ? (
                  <div className="mt-2 space-y-2.5 rounded-lg border border-border/80 bg-background/50 p-3">
                    <div className="grid gap-2 sm:grid-cols-3">
                      <div className="space-y-1">
                        <label className="text-xs text-muted-foreground">Project Name</label>
                        <Input
                          value={repoId}
                          onChange={(e) => setRepoId(e.target.value)}
                          placeholder="auto"
                        />
                      </div>
                      <div className="space-y-1">
                        <label className="text-xs text-muted-foreground">Chunk Size</label>
                        <Input
                          type="number"
                          min={200}
                          max={4000}
                          value={chunkSize}
                          onChange={(e) => setChunkSize(e.target.value)}
                        />
                      </div>
                      <div className="space-y-1">
                        <label className="text-xs text-muted-foreground">Overlap</label>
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
                      Refresh existing project before indexing
                    </label>
                  </div>
                ) : null}
              </div>

              <ErrorBanner message={error} />

              <Button type="submit" disabled={ingesting || !repoPath.trim()} className="w-full">
                {ingesting ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    {ingestJob && ingestJob.total_chunks > 0
                      ? `Indexing ${ingestJob.chunks_processed}/${ingestJob.total_chunks} sections...`
                      : "Scanning & indexing files..."}
                  </>
                ) : (
                  <>
                    <RefreshCw className="h-4 w-4" />
                    Index Project
                  </>
                )}
              </Button>
            </form>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle>Your Projects</CardTitle>
            <CardDescription>
              {ragStatus
                ? `${ragStatus.indexed_repos.length} project${
                    ragStatus.indexed_repos.length === 1 ? "" : "s"
                  } · ${ragStatus.points_count} indexed code sections`
                : "Connecting to backend..."}
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3 text-xs">
            {ragStatus ? (
              ragStatus.indexed_repos.length === 0 ? (
                <p className="text-muted-foreground">
                  No projects added yet. Enter a folder path on the left to index it.
                </p>
              ) : (
                <div className="space-y-2">
                  {ragStatus.indexed_repos.map((id) => (
                    <div
                      key={id}
                      className="flex items-center justify-between rounded-lg border border-border bg-background/60 px-3 py-2.5"
                    >
                      <span className="font-mono font-medium text-foreground">{id}</span>
                      <div className="flex items-center gap-1.5">
                        <Button size="sm" variant="secondary" onClick={onAskRepo}>
                          Ask AI
                        </Button>
                        <Button
                          size="sm"
                          variant="ghost"
                          className="text-rose-400 hover:bg-rose-500/10 hover:text-rose-300"
                          onClick={() => void handleDelete(id)}
                          disabled={deletingId === id}
                          aria-label={`Remove ${id}`}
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
              )
            ) : (
              <p className="text-muted-foreground">Waiting for backend...</p>
            )}
          </CardContent>
        </Card>
      </div>

      {ingestResult ? (
        <Card>
          <CardContent className="flex flex-wrap items-center justify-between gap-2 p-4 text-xs">
            <span>
              Indexed <strong>{ingestResult.files_indexed}</strong> files ({ingestResult.chunks_created}{" "}
              code sections) for <code>{ingestResult.repo_id}</code>.
            </span>
            <Badge variant="success">{formatLatency(ingestResult.duration_ms)}</Badge>
          </CardContent>
        </Card>
      ) : null}
    </div>
  );
}
