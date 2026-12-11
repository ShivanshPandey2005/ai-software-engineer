"use client";

import { Database, Menu, RefreshCw, TerminalSquare } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Select } from "@/components/ui/select";
import type { HealthResponse, RagStatusResponse } from "@/types/api";

interface StatusBarProps {
  health: HealthResponse | null;
  healthError: string | null;
  ragStatus: RagStatusResponse | null;
  selectedModel: string;
  onModelChange: (model: string) => void;
  isChecking: boolean;
  onRefresh: () => void;
  onOpenMobileMenu: () => void;
}

export function StatusBar({
  health,
  healthError,
  ragStatus,
  selectedModel,
  onModelChange,
  isChecking,
  onRefresh,
  onOpenMobileMenu,
}: StatusBarProps) {
  const modelReady = Boolean(health?.ollama_reachable && health?.model_available);
  const installedModels = health?.installed_models ?? [];
  const activeModel = selectedModel || health?.configured_model || "";

  return (
    <header className="flex h-13 shrink-0 items-center justify-between border-b border-border bg-[#0e121b] px-4">
      <div className="flex items-center gap-2.5">
        <Button
          variant="ghost"
          size="icon"
          className="lg:hidden"
          onClick={onOpenMobileMenu}
          aria-label="Open navigation"
        >
          <Menu className="h-4 w-4" />
        </Button>
        <div className="flex h-7 w-7 items-center justify-center rounded-md bg-primary/20 text-indigo-300 border border-primary/40">
          <TerminalSquare className="h-4 w-4" />
        </div>
        <div className="flex flex-col">
          <span className="text-sm font-semibold leading-none tracking-tight">
            Custom AI Software Engineer
          </span>
          <span className="mt-0.5 text-[11px] text-muted-foreground">
            Local Qwen2.5-Coder · Embedded Qdrant RAG
          </span>
        </div>
      </div>

      <div className="flex items-center gap-2">
        {installedModels.length > 1 ? (
          <Select
            value={activeModel}
            onChange={(e) => onModelChange(e.target.value)}
            className="hidden h-7 max-w-[190px] font-mono text-[11px] sm:inline-flex"
            aria-label="Active Ollama Model"
          >
            {installedModels.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </Select>
        ) : null}

        {healthError ? (
          <Badge variant="destructive" title={healthError}>
            Backend Offline
          </Badge>
        ) : modelReady ? (
          <Badge variant="success" title={`Ollama: ${health?.ollama_base_url}`}>
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
            <span className="hidden sm:inline">{health?.configured_model}</span>
            <span className="sm:hidden">Ollama Ready</span>
          </Badge>
        ) : (
          <Badge variant="warning" title={health?.detail || "Ollama model not available"}>
            <span className="h-1.5 w-1.5 rounded-full bg-amber-400" />
            {health?.ollama_reachable ? "Model Missing" : "Ollama Offline"}
          </Badge>
        )}

        <Badge variant="outline" className="hidden sm:inline-flex font-mono text-[11px]">
          <Database className="h-3 w-3 text-cyan-400" />
          {ragStatus?.collection_exists
            ? `${ragStatus.points_count} chunks · ${ragStatus.indexed_repos.length} repo${
                ragStatus.indexed_repos.length === 1 ? "" : "s"
              }`
            : "RAG Empty"}
        </Badge>

        <Button
          variant="ghost"
          size="icon"
          onClick={onRefresh}
          disabled={isChecking}
          title="Refresh health & RAG index status"
          aria-label="Refresh status"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${isChecking ? "animate-spin" : ""}`} />
        </Button>
      </div>
    </header>
  );
}
