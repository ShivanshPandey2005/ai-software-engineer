"use client";

import {
  BookOpen,
  Code2,
  FolderGit2,
  MessageSquareCode,
  RefreshCw,
  Sparkles,
} from "lucide-react";

import { Button } from "@/components/ui/button";
import { Select } from "@/components/ui/select";
import { cn } from "@/lib/utils";
import type { HealthResponse, RagStatusResponse } from "@/types/api";

export type TopTab = "chat" | "studio" | "codebase" | "projects";

interface StatusBarProps {
  activeTab: TopTab;
  onTabChange: (tab: TopTab) => void;
  health: HealthResponse | null;
  healthError: string | null;
  ragStatus: RagStatusResponse | null;
  selectedModel: string;
  onModelChange: (model: string) => void;
  isChecking: boolean;
  onRefresh: () => void;
}

export function StatusBar({
  activeTab,
  onTabChange,
  health,
  healthError,
  ragStatus,
  selectedModel,
  onModelChange,
  isChecking,
  onRefresh,
}: StatusBarProps) {
  const modelReady = Boolean(health?.ollama_reachable && health?.model_available);
  const installedModels = health?.installed_models ?? [];
  const activeModel = selectedModel || health?.configured_model || "";
  const repoCount = ragStatus?.indexed_repos.length ?? 0;

  const tabs: {
    id: TopTab;
    label: string;
    icon: React.ComponentType<{ className?: string }>;
    count?: number;
  }[] = [
    { id: "chat", label: "Chat", icon: MessageSquareCode },
    { id: "studio", label: "Code Tools", icon: Code2 },
    { id: "codebase", label: "Ask Codebase", icon: BookOpen },
    { id: "projects", label: "Projects", icon: FolderGit2, count: repoCount },
  ];

  return (
    <header className="shrink-0 border-b border-border bg-[#0e121b]/95 backdrop-blur-xs">
      <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-2.5 sm:px-6">
        {/* Brand */}
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-primary/40 bg-primary/15 text-indigo-300">
            <Sparkles className="h-4 w-4" />
          </div>
          <span className="text-sm font-semibold tracking-tight text-foreground">
            AI Engineer
          </span>
        </div>

        {/* Simple Navigation Tabs */}
        <nav
          className="order-3 flex w-full items-center gap-1 overflow-x-auto rounded-lg border border-border bg-background/70 p-1 sm:order-2 sm:w-auto"
          aria-label="Main navigation"
        >
          {tabs.map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => onTabChange(tab.id)}
                className={cn(
                  "inline-flex shrink-0 items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition cursor-pointer",
                  isActive
                    ? "bg-primary text-primary-foreground shadow-xs"
                    : "text-muted-foreground hover:bg-muted/60 hover:text-foreground",
                )}
              >
                <Icon className="h-3.5 w-3.5" />
                <span>{tab.label}</span>
                {tab.count && tab.count > 0 ? (
                  <span
                    className={cn(
                      "rounded-full px-1.5 py-0.2 text-[10px]",
                      isActive
                        ? "bg-white/20 text-white"
                        : "bg-muted text-foreground/80",
                    )}
                  >
                    {tab.count}
                  </span>
                ) : null}
              </button>
            );
          })}
        </nav>

        {/* Compact Model & Online Status */}
        <div className="order-2 flex items-center gap-2 sm:order-3">
          {installedModels.length > 1 ? (
            <Select
              value={activeModel}
              onChange={(e) => onModelChange(e.target.value)}
              className="h-8 max-w-[210px] text-xs"
              aria-label="AI Model"
              title="Switch AI model"
            >
              {installedModels.map((m) => (
                <option key={m} value={m}>
                  {m.startsWith("qwen2.5-coder:3b")
                    ? "Smart (3B)"
                    : m.startsWith("qwen2.5-coder-1.5b")
                      ? "Fast (1.5B)"
                      : m}
                </option>
              ))}
            </Select>
          ) : null}

          <Button
            variant="outline"
            size="sm"
            onClick={onRefresh}
            disabled={isChecking}
            title={
              healthError
                ? `Backend offline: ${healthError}`
                : modelReady
                  ? `Ready (${activeModel})`
                  : health?.detail || "Checking status"
            }
            className="h-8 gap-1.5 px-2.5 text-xs"
          >
            <span
              className={cn(
                "h-2 w-2 rounded-full",
                healthError
                  ? "bg-rose-400"
                  : modelReady
                    ? "bg-emerald-400"
                    : "bg-amber-400",
              )}
            />
            <span className="hidden md:inline">
              {healthError ? "Offline" : modelReady ? "Ready" : "Check Model"}
            </span>
            <RefreshCw className={cn("h-3 w-3 text-muted-foreground", isChecking && "animate-spin")} />
          </Button>
        </div>
      </div>
    </header>
  );
}
