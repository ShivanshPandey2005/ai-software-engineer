"use client";

import * as React from "react";
import {
  BookOpen,
  Code2,
  Database,
  FolderGit2,
  MessageSquareCode,
  SearchCode,
  ShieldCheck,
  Sparkles,
  X,
} from "lucide-react";
import { ChatWorkspace } from "@/components/chat-workspace";
import type { StudioTransferTarget } from "@/components/citation-list";
import {
  CodingStudio,
  type StudioTab,
} from "@/components/coding-studio";
import { RagAskPanel } from "@/components/rag-ask-panel";
import { RagSearchPanel } from "@/components/rag-search-panel";
import { RepoManager } from "@/components/repo-manager";
import { StatusBar } from "@/components/status-bar";
import { API_BASE_URL, ApiClientError, apiClient } from "@/lib/api";
import { cn, SUPPORTED_LANGUAGES } from "@/lib/utils";
import type { HealthResponse, RagStatusResponse } from "@/types/api";

type WorkspaceView = "chat" | "studio" | "rag-ask" | "rag-search" | "repos";

interface NavItem {
  id: WorkspaceView;
  label: string;
  description: string;
  icon: React.ComponentType<{ className?: string }>;
  badge?: string;
}

const NAV_ITEMS: NavItem[] = [
  {
    id: "chat",
    label: "AI Chat",
    description: "Multi-turn local coding assistant",
    icon: MessageSquareCode,
  },
  {
    id: "studio",
    label: "Coding Studio",
    description: "Generate, Debug, Explain & Tests",
    icon: Code2,
  },
  {
    id: "rag-ask",
    label: "Ask Repository",
    description: "RAG Q&A with code citations",
    icon: BookOpen,
  },
  {
    id: "rag-search",
    label: "Semantic Search",
    description: "Find chunks across indexed repos",
    icon: SearchCode,
  },
  {
    id: "repos",
    label: "Repositories",
    description: "Ingest & manage Qdrant indexes",
    icon: FolderGit2,
  },
];

export function WorkspaceShell() {
  const [activeView, setActiveView] = React.useState<WorkspaceView>("chat");
  const [mobileMenuOpen, setMobileMenuOpen] = React.useState(false);

  const [health, setHealth] = React.useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = React.useState<string | null>(null);
  const [ragStatus, setRagStatus] = React.useState<RagStatusResponse | null>(null);
  const [isChecking, setIsChecking] = React.useState(false);

  const [studioTab, setStudioTab] = React.useState<StudioTab>("generate");
  const [studioLanguage, setStudioLanguage] = React.useState("python");
  const [studioCode, setStudioCode] = React.useState(
    "def add(a: int, b: int) -> int:\n    return a - b\n",
  );
  const [selectedModel, setSelectedModel] = React.useState<string>("");

  const loadSystemStatus = React.useCallback(async () => {
    setIsChecking(true);
    try {
      const [healthRes, ragRes] = await Promise.allSettled([
        apiClient.getHealth(),
        apiClient.getRagStatus(),
      ]);

      if (healthRes.status === "fulfilled") {
        setHealth(healthRes.value);
        setHealthError(null);
      } else {
        const err = healthRes.reason;
        setHealth(null);
        setHealthError(
          err instanceof ApiClientError || err instanceof Error
            ? err.message
            : "Backend unavailable",
        );
      }

      if (ragRes.status === "fulfilled") {
        setRagStatus(ragRes.value);
      } else {
        setRagStatus(null);
      }
    } finally {
      setIsChecking(false);
    }
  }, []);

  React.useEffect(() => {
    let active = true;

    async function initialFetch() {
      const [healthRes, ragRes] = await Promise.allSettled([
        apiClient.getHealth(),
        apiClient.getRagStatus(),
      ]);
      if (!active) return;

      if (healthRes.status === "fulfilled") {
        setHealth(healthRes.value);
        setHealthError(null);
      } else {
        const err = healthRes.reason;
        setHealth(null);
        setHealthError(
          err instanceof ApiClientError || err instanceof Error
            ? err.message
            : "Backend unavailable",
        );
      }

      if (ragRes.status === "fulfilled") {
        setRagStatus(ragRes.value);
      }
    }

    void initialFetch();
    const interval = window.setInterval(() => {
      void initialFetch();
    }, 30000);

    return () => {
      active = false;
      window.clearInterval(interval);
    };
  }, []);

  const handleSendToStudio = React.useCallback(
    (target: StudioTransferTarget, code: string, language: string) => {
      const known = SUPPORTED_LANGUAGES.some((l) => l.value === language);
      setStudioTab(target);
      setStudioCode(code);
      setStudioLanguage(known ? language : "generic");
      setActiveView("studio");
      setMobileMenuOpen(false);
    },
    [],
  );

  const handleSelectView = (view: WorkspaceView) => {
    setActiveView(view);
    setMobileMenuOpen(false);
  };

  const indexedCount = ragStatus?.indexed_repos.length ?? 0;

  return (
    <div className="flex h-screen w-full overflow-hidden bg-background text-foreground">
      {/* Mobile backdrop */}
      {mobileMenuOpen ? (
        <div
          className="fixed inset-0 z-40 bg-black/60 backdrop-blur-xs lg:hidden"
          onClick={() => setMobileMenuOpen(false)}
          aria-hidden="true"
        />
      ) : null}

      {/* Left Sidebar */}
      <aside
        className={cn(
          "fixed inset-y-0 left-0 z-50 flex w-72 flex-col border-r border-border bg-card transition-transform duration-200 lg:static lg:translate-x-0",
          mobileMenuOpen ? "translate-x-0" : "-translate-x-full",
        )}
      >
        <div className="flex h-14 items-center justify-between border-b border-border px-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-primary/15 text-primary ring-1 ring-primary/30">
              <Sparkles className="h-4 w-4" />
            </div>
            <div>
              <div className="text-sm font-semibold tracking-tight text-foreground">
                AI Software Engineer
              </div>
              <div className="text-[11px] font-mono text-muted-foreground">
                {selectedModel || health?.configured_model || "qwen2.5-coder:3b"}
              </div>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setMobileMenuOpen(false)}
            className="rounded-md p-1.5 text-muted-foreground hover:bg-muted lg:hidden"
            aria-label="Close navigation menu"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <nav className="flex-1 space-y-1 overflow-y-auto p-3" aria-label="Workspace tools">
          <div className="px-2.5 pb-1.5 pt-1 text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
            Workbench
          </div>
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeView === item.id;
            const dynamicBadge =
              item.id === "repos" && indexedCount > 0
                ? String(indexedCount)
                : item.badge;

            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleSelectView(item.id)}
                className={cn(
                  "flex w-full items-start gap-3 rounded-lg px-3 py-2.5 text-left transition-colors",
                  isActive
                    ? "bg-primary/15 text-foreground ring-1 ring-primary/35"
                    : "text-muted-foreground hover:bg-muted/70 hover:text-foreground",
                )}
              >
                <Icon
                  className={cn(
                    "mt-0.5 h-4 w-4 shrink-0",
                    isActive ? "text-primary" : "text-muted-foreground",
                  )}
                />
                <div className="min-w-0 flex-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-medium">{item.label}</span>
                    {dynamicBadge ? (
                      <span className="rounded-full bg-muted px-1.5 py-0.5 text-[10px] font-mono text-foreground">
                        {dynamicBadge}
                      </span>
                    ) : null}
                  </div>
                  <p className="truncate text-xs text-muted-foreground">
                    {item.description}
                  </p>
                </div>
              </button>
            );
          })}
        </nav>

        <div className="space-y-2.5 border-t border-border p-3.5 text-xs">
          <div className="rounded-lg border border-border/80 bg-background/60 p-2.5">
            <div className="flex items-center gap-1.5 font-medium text-foreground">
              <Database className="h-3.5 w-3.5 text-primary" />
              <span>RAG Vector Store</span>
            </div>
            <div className="mt-1 text-muted-foreground">
              {ragStatus ? (
                <span>
                  {ragStatus.indexed_repos.length} repo
                  {ragStatus.indexed_repos.length === 1 ? "" : "s"} ·{" "}
                  {ragStatus.points_count} chunks
                </span>
              ) : (
                <span>Awaiting backend telemetry</span>
              )}
            </div>
          </div>

          <div className="flex items-start gap-2 px-1 text-[11px] text-muted-foreground">
            <ShieldCheck className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-400" />
            <div className="min-w-0">
              <div className="font-medium text-foreground">100% Local Stack</div>
              <div className="truncate font-mono">{API_BASE_URL}</div>
            </div>
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        <StatusBar
          health={health}
          healthError={healthError}
          ragStatus={ragStatus}
          selectedModel={selectedModel}
          onModelChange={setSelectedModel}
          isChecking={isChecking}
          onRefresh={() => void loadSystemStatus()}
          onOpenMobileMenu={() => setMobileMenuOpen(true)}
        />

        <main className="min-h-0 flex-1 overflow-y-auto p-4 sm:p-6">
          <div className="mx-auto h-full max-w-6xl">
            <div className={activeView === "chat" ? "h-full" : "hidden"}>
              <ChatWorkspace selectedModel={selectedModel || health?.configured_model} />
            </div>

            <div className={activeView === "studio" ? "block" : "hidden"}>
              <CodingStudio
                tab={studioTab}
                onTabChange={setStudioTab}
                language={studioLanguage}
                onLanguageChange={setStudioLanguage}
                codeInput={studioCode}
                onCodeInputChange={setStudioCode}
                selectedModel={selectedModel}
              />
            </div>

            <div className={activeView === "rag-ask" ? "block" : "hidden"}>
              <RagAskPanel
                ragStatus={ragStatus}
                selectedModel={selectedModel}
                onSendToStudio={handleSendToStudio}
                onOpenRepoManager={() => handleSelectView("repos")}
              />
            </div>

            <div className={activeView === "rag-search" ? "block" : "hidden"}>
              <RagSearchPanel
                ragStatus={ragStatus}
                onSendToStudio={handleSendToStudio}
              />
            </div>

            <div className={activeView === "repos" ? "block" : "hidden"}>
              <RepoManager
                ragStatus={ragStatus}
                onStatusChanged={loadSystemStatus}
                onAskRepo={() => handleSelectView("rag-ask")}
              />
            </div>
          </div>
        </main>
      </div>
    </div>
  );
}
