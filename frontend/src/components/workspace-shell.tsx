"use client";

import * as React from "react";
import { ChatWorkspace } from "@/components/chat-workspace";
import type { StudioTransferTarget } from "@/components/citation-list";
import { CodingStudio, type StudioTab } from "@/components/coding-studio";
import { RagAskPanel } from "@/components/rag-ask-panel";
import { RagSearchPanel } from "@/components/rag-search-panel";
import { RepoManager } from "@/components/repo-manager";
import { StatusBar, type TopTab } from "@/components/status-bar";
import { ApiClientError, apiClient } from "@/lib/api";
import { cn, SUPPORTED_LANGUAGES } from "@/lib/utils";
import type { HealthResponse, RagStatusResponse } from "@/types/api";

export function WorkspaceShell() {
  const [activeTab, setActiveTab] = React.useState<TopTab>("chat");
  const [codebaseMode, setCodebaseMode] = React.useState<"ask" | "search">("ask");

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
      setActiveTab("studio");
    },
    [],
  );

  return (
    <div className="flex h-screen w-full flex-col overflow-hidden bg-background text-foreground">
      <StatusBar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        health={health}
        healthError={healthError}
        ragStatus={ragStatus}
        selectedModel={selectedModel}
        onModelChange={setSelectedModel}
        isChecking={isChecking}
        onRefresh={() => void loadSystemStatus()}
      />

      <main className="min-h-0 flex-1 overflow-y-auto">
        <div className="mx-auto h-full max-w-5xl px-3 py-4 sm:px-6">
          <div className={activeTab === "chat" ? "h-full" : "hidden"}>
            <ChatWorkspace selectedModel={selectedModel || health?.configured_model} />
          </div>

          <div className={activeTab === "studio" ? "block" : "hidden"}>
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

          <div className={activeTab === "codebase" ? "space-y-4" : "hidden"}>
            <div className="flex items-center justify-between gap-2">
              <div className="inline-flex rounded-lg border border-border bg-card p-1">
                <button
                  type="button"
                  onClick={() => setCodebaseMode("ask")}
                  className={cn(
                    "rounded-md px-3 py-1.5 text-xs font-medium transition cursor-pointer",
                    codebaseMode === "ask"
                      ? "bg-primary text-primary-foreground"
                      : "text-muted-foreground hover:text-foreground",
                  )}
                >
                  Ask a Question
                </button>
                <button
                  type="button"
                  onClick={() => setCodebaseMode("search")}
                  className={cn(
                    "rounded-md px-3 py-1.5 text-xs font-medium transition cursor-pointer",
                    codebaseMode === "search"
                      ? "bg-primary text-primary-foreground"
                      : "text-muted-foreground hover:text-foreground",
                  )}
                >
                  Search Files
                </button>
              </div>
              <button
                type="button"
                onClick={() => setActiveTab("projects")}
                className="text-xs text-indigo-300 hover:underline cursor-pointer"
              >
                Manage Projects
              </button>
            </div>

            <div className={codebaseMode === "ask" ? "block" : "hidden"}>
              <RagAskPanel
                ragStatus={ragStatus}
                selectedModel={selectedModel}
                onSendToStudio={handleSendToStudio}
                onOpenRepoManager={() => setActiveTab("projects")}
              />
            </div>

            <div className={codebaseMode === "search" ? "block" : "hidden"}>
              <RagSearchPanel
                ragStatus={ragStatus}
                onSendToStudio={handleSendToStudio}
              />
            </div>
          </div>

          <div className={activeTab === "projects" ? "block" : "hidden"}>
            <RepoManager
              ragStatus={ragStatus}
              onStatusChanged={loadSystemStatus}
              onAskRepo={() => {
                setCodebaseMode("ask");
                setActiveTab("codebase");
              }}
            />
          </div>
        </div>
      </main>
    </div>
  );
}
