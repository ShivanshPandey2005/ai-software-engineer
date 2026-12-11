"use client";

import { useState } from "react";
import { ChevronDown, ChevronRight, Code2, FileCode2, FlaskConical, Wrench } from "lucide-react";

import { CodeBlock } from "@/components/code-block";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import type { RagSourceCitation } from "@/types/api";

export type StudioTransferTarget = "debug" | "explain" | "tests";

interface CitationListProps {
  citations: RagSourceCitation[];
  onSendToStudio?: (target: StudioTransferTarget, code: string, language: string) => void;
  defaultExpanded?: boolean;
}

export function CitationList({
  citations,
  onSendToStudio,
  defaultExpanded = true,
}: CitationListProps) {
  const [expanded, setExpanded] = useState<Record<number, boolean>>(() => {
    const init: Record<number, boolean> = {};
    if (defaultExpanded && citations.length > 0) init[0] = true;
    return init;
  });

  if (citations.length === 0) return null;

  const toggle = (idx: number) => {
    setExpanded((prev) => ({ ...prev, [idx]: !prev[idx] }));
  };

  return (
    <div className="space-y-2.5">
      {citations.map((src, idx) => {
        const isOpen = Boolean(expanded[idx]);
        const locationLabel = `${src.file_path}:${src.start_line}-${src.end_line}`;
        return (
          <div
            key={`${src.repo_id}-${locationLabel}-${idx}`}
            className="overflow-hidden rounded-lg border border-border bg-card/70"
          >
            <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-2">
              <button
                type="button"
                onClick={() => toggle(idx)}
                className="flex min-w-0 flex-1 items-center gap-2 text-left cursor-pointer"
              >
                {isOpen ? (
                  <ChevronDown className="h-4 w-4 shrink-0 text-muted-foreground" />
                ) : (
                  <ChevronRight className="h-4 w-4 shrink-0 text-muted-foreground" />
                )}
                <FileCode2 className="h-4 w-4 shrink-0 text-indigo-400" />
                <span className="truncate font-mono text-xs font-medium text-foreground">
                  {locationLabel}
                </span>
                {src.symbol ? (
                  <Badge variant="default" className="font-mono text-[10px]">
                    {src.symbol}
                  </Badge>
                ) : null}
              </button>

              <div className="flex items-center gap-1.5">
                <Badge variant="outline" className="font-mono text-[10px]">
                  {src.language}
                </Badge>
                <Badge variant="outline" className="font-mono text-[10px]">
                  {src.chunk_strategy}
                </Badge>
                <Badge variant="success" className="font-mono text-[10px]">
                  {(src.score * 100).toFixed(1)}%
                </Badge>
              </div>
            </div>

            {isOpen ? (
              <div className="border-t border-border/70 bg-[#080b10] p-2.5 space-y-2">
                <CodeBlock
                  code={src.content}
                  language={src.language}
                  title={`${src.repo_id} · lines ${src.start_line}–${src.end_line}`}
                  startLine={src.start_line}
                />
                {onSendToStudio ? (
                  <div className="flex flex-wrap items-center justify-end gap-1.5">
                    <Button
                      size="sm"
                      variant="ghost"
                      className="h-7 px-2 text-xs"
                      onClick={() => onSendToStudio("explain", src.content, src.language)}
                    >
                      <Code2 className="h-3.5 w-3.5" /> Explain
                    </Button>
                    <Button
                      size="sm"
                      variant="ghost"
                      className="h-7 px-2 text-xs"
                      onClick={() => onSendToStudio("debug", src.content, src.language)}
                    >
                      <Wrench className="h-3.5 w-3.5" /> Debug
                    </Button>
                    <Button
                      size="sm"
                      variant="ghost"
                      className="h-7 px-2 text-xs"
                      onClick={() => onSendToStudio("tests", src.content, src.language)}
                    >
                      <FlaskConical className="h-3.5 w-3.5" /> Write Tests
                    </Button>
                  </div>
                ) : null}
              </div>
            ) : null}
          </div>
        );
      })}
    </div>
  );
}
