import { AlertCircle } from "lucide-react";

import { formatLatency } from "@/lib/utils";
import type { InferenceMetrics } from "@/types/api";

interface MetricsBarProps {
  metrics?: InferenceMetrics | null;
  model?: string | null;
  retrievalMs?: number | null;
}

export function MetricsBar({ metrics, model, retrievalMs }: MetricsBarProps) {
  if (!metrics && (retrievalMs === undefined || retrievalMs === null)) return null;

  const parts: string[] = [];
  if (model) parts.push(model);
  if (retrievalMs !== undefined && retrievalMs !== null) {
    parts.push(`Search ${formatLatency(retrievalMs)}`);
  }
  if (metrics) {
    parts.push(formatLatency(metrics.latency_ms));
    if (metrics.tokens_per_second) {
      parts.push(`${metrics.tokens_per_second.toFixed(1)} tok/s`);
    }
  }

  return (
    <div className="pt-1 text-[11px] text-muted-foreground/80">
      {parts.join(" · ")}
    </div>
  );
}

interface ErrorBannerProps {
  message: string | null;
}

export function ErrorBanner({ message }: ErrorBannerProps) {
  if (!message) return null;
  return (
    <div className="flex items-start gap-2.5 rounded-lg border border-red-500/35 bg-red-500/10 p-3 text-xs text-red-200">
      <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
      <div className="leading-relaxed">{message}</div>
    </div>
  );
}
