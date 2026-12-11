import { AlertCircle, Clock, Cpu, Gauge } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { formatLatency } from "@/lib/utils";
import type { InferenceMetrics } from "@/types/api";

interface MetricsBarProps {
  metrics?: InferenceMetrics | null;
  model?: string | null;
  retrievalMs?: number | null;
}

export function MetricsBar({ metrics, model, retrievalMs }: MetricsBarProps) {
  if (!metrics && retrievalMs === undefined) return null;

  return (
    <div className="flex flex-wrap items-center gap-2 text-xs text-muted-foreground">
      {model ? (
        <Badge variant="outline" className="font-mono text-[11px]">
          <Cpu className="h-3 w-3 text-indigo-400" />
          {model}
        </Badge>
      ) : null}
      {retrievalMs !== undefined && retrievalMs !== null ? (
        <Badge variant="outline" className="font-mono text-[11px]">
          Search: {formatLatency(retrievalMs)}
        </Badge>
      ) : null}
      {metrics ? (
        <>
          <Badge variant="outline" className="font-mono text-[11px]">
            <Clock className="h-3 w-3 text-cyan-400" />
            {formatLatency(metrics.latency_ms)}
          </Badge>
          <Badge variant="outline" className="font-mono text-[11px]">
            {metrics.prompt_tokens} in / {metrics.completion_tokens} out
          </Badge>
          {metrics.tokens_per_second ? (
            <Badge variant="outline" className="font-mono text-[11px] text-emerald-300">
              <Gauge className="h-3 w-3" />
              {metrics.tokens_per_second.toFixed(1)} tok/s
            </Badge>
          ) : null}
        </>
      ) : null}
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
