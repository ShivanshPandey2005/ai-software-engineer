"use client";

import { useState } from "react";
import {
  BookOpenCheck,
  Bug,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  FlaskConical,
  Loader2,
  Plus,
  ShieldCheck,
  Wand2,
  X,
} from "lucide-react";

import { CodeBlock } from "@/components/code-block";
import { MarkdownRenderer } from "@/components/markdown-renderer";
import { ErrorBanner, MetricsBar } from "@/components/metrics-badges";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { ApiClientError, apiClient } from "@/lib/api";
import { SUPPORTED_LANGUAGES, TEST_FRAMEWORKS } from "@/lib/utils";
import type {
  DebugResponse,
  DetailLevel,
  ExplainResponse,
  GenerateResponse,
  TestsResponse,
} from "@/types/api";

function getDefaultRequirements(lang: string): string[] {
  if (lang === "python" || lang === "fastapi") {
    return ["Include type hints", "Add docstring"];
  }
  if (lang === "java") {
    return ["Use public class Main", "Single-file self-contained"];
  }
  if (lang === "cpp" || lang === "c" || lang === "go" || lang === "rust") {
    return ["Include all standard headers/imports", "Single-file runnable with main()"];
  }
  if (lang === "typescript" || lang === "tsx") {
    return ["Use explicit TypeScript types", "Single-file self-contained"];
  }
  return [];
}

export type StudioTab = "generate" | "debug" | "explain" | "tests";

export interface StudioPrefill {
  tab: StudioTab;
  code: string;
  language: string;
  nonce: number;
}

interface CodingStudioProps {
  tab: StudioTab;
  onTabChange: (tab: StudioTab) => void;
  language: string;
  onLanguageChange: (language: string) => void;
  codeInput: string;
  onCodeInputChange: (code: string) => void;
  selectedModel?: string;
}

export function CodingStudio({
  tab,
  onTabChange,
  language,
  onLanguageChange,
  codeInput,
  onCodeInputChange,
  selectedModel,
}: CodingStudioProps) {
  const [temperature, setTemperature] = useState("0.0");
  const [showOptions, setShowOptions] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Generate state
  const [genPrompt, setGenPrompt] = useState("Create a Python binary search function");
  const [reqInput, setReqInput] = useState("");
  const [requirements, setRequirements] = useState<string[]>(() => getDefaultRequirements(language));
  const [genResult, setGenResult] = useState<GenerateResponse | null>(null);

  // Shared options for Debug / Explain / Tests
  const [errorMessage, setErrorMessage] = useState("");
  const [detailLevel, setDetailLevel] = useState<DetailLevel>("medium");
  const [framework, setFramework] = useState("pytest");

  const [debugResult, setDebugResult] = useState<DebugResponse | null>(null);
  const [explainResult, setExplainResult] = useState<ExplainResponse | null>(null);
  const [testsResult, setTestsResult] = useState<TestsResponse | null>(null);

  const addRequirement = () => {
    const trimmed = reqInput.trim();
    if (!trimmed || requirements.length >= 15) return;
    setRequirements((prev) => [...prev, trimmed]);
    setReqInput("");
  };

  const transferCode = (target: StudioTab, snippet: string) => {
    onCodeInputChange(snippet);
    onTabChange(target);
    setError(null);
  };

  const handleRun = async () => {
    if (loading) return;
    setError(null);
    setLoading(true);
    const temp = Number(temperature);
    try {
      if (tab === "generate") {
        const res = await apiClient.generateCode({
          prompt: genPrompt,
          language,
          requirements,
          temperature: temp,
          model: selectedModel || undefined,
        });
        setGenResult(res);
      } else if (tab === "debug") {
        const res = await apiClient.debugCode({
          code: codeInput,
          language,
          error_message: errorMessage.trim() || undefined,
          temperature: temp,
          model: selectedModel || undefined,
        });
        setDebugResult(res);
      } else if (tab === "explain") {
        const res = await apiClient.explainCode({
          code: codeInput,
          language,
          detail_level: detailLevel,
          temperature: temp,
          model: selectedModel || undefined,
        });
        setExplainResult(res);
      } else {
        const res = await apiClient.generateTests({
          code: codeInput,
          language,
          framework,
          temperature: temp,
          model: selectedModel || undefined,
        });
        setTestsResult(res);
      }
    } catch (err) {
      setError(
        err instanceof ApiClientError
          ? `${err.message} (${err.code})`
          : "Request failed. Check if the backend is running.",
      );
    } finally {
      setLoading(false);
    }
  };

  const tabs: { id: StudioTab; label: string; icon: React.ReactNode }[] = [
    { id: "generate", label: "Write Code", icon: <Wand2 className="h-3.5 w-3.5" /> },
    { id: "debug", label: "Fix Bugs", icon: <Bug className="h-3.5 w-3.5" /> },
    { id: "explain", label: "Explain", icon: <BookOpenCheck className="h-3.5 w-3.5" /> },
    { id: "tests", label: "Write Tests", icon: <FlaskConical className="h-3.5 w-3.5" /> },
  ];

  const isDisabled = loading || (tab === "generate" ? !genPrompt.trim() : !codeInput.trim());

  return (
    <div className="space-y-4">
      {/* Mode + Language Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1 rounded-lg border border-border bg-card p-1">
          {tabs.map((item) => (
            <button
              key={item.id}
              type="button"
              onClick={() => {
                onTabChange(item.id);
                setError(null);
              }}
              className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition cursor-pointer ${
                tab === item.id
                  ? "bg-primary text-primary-foreground shadow-xs"
                  : "text-muted-foreground hover:text-foreground"
              }`}
            >
              {item.icon}
              {item.label}
            </button>
          ))}
        </div>

        <Select
          value={language}
          onChange={(e) => {
            const nextLang = e.target.value;
            const prevDefaults = getDefaultRequirements(language);
            const isUntouchedDefault =
              requirements.length === prevDefaults.length &&
              requirements.every((item, idx) => item === prevDefaults[idx]);
            if (isUntouchedDefault) {
              setRequirements(getDefaultRequirements(nextLang));
            }
            onLanguageChange(nextLang);
          }}
          aria-label="Language"
          className="w-40"
        >
          {SUPPORTED_LANGUAGES.map((lang) => (
            <option key={lang.value} value={lang.value}>
              {lang.label}
            </option>
          ))}
        </Select>
      </div>

      {/* Main 2-Pane Workspace */}
      <div className="grid gap-4 lg:grid-cols-2">
        {/* Input */}
        <Card>
          <CardContent className="space-y-3.5 p-4">
            {tab === "generate" ? (
              <>
                <div className="space-y-1.5">
                  <label className="text-xs font-medium text-foreground">
                    What do you want to build?
                  </label>
                  <Textarea
                    rows={8}
                    value={genPrompt}
                    onChange={(e) => setGenPrompt(e.target.value)}
                    placeholder="Example: Write a Python function to merge two sorted lists..."
                    className="font-sans text-sm"
                  />
                </div>

                {/* Collapsible Advanced Options */}
                <div>
                  <button
                    type="button"
                    onClick={() => setShowOptions((prev) => !prev)}
                    className="inline-flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground cursor-pointer"
                  >
                    {showOptions ? (
                      <ChevronDown className="h-3.5 w-3.5" />
                    ) : (
                      <ChevronRight className="h-3.5 w-3.5" />
                    )}
                    Extra options ({requirements.length} rules)
                  </button>

                  {showOptions ? (
                    <div className="mt-2.5 space-y-3 rounded-lg border border-border/80 bg-background/50 p-3">
                      <div className="space-y-2">
                        <label className="text-xs text-muted-foreground">Rules for the code</label>
                        <div className="flex gap-2">
                          <Input
                            value={reqInput}
                            onChange={(e) => setReqInput(e.target.value)}
                            onKeyDown={(e) => {
                              if (e.key === "Enter") {
                                e.preventDefault();
                                addRequirement();
                              }
                            }}
                            placeholder="Add rule (e.g. Handle empty list)"
                          />
                          <Button type="button" variant="secondary" size="sm" onClick={addRequirement}>
                            <Plus className="h-3.5 w-3.5" /> Add
                          </Button>
                        </div>
                        <div className="flex flex-wrap gap-1.5">
                          {requirements.map((req, idx) => (
                            <Badge key={`${req}-${idx}`} variant="secondary" className="gap-1 py-1">
                              <span>{req}</span>
                              <button
                                type="button"
                                onClick={() => setRequirements((prev) => prev.filter((_, i) => i !== idx))}
                                className="text-muted-foreground hover:text-foreground cursor-pointer"
                                aria-label={`Remove requirement ${req}`}
                              >
                                <X className="h-3 w-3" />
                              </button>
                            </Badge>
                          ))}
                        </div>
                      </div>

                      <div className="flex items-center justify-between">
                        <span className="text-xs text-muted-foreground">Creativity</span>
                        <Select
                          value={temperature}
                          onChange={(e) => setTemperature(e.target.value)}
                          aria-label="Temperature"
                          className="h-8 w-40"
                        >
                          <option value="0.0">Exact (0.0)</option>
                          <option value="0.2">Balanced (0.2)</option>
                          <option value="0.5">Creative (0.5)</option>
                        </Select>
                      </div>
                    </div>
                  ) : null}
                </div>
              </>
            ) : (
              <>
                <div className="space-y-1.5">
                  <label className="text-xs font-medium text-foreground">
                    {tab === "debug"
                      ? "Paste code to fix"
                      : tab === "explain"
                        ? "Paste code to explain"
                        : "Paste code to test"}
                  </label>
                  <Textarea
                    rows={10}
                    value={codeInput}
                    onChange={(e) => onCodeInputChange(e.target.value)}
                    className="font-mono text-xs leading-5"
                    placeholder="Paste your code here..."
                  />
                </div>

                {tab === "debug" ? (
                  <div className="space-y-1.5">
                    <label className="text-xs text-muted-foreground">
                      Error message (optional)
                    </label>
                    <Input
                      value={errorMessage}
                      onChange={(e) => setErrorMessage(e.target.value)}
                      placeholder="Paste compiler error or describe what went wrong..."
                    />
                  </div>
                ) : null}

                {tab === "explain" ? (
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs text-muted-foreground">Explanation length</span>
                    <div className="flex gap-1">
                      {(
                        [
                          { id: "low", label: "Short" },
                          { id: "medium", label: "Normal" },
                          { id: "high", label: "Detailed" },
                        ] as const
                      ).map((lvl) => (
                        <Button
                          key={lvl.id}
                          type="button"
                          size="sm"
                          variant={detailLevel === lvl.id ? "default" : "outline"}
                          onClick={() => setDetailLevel(lvl.id)}
                        >
                          {lvl.label}
                        </Button>
                      ))}
                    </div>
                  </div>
                ) : null}

                {tab === "tests" ? (
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs text-muted-foreground">Test framework</span>
                    <Select
                      value={framework}
                      onChange={(e) => setFramework(e.target.value)}
                      aria-label="Test Framework"
                      className="w-48"
                    >
                      {TEST_FRAMEWORKS.map((fw) => (
                        <option key={fw.value} value={fw.value}>
                          {fw.label}
                        </option>
                      ))}
                    </Select>
                  </div>
                ) : null}
              </>
            )}

            <ErrorBanner message={error} />

            <Button onClick={() => void handleRun()} disabled={isDisabled} className="w-full h-10">
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : null}
              {tab === "generate"
                ? "Generate Code"
                : tab === "debug"
                  ? "Fix My Code"
                  : tab === "explain"
                    ? "Explain Code"
                    : "Write Unit Tests"}
            </Button>
          </CardContent>
        </Card>

        {/* Output */}
        <Card>
          <CardContent className="p-4 space-y-3">
            {tab === "generate" ? (
              genResult ? (
                <div className="space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    {genResult.verified === true ? (
                      <Badge variant="success">
                        <ShieldCheck className="h-3 w-3" />
                        Verified — ready to run
                      </Badge>
                    ) : genResult.verified === false ? (
                      <Badge variant="destructive">
                        <Bug className="h-3 w-3" />
                        Issue found before running
                      </Badge>
                    ) : (
                      <Badge variant="outline">Generated ({genResult.language})</Badge>
                    )}
                    <MetricsBar metrics={genResult.metrics} model={genResult.model} />
                  </div>

                  {genResult.verified === false && (genResult.verification_warnings?.length ?? 0) > 0 ? (
                    <div className="rounded-lg border border-rose-500/40 bg-rose-950/30 p-3 text-xs space-y-1">
                      <div className="font-semibold text-rose-300">
                        Checker caught a problem ({genResult.verification_checker}):
                      </div>
                      <ul className="list-disc space-y-0.5 pl-4 font-mono text-[11px] text-rose-200/90">
                        {genResult.verification_warnings?.map((warn, idx) => (
                          <li key={idx}>{warn}</li>
                        ))}
                      </ul>
                    </div>
                  ) : null}

                  {genResult.code ? (
                    <div className="space-y-2">
                      <CodeBlock code={genResult.code} language={genResult.language} title="Code" />
                      <div className="flex flex-wrap gap-1.5">
                        <Button size="sm" variant="outline" onClick={() => transferCode("debug", genResult.code!)}>
                          Fix Bugs
                        </Button>
                        <Button size="sm" variant="outline" onClick={() => transferCode("explain", genResult.code!)}>
                          Explain
                        </Button>
                        <Button size="sm" variant="outline" onClick={() => transferCode("tests", genResult.code!)}>
                          Write Tests
                        </Button>
                      </div>
                    </div>
                  ) : (
                    <MarkdownRenderer content={genResult.response} />
                  )}

                  {genResult.code ? (
                    <details className="rounded-lg border border-border/70 bg-background/40 px-3 py-2 text-xs">
                      <summary className="cursor-pointer font-medium text-muted-foreground hover:text-foreground">
                        Notes & usage explanation
                      </summary>
                      <div className="mt-2 border-t border-border/60 pt-2">
                        <MarkdownRenderer content={genResult.response} />
                      </div>
                    </details>
                  ) : null}
                </div>
              ) : (
                <div className="flex min-h-[260px] flex-col items-center justify-center text-center text-xs text-muted-foreground">
                  <Wand2 className="mb-2 h-6 w-6 text-muted-foreground/60" />
                  Describe what you want on the left and click <strong>Generate Code</strong>.
                </div>
              )
            ) : null}

            {tab === "debug" ? (
              debugResult ? (
                <div className="space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <Badge variant={debugResult.bug_detected ? "warning" : "success"}>
                      {debugResult.bug_detected ? (
                        <>
                          <Bug className="h-3 w-3" /> Bug Found & Fixed
                        </>
                      ) : (
                        <>
                          <ShieldCheck className="h-3 w-3" /> Looks Clean
                        </>
                      )}
                    </Badge>
                    <MetricsBar metrics={debugResult.metrics} model={debugResult.model} />
                  </div>
                  <div className="rounded-lg border border-border bg-secondary/40 p-3 text-xs space-y-1">
                    <div className="font-semibold text-indigo-300">What happened</div>
                    <p className="text-foreground/90 leading-relaxed">{debugResult.identified_issue}</p>
                  </div>
                  {debugResult.corrected_code ? (
                    <CodeBlock
                      code={debugResult.corrected_code}
                      language={debugResult.language}
                      title="Fixed Code"
                    />
                  ) : null}
                  {debugResult.edge_cases.length > 0 ? (
                    <div className="space-y-1">
                      <div className="text-xs font-medium text-muted-foreground">Things to watch out for</div>
                      <ul className="list-disc space-y-1 pl-5 text-xs text-foreground/90">
                        {debugResult.edge_cases.map((ec, i) => (
                          <li key={i}>{ec}</li>
                        ))}
                      </ul>
                    </div>
                  ) : null}
                </div>
              ) : (
                <div className="flex min-h-[260px] flex-col items-center justify-center text-center text-xs text-muted-foreground">
                  <Bug className="mb-2 h-6 w-6 text-muted-foreground/60" />
                  Paste your code on the left and click <strong>Fix My Code</strong>.
                </div>
              )
            ) : null}

            {tab === "explain" ? (
              explainResult ? (
                <div className="space-y-3">
                  <MetricsBar metrics={explainResult.metrics} model={explainResult.model} />
                  {explainResult.complexity ? (
                    <div className="rounded-lg border border-cyan-500/30 bg-cyan-500/10 p-3 text-xs space-y-1">
                      <div className="font-semibold text-cyan-300">Speed & Memory</div>
                      <MarkdownRenderer content={explainResult.complexity} />
                    </div>
                  ) : null}
                  <MarkdownRenderer content={explainResult.explanation} />
                </div>
              ) : (
                <div className="flex min-h-[260px] flex-col items-center justify-center text-center text-xs text-muted-foreground">
                  <BookOpenCheck className="mb-2 h-6 w-6 text-muted-foreground/60" />
                  Paste any code snippet to get a clear step-by-step explanation.
                </div>
              )
            ) : null}

            {tab === "tests" ? (
              testsResult ? (
                <div className="space-y-3">
                  <MetricsBar metrics={testsResult.metrics} model={testsResult.model} />
                  {testsResult.covered_cases.length > 0 ? (
                    <div className="flex flex-wrap gap-1.5">
                      {testsResult.covered_cases.map((tc) => (
                        <Badge key={tc} variant="success" className="font-mono text-[11px]">
                          <CheckCircle2 className="h-3 w-3" /> {tc}
                        </Badge>
                      ))}
                    </div>
                  ) : null}
                  {testsResult.test_code ? (
                    <CodeBlock
                      code={testsResult.test_code}
                      language={testsResult.language}
                      title={`${testsResult.framework} Tests`}
                    />
                  ) : (
                    <MarkdownRenderer content={testsResult.response} />
                  )}
                </div>
              ) : (
                <div className="flex min-h-[260px] flex-col items-center justify-center text-center text-xs text-muted-foreground">
                  <FlaskConical className="mb-2 h-6 w-6 text-muted-foreground/60" />
                  Paste a function on the left to generate ready-to-run unit tests.
                </div>
              )
            ) : null}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
