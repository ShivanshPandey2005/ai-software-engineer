"use client";

import { useState } from "react";
import {
  BookOpenCheck,
  Bug,
  CheckCircle2,
  Code2,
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
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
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
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Generate state
  const [genPrompt, setGenPrompt] = useState("Create a Python binary search function");
  const [reqInput, setReqInput] = useState("");
  const [requirements, setRequirements] = useState<string[]>(() => getDefaultRequirements(language));
  const [genResult, setGenResult] = useState<GenerateResponse | null>(null);

  // Task options for Debug / Explain / Tests
  const [errorMessage, setErrorMessage] = useState("Expected addition but subtraction is performed");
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
          : "Coding endpoint request failed.",
      );
    } finally {
      setLoading(false);
    }
  };

  const tabs: { id: StudioTab; label: string; icon: React.ReactNode }[] = [
    { id: "generate", label: "Generate", icon: <Wand2 className="h-3.5 w-3.5" /> },
    { id: "debug", label: "Debug", icon: <Bug className="h-3.5 w-3.5" /> },
    { id: "explain", label: "Explain", icon: <BookOpenCheck className="h-3.5 w-3.5" /> },
    { id: "tests", label: "Unit Tests", icon: <FlaskConical className="h-3.5 w-3.5" /> },
  ];

  return (
    <div className="flex h-full flex-col">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border bg-card/50 px-4 py-2.5">
        <div className="flex flex-wrap items-center gap-1 rounded-lg border border-border bg-background/60 p-1">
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

        <div className="flex items-center gap-2">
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
          >
            {SUPPORTED_LANGUAGES.map((lang) => (
              <option key={lang.value} value={lang.value}>
                {lang.label}
              </option>
            ))}
          </Select>
          <Select value={temperature} onChange={(e) => setTemperature(e.target.value)} aria-label="Temperature">
            <option value="0.0">Temp 0.0</option>
            <option value="0.2">Temp 0.2</option>
            <option value="0.5">Temp 0.5</option>
          </Select>
        </div>
      </div>

      <div className="grid flex-1 gap-4 overflow-y-auto p-4 lg:grid-cols-2">
        {/* Left Pane: Input & Controls */}
        <Card className="flex flex-col">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Code2 className="h-4 w-4 text-indigo-400" />
              {tab === "generate"
                ? "Code Generation Spec"
                : tab === "debug"
                  ? "Code & Symptom Input"
                  : tab === "explain"
                    ? "Source Snippet to Explain"
                    : "Target Code for Test Generation"}
            </CardTitle>
          </CardHeader>
          <CardContent className="flex flex-1 flex-col space-y-3">
            {tab === "generate" ? (
              <>
                <div className="space-y-1.5">
                  <label className="text-xs font-medium text-muted-foreground">Prompt</label>
                  <Textarea
                    rows={7}
                    value={genPrompt}
                    onChange={(e) => setGenPrompt(e.target.value)}
                    placeholder="Describe the function, API route, query, or component you want built..."
                  />
                </div>
                <div className="space-y-2">
                  <label className="text-xs font-medium text-muted-foreground">Requirements</label>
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
                      placeholder="Add requirement (e.g. Handle empty list)"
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
              </>
            ) : (
              <>
                <div className="space-y-1.5 flex-1 flex flex-col">
                  <label className="text-xs font-medium text-muted-foreground">Source Code</label>
                  <Textarea
                    rows={12}
                    value={codeInput}
                    onChange={(e) => onCodeInputChange(e.target.value)}
                    className="flex-1 font-mono text-xs leading-5"
                    placeholder="Paste code to analyze..."
                  />
                </div>
                {tab === "debug" ? (
                  <div className="space-y-1.5">
                    <label className="text-xs font-medium text-muted-foreground">
                      Observed Error / Symptom (optional)
                    </label>
                    <Input
                      value={errorMessage}
                      onChange={(e) => setErrorMessage(e.target.value)}
                      placeholder="Paste traceback or expected behavior mismatch..."
                    />
                  </div>
                ) : null}
                {tab === "explain" ? (
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-medium text-muted-foreground">Detail Level</span>
                    <div className="flex gap-1">
                      {(["low", "medium", "high"] as const).map((lvl) => (
                        <Button
                          key={lvl}
                          type="button"
                          size="sm"
                          variant={detailLevel === lvl ? "default" : "outline"}
                          onClick={() => setDetailLevel(lvl)}
                        >
                          {lvl}
                        </Button>
                      ))}
                    </div>
                  </div>
                ) : null}
                {tab === "tests" ? (
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-medium text-muted-foreground">Test Framework</span>
                    <Select value={framework} onChange={(e) => setFramework(e.target.value)}>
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

            <Button
              onClick={() => void handleRun()}
              disabled={
                loading || (tab === "generate" ? !genPrompt.trim() : !codeInput.trim())
              }
              className="w-full"
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : null}
              {tab === "generate"
                ? "Generate Code"
                : tab === "debug"
                  ? "Analyze & Debug"
                  : tab === "explain"
                    ? "Explain Code"
                    : "Generate Unit Tests"}
            </Button>
          </CardContent>
        </Card>

        {/* Right Pane: Structured AI Output */}
        <Card className="flex flex-col">
          <CardHeader>
            <CardTitle>Assistant Output</CardTitle>
          </CardHeader>
          <CardContent className="flex-1 space-y-4">
            {tab === "generate" ? (
              genResult ? (
                <div className="space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    {genResult.verified === true ? (
                      <Badge variant="success">
                        <ShieldCheck className="h-3 w-3" />
                        Static Check Passed
                        {genResult.verification_checker ? ` (${genResult.verification_checker})` : ""}
                      </Badge>
                    ) : genResult.verified === false ? (
                      <Badge variant="destructive">
                        <Bug className="h-3 w-3" />
                        Static Check Failed
                        {genResult.verification_checker ? ` (${genResult.verification_checker})` : ""}
                      </Badge>
                    ) : (
                      <Badge variant="outline">Not Statically Checked ({genResult.language})</Badge>
                    )}
                    <MetricsBar metrics={genResult.metrics} model={genResult.model} />
                  </div>
                  {genResult.verified === false && (genResult.verification_warnings?.length ?? 0) > 0 ? (
                    <div className="rounded-md border border-rose-500/40 bg-rose-950/30 p-3 text-xs space-y-1">
                      <div className="font-semibold text-rose-300">
                        Verification caught errors in the generated code:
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
                      <CodeBlock code={genResult.code} language={genResult.language} title="Generated Implementation" />
                      <div className="flex flex-wrap gap-1.5">
                        <Button size="sm" variant="outline" onClick={() => transferCode("debug", genResult.code!)}>
                          Send to Debug
                        </Button>
                        <Button size="sm" variant="outline" onClick={() => transferCode("explain", genResult.code!)}>
                          Explain This
                        </Button>
                        <Button size="sm" variant="outline" onClick={() => transferCode("tests", genResult.code!)}>
                          Write Tests
                        </Button>
                      </div>
                    </div>
                  ) : null}
                  <MarkdownRenderer content={genResult.response} />
                </div>
              ) : (
                <p className="text-xs text-muted-foreground">
                  Enter a specification and click <strong>Generate Code</strong> to invoke `POST /api/v1/generate`.
                </p>
              )
            ) : null}

            {tab === "debug" ? (
              debugResult ? (
                <div className="space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <Badge variant={debugResult.bug_detected ? "warning" : "success"}>
                      {debugResult.bug_detected ? (
                        <>
                          <Bug className="h-3 w-3" /> Issue Identified
                        </>
                      ) : (
                        <>
                          <ShieldCheck className="h-3 w-3" /> No Bug Detected
                        </>
                      )}
                    </Badge>
                    <MetricsBar metrics={debugResult.metrics} model={debugResult.model} />
                  </div>
                  <div className="rounded-md border border-border bg-secondary/40 p-3 text-xs space-y-1">
                    <div className="font-semibold text-indigo-300">Identified Issue</div>
                    <p className="text-foreground/90">{debugResult.identified_issue}</p>
                  </div>
                  {debugResult.corrected_code ? (
                    <CodeBlock
                      code={debugResult.corrected_code}
                      language={debugResult.language}
                      title="Corrected Code"
                    />
                  ) : null}
                  {debugResult.edge_cases.length > 0 ? (
                    <div className="space-y-1.5">
                      <div className="text-xs font-semibold text-muted-foreground">Edge Cases</div>
                      <ul className="list-disc space-y-1 pl-5 text-xs text-foreground/90">
                        {debugResult.edge_cases.map((ec, i) => (
                          <li key={i}>{ec}</li>
                        ))}
                      </ul>
                    </div>
                  ) : null}
                  <div className="border-t border-border pt-3">
                    <MarkdownRenderer content={debugResult.explanation} />
                  </div>
                </div>
              ) : (
                <p className="text-xs text-muted-foreground">
                  Paste code and click <strong>Analyze & Debug</strong>. Clean code is reported as bug-free rather than inventing issues.
                </p>
              )
            ) : null}

            {tab === "explain" ? (
              explainResult ? (
                <div className="space-y-3">
                  <MetricsBar metrics={explainResult.metrics} model={explainResult.model} />
                  {explainResult.complexity ? (
                    <div className="rounded-md border border-cyan-500/30 bg-cyan-500/10 p-3 text-xs space-y-1">
                      <div className="font-semibold text-cyan-300">Complexity Analysis</div>
                      <MarkdownRenderer content={explainResult.complexity} />
                    </div>
                  ) : null}
                  <MarkdownRenderer content={explainResult.explanation} />
                </div>
              ) : (
                <p className="text-xs text-muted-foreground">
                  Paste code and choose `low`, `medium`, or `high` detail level.
                </p>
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
                      title={`Generated ${testsResult.framework} Suite`}
                    />
                  ) : (
                    <MarkdownRenderer content={testsResult.response} />
                  )}
                </div>
              ) : (
                <p className="text-xs text-muted-foreground">
                  Select a framework (`pytest`, `vitest`, `jest`, `gtest`, etc.) and click <strong>Generate Unit Tests</strong>.
                </p>
              )
            ) : null}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
