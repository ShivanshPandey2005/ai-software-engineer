"use client";

import { useMemo, useState } from "react";
import hljs from "highlight.js/lib/core";
import bash from "highlight.js/lib/languages/bash";
import c from "highlight.js/lib/languages/c";
import cpp from "highlight.js/lib/languages/cpp";
import css from "highlight.js/lib/languages/css";
import go from "highlight.js/lib/languages/go";
import java from "highlight.js/lib/languages/java";
import javascript from "highlight.js/lib/languages/javascript";
import json from "highlight.js/lib/languages/json";
import markdown from "highlight.js/lib/languages/markdown";
import python from "highlight.js/lib/languages/python";
import rust from "highlight.js/lib/languages/rust";
import sql from "highlight.js/lib/languages/sql";
import typescript from "highlight.js/lib/languages/typescript";
import xml from "highlight.js/lib/languages/xml";
import yaml from "highlight.js/lib/languages/yaml";
import { Check, Copy } from "lucide-react";

import { cn } from "@/lib/utils";

let languagesRegistered = false;

function ensureLanguagesRegistered(): void {
  if (languagesRegistered) return;
  hljs.registerLanguage("python", python);
  hljs.registerLanguage("py", python);
  hljs.registerLanguage("javascript", javascript);
  hljs.registerLanguage("js", javascript);
  hljs.registerLanguage("jsx", javascript);
  hljs.registerLanguage("typescript", typescript);
  hljs.registerLanguage("ts", typescript);
  hljs.registerLanguage("tsx", typescript);
  hljs.registerLanguage("java", java);
  hljs.registerLanguage("cpp", cpp);
  hljs.registerLanguage("c", c);
  hljs.registerLanguage("go", go);
  hljs.registerLanguage("rust", rust);
  hljs.registerLanguage("sql", sql);
  hljs.registerLanguage("html", xml);
  hljs.registerLanguage("xml", xml);
  hljs.registerLanguage("css", css);
  hljs.registerLanguage("json", json);
  hljs.registerLanguage("markdown", markdown);
  hljs.registerLanguage("md", markdown);
  hljs.registerLanguage("yaml", yaml);
  hljs.registerLanguage("yml", yaml);
  hljs.registerLanguage("bash", bash);
  hljs.registerLanguage("sh", bash);
  languagesRegistered = true;
}

interface CodeBlockProps {
  code: string;
  language?: string;
  title?: string;
  startLine?: number;
  className?: string;
}

export function CodeBlock({ code, language = "text", title, startLine, className }: CodeBlockProps) {
  const [copied, setCopied] = useState(false);

  const normalizedLang = useMemo(() => {
    const clean = (language || "text").toLowerCase().trim();
    if (clean === "fastapi") return "python";
    if (clean === "nodejs") return "javascript";
    if (clean === "react") return "tsx";
    return clean;
  }, [language]);

  const highlightedLines = useMemo(() => {
    ensureLanguagesRegistered();
    const lines = code.replace(/\n$/, "").split("\n");
    return lines.map((line) => {
      if (normalizedLang && hljs.getLanguage(normalizedLang)) {
        return hljs.highlight(line, { language: normalizedLang, ignoreIllegals: true }).value;
      }
      return line
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;");
    });
  }, [code, normalizedLang]);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard may be blocked in restricted browser contexts
    }
  };

  return (
    <div className={cn("overflow-hidden rounded-lg border border-border bg-[#090c11]", className)}>
      <div className="flex items-center justify-between border-b border-border bg-[#0f141e] px-3 py-1.5 text-xs text-muted-foreground">
        <div className="flex items-center gap-2 font-mono">
          <span className="rounded bg-secondary px-1.5 py-0.5 text-[11px] text-indigo-300">
            {normalizedLang || "text"}
          </span>
          {title ? <span className="truncate text-foreground/85">{title}</span> : null}
        </div>
        <button
          type="button"
          onClick={handleCopy}
          className="inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] text-muted-foreground transition hover:bg-accent hover:text-foreground cursor-pointer"
        >
          {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
          <span>{copied ? "Copied" : "Copy"}</span>
        </button>
      </div>
      <div className="overflow-x-auto p-3 font-mono text-[12.5px] leading-5">
        <table className="w-full border-collapse">
          <tbody>
            {highlightedLines.map((html, idx) => (
              <tr key={idx} className="hover:bg-white/[0.02]">
                {startLine !== undefined ? (
                  <td className="w-10 select-none pr-3 text-right text-[11px] text-muted-foreground/60">
                    {startLine + idx}
                  </td>
                ) : null}
                <td
                  className="hljs whitespace-pre"
                  dangerouslySetInnerHTML={{ __html: html || "&nbsp;" }}
                />
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
