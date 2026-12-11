"use client";

import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

import { CodeBlock } from "@/components/code-block";

interface MarkdownRendererProps {
  content: string;
}

export function MarkdownRenderer({ content }: MarkdownRendererProps) {
  return (
    <div className="space-y-3 text-sm leading-relaxed text-foreground/95">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          code({ className, children, ...props }) {
            const match = /language-([A-Za-z0-9_+-]+)/.exec(className || "");
            const text = String(children).replace(/\n$/, "");
            const isBlock = Boolean(match) || text.includes("\n");
            if (!isBlock) {
              return (
                <code
                  className="rounded bg-secondary/90 px-1.5 py-0.5 font-mono text-[12.5px] text-indigo-300"
                  {...props}
                >
                  {children}
                </code>
              );
            }
            return <CodeBlock code={text} language={match?.[1] || "text"} />;
          },
          pre({ children }) {
            return <>{children}</>;
          },
          h1({ children }) {
            return <h1 className="text-base font-semibold text-foreground">{children}</h1>;
          },
          h2({ children }) {
            return <h2 className="text-sm font-semibold text-foreground">{children}</h2>;
          },
          h3({ children }) {
            return <h3 className="text-sm font-semibold text-indigo-300">{children}</h3>;
          },
          ul({ children }) {
            return <ul className="list-disc space-y-1 pl-5">{children}</ul>;
          },
          ol({ children }) {
            return <ol className="list-decimal space-y-1 pl-5">{children}</ol>;
          },
          p({ children }) {
            return <p className="leading-relaxed">{children}</p>;
          },
          blockquote({ children }) {
            return (
              <blockquote className="border-l-2 border-primary/60 pl-3 text-muted-foreground">
                {children}
              </blockquote>
            );
          },
          table({ children }) {
            return (
              <div className="overflow-x-auto rounded border border-border">
                <table className="w-full border-collapse text-left text-xs">{children}</table>
              </div>
            );
          },
          th({ children }) {
            return <th className="border-b border-border bg-secondary/50 px-3 py-1.5 font-semibold">{children}</th>;
          },
          td({ children }) {
            return <td className="border-b border-border/50 px-3 py-1.5">{children}</td>;
          },
        }}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
}
