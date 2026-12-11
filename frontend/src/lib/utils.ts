import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]): string {
  return twMerge(clsx(inputs));
}

export function formatLatency(ms?: number | null): string {
  if (ms === undefined || ms === null) return "—";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(2)} s`;
}

export const SUPPORTED_LANGUAGES = [
  { value: "python", label: "Python" },
  { value: "typescript", label: "TypeScript" },
  { value: "javascript", label: "JavaScript" },
  { value: "tsx", label: "TSX" },
  { value: "jsx", label: "JSX" },
  { value: "fastapi", label: "FastAPI" },
  { value: "nodejs", label: "Node.js" },
  { value: "react", label: "React" },
  { value: "sql", label: "SQL" },
  { value: "cpp", label: "C++" },
  { value: "c", label: "C" },
  { value: "java", label: "Java" },
  { value: "go", label: "Go" },
  { value: "rust", label: "Rust" },
  { value: "bash", label: "Bash" },
  { value: "html", label: "HTML" },
  { value: "css", label: "CSS" },
  { value: "json", label: "JSON" },
  { value: "yaml", label: "YAML" },
  { value: "markdown", label: "Markdown" },
  { value: "generic", label: "Generic" },
] as const;

export const TEST_FRAMEWORKS = [
  { value: "pytest", label: "pytest (Python)" },
  { value: "unittest", label: "unittest (Python)" },
  { value: "vitest", label: "Vitest (TS/JS)" },
  { value: "jest", label: "Jest (TS/JS)" },
  { value: "mocha", label: "Mocha (JS)" },
  { value: "gtest", label: "GoogleTest (C++)" },
  { value: "catch2", label: "Catch2 (C++)" },
  { value: "go_test", label: "go test (Go)" },
  { value: "junit", label: "JUnit (Java)" },
  { value: "generic", label: "Generic" },
] as const;
