import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Custom AI Software Engineer",
  description:
    "Local AI coding assistant powered by fine-tuned Qwen2.5-Coder, FastAPI, Ollama, and repository-aware RAG.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-background font-sans text-foreground antialiased">
        {children}
      </body>
    </html>
  );
}
