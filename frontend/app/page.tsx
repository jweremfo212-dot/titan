"use client";

import { FormEvent, useState } from "react";

type Source = { title: string; url: string; domain?: string; published_date?: string };
type Provider = "auto" | "gemini" | "deepseek" | "qwen";
type Message = {
  role: "user" | "assistant";
  content: string;
  sources?: Source[];
  searchQueries?: string[];
  webSearchUsed?: boolean;
  provider?: string;
  model?: string;
};

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [webSearch, setWebSearch] = useState(false);
  const [provider, setProvider] = useState<Provider>("auto");

  async function sendMessage(event: FormEvent) {
    event.preventDefault();
    const content = input.trim();
    if (!content || busy) return;

    const next: Message[] = [...messages, { role: "user", content }];
    setMessages(next);
    setInput("");
    setError("");
    setBusy(true);

    try {
      const response = await fetch(`${API_URL}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: next, web_search: webSearch, provider })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Titan could not respond.");
      setMessages([
        ...next,
        {
          role: "assistant",
          content: data.reply,
          sources: data.sources || [],
          searchQueries: data.search_queries || [],
          webSearchUsed: data.web_search_used || false,
          provider: data.provider || "gemini",
          model: data.model || ""
        }
      ]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="shell">
      <aside className="sidebar">
        <div className="brand"><span className="brand-mark">T</span><span>TITAN</span></div>
        <div className="side-label">WORKSPACE</div>
        <button className="nav-item active">✦　 New conversation</button>
        <div className="side-footer"><span className="status-dot" /> Titan workspace</div>
      </aside>

      <section className="main-panel">
        <header className="topbar">
          <div><span className="eyebrow">PERSONAL AI WORKSPACE</span><h1>Titan</h1></div>
          <span className="version">FOUNDATION · v0.3</span>
        </header>

        <div className="conversation">
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-symbol">✦</div>
              <p className="eyebrow">YOUR AI ASSISTANT</p>
              <h2>Think bigger.<br /><span>Get things done.</span></h2>
              <p className="welcome-copy">Ask a question, explore an idea, or start working through a problem with Titan.</p>
              <div className="suggestions">
                {["Explain a difficult concept from first principles", "Help me plan a research project", "Find the latest developments in AI"].map((item) => (
                  <button key={item} onClick={() => setInput(item)}>{item}<span>↗</span></button>
                ))}
              </div>
            </div>
          ) : (
            <div className="messages">
              {messages.map((message, index) => (
                <article className={`message ${message.role}`} key={index}>
                  <div className="avatar">{message.role === "assistant" ? "T" : "Y"}</div>
                  <div className="message-body">
                    <div className="message-role">{message.role === "assistant" ? `TITAN${message.provider ? ` · ${message.provider.toUpperCase()}${message.model ? ` / ${message.model}` : ""}` : ""}` : "YOU"}</div>
                    <p>{message.content}</p>
                    {message.webSearchUsed && (
                      <div className="search-meta">
                        <div className="search-heading">WEB SOURCES</div>
                        {message.sources?.map((source, sourceIndex) => (
                          <a className="source-link" href={source.url} target="_blank" rel="noreferrer" key={source.url}>
                            <span className="source-number">{sourceIndex + 1}</span>
                            <span><strong>{source.title}</strong>{source.domain && <small>{source.domain}{source.published_date ? ` · ${source.published_date}` : ""}</small>}</span>
                            <span className="source-arrow">↗</span>
                          </a>
                        ))}
                        {message.searchQueries && message.searchQueries.length > 0 && (
                          <details className="search-queries">
                            <summary>Searches used</summary>
                            <ul>{message.searchQueries.map((query) => <li key={query}>{query}</li>)}</ul>
                          </details>
                        )}
                      </div>
                    )}
                  </div>
                </article>
              ))}
              {busy && <div className="thinking"><span /> Titan is thinking…</div>}
            </div>
          )}
          {error && <div className="error" role="alert">{error}</div>}
        </div>

        <form className="composer" onSubmit={sendMessage}>
          <textarea value={input} onChange={(event) => setInput(event.target.value)} placeholder="Message Titan…" rows={2} disabled={busy} onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); void sendMessage(event as unknown as FormEvent); } }} />
          <div className="composer-bottom">
            <label className="provider-picker">
              <span>Model</span>
              <select value={provider} onChange={(event) => setProvider(event.target.value as Provider)} disabled={busy}>
                <option value="auto">Auto routing</option>
                <option value="gemini">Gemini</option>
                <option value="deepseek">DeepSeek</option>
                <option value="qwen">Qwen</option>
              </select>
            </label>
            <label className={`search-toggle ${webSearch ? "enabled" : ""}`}>
              <input type="checkbox" checked={webSearch} onChange={(event) => setWebSearch(event.target.checked)} disabled={busy} />
              <span>⌕</span> Search the web
            </label>
            <div className="composer-actions">
              <span>Enter to send · Shift + Enter for a new line</span>
              <button type="submit" disabled={!input.trim() || busy}>{busy ? "…" : "Send"}　↑</button>
            </div>
          </div>
        </form>
        <footer className="disclaimer">Titan can make mistakes. Verify important information.</footer>
      </section>
    </main>
  );
}
