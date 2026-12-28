"use client";

import { FormEvent, useState } from "react";

type Message = { role: "user" | "assistant"; content: string };

const API_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function sendMessage(event: FormEvent) {
    event.preventDefault();
    const content = input.trim();
    if (!content || busy) return;

    const next = [...messages, { role: "user" as const, content }];
    setMessages(next);
    setInput("");
    setError("");
    setBusy(true);

    try {
      const response = await fetch(`${API_URL}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: next })
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Titan could not respond.");
      setMessages([...next, { role: "assistant", content: data.reply }]);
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
          <span className="version">FOUNDATION · v0.1</span>
        </header>

        <div className="conversation">
          {messages.length === 0 ? (
            <div className="welcome">
              <div className="welcome-symbol">✦</div>
              <p className="eyebrow">YOUR AI ASSISTANT</p>
              <h2>Think bigger.<br /><span>Get things done.</span></h2>
              <p className="welcome-copy">Ask a question, explore an idea, or start working through a problem with Titan.</p>
              <div className="suggestions">
                {["Explain a difficult concept from first principles", "Help me plan a research project", "Break a complex task into steps"].map((item) => (
                  <button key={item} onClick={() => setInput(item)}>{item}<span>↗</span></button>
                ))}
              </div>
            </div>
          ) : (
            <div className="messages">
              {messages.map((message, index) => (
                <article className={`message ${message.role}`} key={index}>
                  <div className="avatar">{message.role === "assistant" ? "T" : "Y"}</div>
                  <div><div className="message-role">{message.role === "assistant" ? "TITAN" : "YOU"}</div><p>{message.content}</p></div>
                </article>
              ))}
              {busy && <div className="thinking"><span /> Titan is thinking…</div>}
            </div>
          )}
          {error && <div className="error" role="alert">{error}</div>}
        </div>

        <form className="composer" onSubmit={sendMessage}>
          <textarea value={input} onChange={(event) => setInput(event.target.value)} placeholder="Message Titan…" rows={2} disabled={busy} onKeyDown={(event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); void sendMessage(event as unknown as FormEvent); } }} />
          <div className="composer-bottom"><span>Enter to send · Shift + Enter for a new line</span><button type="submit" disabled={!input.trim() || busy}>{busy ? "…" : "Send"}　↑</button></div>
        </form>
        <footer className="disclaimer">Titan can make mistakes. Verify important information.</footer>
      </section>
    </main>
  );
}
