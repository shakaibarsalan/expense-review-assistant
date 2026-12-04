import { useState, type FormEvent } from "react";
import { api, ApiError } from "../api";

type Answer = {
  answer: string;
  citations: { id: string; section: string; text: string }[];
  unverified_citations: string[];
  tools_used: { name: string; input: Record<string, unknown> }[];
};

export function AskPolicy() {
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState<Answer | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function ask(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError("");
    try {
      setAnswer(await api.post<Answer>("/api/policy/ask", { question }));
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Failed");
    } finally {
      setBusy(false);
    }
  }

  return (
    <section>
      <h2>Ask about the expense policy</h2>
      <form onSubmit={ask} className="ask">
        <input value={question} onChange={(e) => setQuestion(e.target.value)} placeholder="Can I claim a taxi from home to the airport?" />
        <button disabled={busy || question.trim().length < 5}>{busy ? "Thinking…" : "Ask"}</button>
      </form>
      {error && <p className="error">{error}</p>}
      {answer && (
        <div className="answer">
          <p>{answer.answer}</p>
          <p className="muted small">Looked up: {answer.tools_used.map((t) => `${t.name}(${JSON.stringify(t.input)})`).join(", ") || "nothing"}</p>
          {answer.citations.map((c) => (
            <blockquote key={c.id}><b>[{c.id}] {c.section}</b><br />{c.text}</blockquote>
          ))}
          {answer.unverified_citations.length > 0 && (
            <p className="error small">Cited but not found in the search results: {answer.unverified_citations.join(", ")}</p>
          )}
        </div>
      )}
    </section>
  );
}
