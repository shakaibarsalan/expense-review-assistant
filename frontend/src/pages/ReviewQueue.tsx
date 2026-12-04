import { useCallback, useEffect, useState } from "react";
import { api, ApiError, type Claim } from "../api";

const FLAG_LABELS: Record<string, string> = {
  over_limit: "Over limit",
  missing_receipt: "Missing receipt",
  duplicate_receipt: "Possible duplicate",
  late_submission: "Late",
  personal_expense: "Looks personal",
  category_mismatch: "Wrong category",
  vague_purpose: "Vague purpose",
};

type Queue = { claims: Claim[]; shadow_mode: boolean; ai_enabled: boolean };

function ClaimCard({ c, onDone }: { c: Claim; onDone: () => void }) {
  const [confirmed, setConfirmed] = useState<string[]>(() => c.decision?.flags.map((f) => f.code) ?? []);
  const [note, setNote] = useState("");
  const [error, setError] = useState("");

  async function decide(decision: string) {
    setError("");
    try {
      await api.post(`/api/review/${c.id}/decision`, { decision, confirmed_flags: confirmed, note: note || null });
      onDone();
    } catch (e) {
      setError(e instanceof ApiError ? e.message : "Failed");
    }
  }

  const toggle = (code: string) => setConfirmed((cur) => (cur.includes(code) ? cur.filter((x) => x !== code) : [...cur, code]));

  return (
    <article className={`card p${c.decision?.priority}`}>
      <header>
        <strong>{c.claim.merchant}</strong> · {c.claim.category} · {c.claim.amount} {c.claim.currency}
        {c.claim.currency !== "PKR" && <span className="muted"> (PKR {Number(c.amount_pkr).toLocaleString()})</span>}
        <span className="muted"> · {c.employee_name || c.employee_id} · {c.claim.expense_date}</span>
      </header>
      <p>{c.claim.description}</p>
      <p className="muted">
        Receipt {c.claim.receipt_id ?? "none"}
        {c.claim.attendees ? ` · ${c.claim.attendees} people` : ""}
        {c.claim.nights ? ` · ${c.claim.nights} nights` : ""}
      </p>
      <ul className="flags">
        {c.decision?.flags.map((f) => (
          <li key={f.code + f.source} className={`flag ${f.severity}`}>
            <b>{FLAG_LABELS[f.code] ?? f.code}</b> <span className="tag">{f.source === "ai" ? `AI ${f.score?.toFixed(2)}` : "rule"}</span> {f.reason}
            {f.policy_refs.length > 0 && <span className="muted"> [{f.policy_refs.join(", ")}]</span>}
          </li>
        ))}
        {c.decision && c.decision.flags.length === 0 && <li className="muted">No flags.</li>}
      </ul>
      {c.ai_hidden && <p className="muted small">Shadow mode: the AI's opinion is recorded but hidden until you decide.</p>}
      <fieldset>
        <legend>Which of these apply?</legend>
        {Object.entries(FLAG_LABELS).map(([code, label]) => (
          <label key={code} className="check">
            <input type="checkbox" checked={confirmed.includes(code)} onChange={() => toggle(code)} /> {label}
          </label>
        ))}
      </fieldset>
      <input className="note" placeholder="Note (optional)" value={note} onChange={(e) => setNote(e.target.value)} />
      <div className="actions">
        <button onClick={() => decide("approve")}>Approve</button>
        <button onClick={() => decide("request_info")} className="secondary">Ask for info</button>
        <button onClick={() => decide("reject")} className="danger">Reject</button>
      </div>
      {error && <p className="error">{error}</p>}
    </article>
  );
}

export function ReviewQueue() {
  const [queue, setQueue] = useState<Queue | null>(null);
  const load = useCallback(() => {
    api.get<Queue>("/api/review/queue").then(setQueue);
  }, []);
  useEffect(load, [load]);

  if (!queue) return <p>Loading the queue…</p>;
  return (
    <section>
      <h2>Review queue</h2>
      <p className="muted">
        Most urgent first, then oldest. AI is {queue.ai_enabled ? "on" : "off"}
        {queue.ai_enabled && (queue.shadow_mode ? ", in shadow mode (its flags are hidden)" : ", flags shown as advice")}.
      </p>
      {queue.claims.length === 0 && <p>Nothing waiting.</p>}
      {queue.claims.map((c) => (
        <ClaimCard key={c.id} c={c} onDone={load} />
      ))}
    </section>
  );
}
