import { useEffect, useState } from "react";
import { api, type Claim } from "../api";

export function MyClaims() {
  const [claims, setClaims] = useState<Claim[] | null>(null);
  useEffect(() => {
    api.get<{ claims: Claim[] }>("/api/claims/mine").then((r) => setClaims(r.claims));
  }, []);
  if (!claims) return <p>Loading…</p>;
  if (!claims.length) return <p className="muted">You haven't submitted any claims yet.</p>;
  return (
    <section>
      <h2>My claims</h2>
      <table>
        <thead>
          <tr><th>Submitted</th><th>Category</th><th>Merchant</th><th className="num">Amount</th><th>Status</th></tr>
        </thead>
        <tbody>
          {claims.map((c) => (
            <tr key={c.id}>
              <td>{new Date(c.submitted_at).toLocaleDateString()}</td>
              <td>{c.claim.category}</td>
              <td>{c.claim.merchant}</td>
              <td className="num">{c.claim.amount} {c.claim.currency}</td>
              <td>{c.status === "pending" ? "With finance" : c.human_decision}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  );
}
