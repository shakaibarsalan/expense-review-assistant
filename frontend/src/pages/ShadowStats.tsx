import { useEffect, useState } from "react";
import { api, type User } from "../api";

type FlagStats = { tp: number; fp: number; fn: number; tn: number; precision: number | null; recall: number | null; agreement: number | null; source: string };
type Bucket = { model: string; prompt_version: string; decided: number; flags: Record<string, FlagStats>; outcomes: Record<string, number> };
type Settings = { ai_enabled: boolean; shadow_mode: boolean; model: string | null; prompt_version: string; updated_by: string | null; updated_at: string | null; thresholds: Record<string, number> };

const pct = (x: number | null) => (x === null ? "–" : `${Math.round(x * 100)}%`);

// Outcome keys look like "review_reject" or "request_info_approve": AI recommendation, then reviewer decision.
function outcomeLabel(key: string): string {
  const ai = ["request_info", "approve", "review"].find((r) => key.startsWith(`${r}_`)) ?? key;
  const human = key.slice(ai.length + 1);
  return `AI said ${ai.replace("_", " ")}, reviewer chose ${human.replace("_", " ")}`;
}

export function ShadowStats({ user }: { user: User }) {
  const [data, setData] = useState<{ settings: Settings; stats: Bucket[] } | null>(null);
  const load = () => api.get<{ settings: Settings; stats: Bucket[] }>("/api/admin/shadow-stats").then(setData);
  useEffect(() => {
    load();
  }, []);

  async function update(change: Partial<Pick<Settings, "ai_enabled" | "shadow_mode">>) {
    await api.put("/api/admin/ai", change);
    load();
  }

  if (!data) return <p>Loading…</p>;
  const { settings, stats } = data;
  const isAdmin = user.roles.includes("admin");
  return (
    <section>
      <h2>Shadow mode</h2>
      <p className="muted">
        While shadow mode is on, the AI's verdict on each claim is stored but hidden from reviewers. When a reviewer decides,
        the two are compared here. Look at these numbers before showing the AI's flags to reviewers.
      </p>
      <div className="switches">
        <div>AI: <b>{settings.ai_enabled ? "on" : "off (rules only)"}</b> {isAdmin && <button onClick={() => update({ ai_enabled: !settings.ai_enabled })} className={settings.ai_enabled ? "danger" : ""}>{settings.ai_enabled ? "Kill switch: turn AI off" : "Turn AI on"}</button>}</div>
        <div>Shadow mode: <b>{settings.shadow_mode ? "on" : "off"}</b> {isAdmin && <button className="secondary" onClick={() => update({ shadow_mode: !settings.shadow_mode })}>{settings.shadow_mode ? "Show AI flags to reviewers" : "Back to shadow mode"}</button>}</div>
        <div className="muted small">Model {settings.model ?? "none"}, prompt {settings.prompt_version}{settings.updated_by && `, last changed by ${settings.updated_by}`}</div>
      </div>
      {stats.length === 0 && <p>No decided claims with an AI verdict yet.</p>}
      {stats.map((b) => (
        <div key={b.model + b.prompt_version}>
          <h3>{b.model} · {b.prompt_version} · {b.decided} decided</h3>
          <table>
            <thead>
              <tr><th>Flag</th><th>Source</th><th className="num">Both</th><th className="num">Only AI</th><th className="num">Only reviewer</th><th className="num">Precision</th><th className="num">Recall</th><th className="num">Agreement</th></tr>
            </thead>
            <tbody>
              {Object.entries(b.flags).map(([code, f]) => (
                <tr key={code}>
                  <td>{code}</td><td>{f.source}</td><td className="num">{f.tp}</td><td className="num">{f.fp}</td><td className="num">{f.fn}</td>
                  <td className="num">{pct(f.precision)}</td><td className="num">{pct(f.recall)}</td><td className="num">{pct(f.agreement)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">
            {Object.entries(b.outcomes).map(([k, v]) => `${outcomeLabel(k)}: ${v}`).join("; ") || "No outcomes yet."}
          </p>
        </div>
      ))}
    </section>
  );
}
