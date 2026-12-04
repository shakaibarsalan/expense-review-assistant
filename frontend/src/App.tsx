import { useEffect, useState } from "react";
import { api, loadMe, type User } from "./api";
import { AskPolicy } from "./pages/AskPolicy";
import { MyClaims } from "./pages/MyClaims";
import { NewClaim } from "./pages/NewClaim";
import { ReviewQueue } from "./pages/ReviewQueue";
import { ShadowStats } from "./pages/ShadowStats";

type Tab = "new" | "mine" | "ask" | "queue" | "shadow";

export function App() {
  const [user, setUser] = useState<User | null | undefined>(undefined);
  const [tab, setTab] = useState<Tab>("new");

  useEffect(() => {
    loadMe().then(setUser).catch(() => setUser(null));
  }, []);

  if (user === undefined) return <main><p>Loading…</p></main>;
  if (user === null) {
    return (
      <main className="signin">
        <h1>Expense review</h1>
        <p>Sign in with your company account.</p>
        <a className="button" href="/auth/login">Sign in</a>
      </main>
    );
  }

  const reviewer = user.roles.includes("reviewer");
  const tabs: [Tab, string][] = [["new", "New claim"], ["mine", "My claims"], ["ask", "Ask the policy"]];
  if (reviewer) tabs.push(["queue", "Review queue"], ["shadow", "Shadow mode"]);

  async function logout() {
    const r = await api.post<{ end_session_endpoint: string | null }>("/auth/logout", {});
    window.location.href = r.end_session_endpoint ?? "/";
  }

  return (
    <main>
      <nav>
        <span className="brand">Expense review</span>
        {tabs.map(([key, label]) => (
          <button key={key} className={tab === key ? "tab active" : "tab"} onClick={() => setTab(key)}>{label}</button>
        ))}
        <span className="who">{user.name} <button className="link" onClick={logout}>Sign out</button></span>
      </nav>
      {tab === "new" && <NewClaim />}
      {tab === "mine" && <MyClaims />}
      {tab === "ask" && <AskPolicy />}
      {tab === "queue" && reviewer && <ReviewQueue />}
      {tab === "shadow" && reviewer && <ShadowStats user={user} />}
    </main>
  );
}
