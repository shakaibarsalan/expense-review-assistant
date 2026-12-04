// Thin fetch wrapper. The session lives in an HttpOnly cookie; writes also
// send the CSRF token that /auth/me returns.

let csrfToken = "";

export class ApiError extends Error {
  constructor(public status: number, public body: any) {
    super(body?.message ?? `HTTP ${status}`);
  }
}

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  const headers: Record<string, string> = { Accept: "application/json" };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  if (method !== "GET") headers["X-CSRF-Token"] = csrfToken;
  const resp = await fetch(path, { method, headers, credentials: "same-origin", body: body === undefined ? undefined : JSON.stringify(body) });
  const data = resp.headers.get("content-type")?.includes("json") ? await resp.json() : null;
  if (!resp.ok) throw new ApiError(resp.status, data);
  return data as T;
}

export const api = {
  get: <T>(path: string) => request<T>("GET", path),
  post: <T>(path: string, body: unknown) => request<T>("POST", path, body),
  put: <T>(path: string, body: unknown) => request<T>("PUT", path, body),
};

export type User = { sub: string; name: string; email: string; roles: string[] };

export async function loadMe(): Promise<User | null> {
  try {
    const me = await api.get<{ user: User; csrf_token: string }>("/auth/me");
    csrfToken = me.csrf_token;
    return me.user;
  } catch (e) {
    if (e instanceof ApiError && e.status === 401) return null;
    throw e;
  }
}

export type Flag = {
  code: string;
  source: "rule" | "ai";
  severity: "high" | "medium" | "low";
  reason: string;
  score: number | null;
  policy_refs: string[];
};

export type Claim = {
  id: string;
  employee_id: string;
  employee_name: string;
  submitted_at: string;
  status: "pending" | "decided";
  amount_pkr: string;
  claim: {
    category: string;
    amount: string;
    currency: string;
    expense_date: string;
    merchant: string;
    description: string;
    attendees: number | null;
    nights: number | null;
    receipt_id: string | null;
  };
  decision?: { recommendation: string; flags: Flag[]; priority: number; ai_status: string };
  ai_hidden?: boolean;
  human_decision: string | null;
};
