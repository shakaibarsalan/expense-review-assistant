import { useEffect, useState } from "react";
import { api, ApiError, type Claim } from "../api";
import { SchemaForm } from "../components/SchemaForm";
import { serverErrors, schemaToFields, type JsonSchema } from "../schemaForm";

export function NewClaim() {
  const [schema, setSchema] = useState<JsonSchema | null>(null);
  const [created, setCreated] = useState<Claim | null>(null);

  useEffect(() => {
    api.get<JsonSchema>("/api/claims/schema").then(setSchema);
  }, []);

  if (!schema) return <p>Loading the form…</p>;

  async function submit(payload: Record<string, unknown>) {
    try {
      setCreated(await api.post<Claim>("/api/claims", payload));
      return null;
    } catch (e) {
      if (e instanceof ApiError && e.status === 422) return serverErrors(e.body, schemaToFields(schema!));
      return { _form: e instanceof Error ? e.message : "Something went wrong" };
    }
  }

  return (
    <section>
      <h2>New expense claim</h2>
      <p className="muted">This form is built from the API's JSON schema. The server checks it again.</p>
      {created && (
        <p className="ok">
          Claim {created.id} submitted. A reviewer in finance will look at it.
        </p>
      )}
      <SchemaForm schema={schema} submitLabel="Submit claim" onSubmit={submit} />
    </section>
  );
}
