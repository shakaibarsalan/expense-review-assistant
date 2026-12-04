import { useMemo, useState, type FormEvent } from "react";
import { initialValues, isVisible, schemaToFields, toPayload, validate, type Errors, type JsonSchema, type Values } from "../schemaForm";

type Props = {
  schema: JsonSchema;
  submitLabel: string;
  onSubmit: (payload: Record<string, unknown>) => Promise<Errors | null>;
};

export function SchemaForm({ schema, submitLabel, onSubmit }: Props) {
  const fields = useMemo(() => schemaToFields(schema), [schema]);
  const [values, setValues] = useState<Values>(() => initialValues(fields));
  const [errors, setErrors] = useState<Errors>({});
  const [busy, setBusy] = useState(false);

  async function handle(e: FormEvent) {
    e.preventDefault();
    const local = validate(fields, values);
    setErrors(local);
    if (Object.keys(local).length) return;
    setBusy(true);
    try {
      const fromServer = await onSubmit(toPayload(fields, values));
      if (fromServer) setErrors(fromServer);
      else setValues(initialValues(fields));
    } finally {
      setBusy(false);
    }
  }

  return (
    <form onSubmit={handle} noValidate className="form">
      {errors._form && <p className="error">{errors._form}</p>}
      {fields.filter((f) => isVisible(f, values)).map((f) => {
        const id = `f-${f.name}`;
        const common = {
          id,
          name: f.name,
          value: values[f.name] ?? "",
          "aria-invalid": Boolean(errors[f.name]),
          onChange: (ev: { target: { value: string } }) => setValues((v) => ({ ...v, [f.name]: ev.target.value })),
        };
        return (
          <div className="field" key={f.name}>
            <label htmlFor={id}>
              {f.label}
              {(f.required || f.showWhen) && <span className="req"> *</span>}
            </label>
            {f.kind === "select" ? (
              <select {...common}>
                <option value="">Choose…</option>
                {f.options?.map((o) => (
                  <option key={o.value} value={o.value}>{o.label}</option>
                ))}
              </select>
            ) : f.kind === "textarea" ? (
              <textarea {...common} rows={3} maxLength={f.maxLength} />
            ) : (
              <input
                {...common}
                type={f.kind === "date" ? "date" : f.kind === "text" ? "text" : "number"}
                step={f.kind === "integer" ? 1 : f.kind === "number" ? "0.01" : undefined}
                maxLength={f.maxLength}
              />
            )}
            {f.help && <small className="help">{f.help}</small>}
            {errors[f.name] && <small className="error">{errors[f.name]}</small>}
          </div>
        );
      })}
      <button type="submit" disabled={busy}>{busy ? "Sending…" : submitLabel}</button>
    </form>
  );
}
