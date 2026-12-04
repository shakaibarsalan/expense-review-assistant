// Turns the backend's JSON schema (GET /api/claims/schema, generated from the
// Pydantic model) into form fields. Pure functions, so they are easy to test.
// The server validates again and has the final word; these checks only save a
// round trip.

export type JsonSchema = {
  type?: string;
  title?: string;
  description?: string;
  enum?: string[];
  format?: string;
  default?: unknown;
  minimum?: number;
  maximum?: number;
  exclusiveMinimum?: number;
  minLength?: number;
  maxLength?: number;
  pattern?: string;
  anyOf?: JsonSchema[];
  properties?: Record<string, JsonSchema>;
  required?: string[];
  "x-ui"?: { widget?: string; labels?: Record<string, string>; showWhen?: Record<string, string[]> };
};

export type FieldKind = "text" | "textarea" | "number" | "integer" | "date" | "select";

export type Field = {
  name: string;
  label: string;
  help?: string;
  kind: FieldKind;
  required: boolean;
  options?: { value: string; label: string }[];
  min?: number;
  max?: number;
  exclusiveMin?: number;
  minLength?: number;
  maxLength?: number;
  pattern?: string;
  showWhen?: Record<string, string[]>;
  defaultValue?: string;
};

export type Values = Record<string, string>;
export type Errors = Record<string, string>;

// Optional fields come through as anyOf [{...}, {type: "null"}].
function unwrap(prop: JsonSchema): JsonSchema {
  if (prop.anyOf) {
    const inner = prop.anyOf.find((s) => s.type !== "null") ?? {};
    return { ...inner, ...prop, anyOf: undefined, type: inner.type };
  }
  return prop;
}

function kindOf(p: JsonSchema): FieldKind {
  if (p.enum) return "select";
  if (p["x-ui"]?.widget === "textarea") return "textarea";
  if (p.format === "date") return "date";
  if (p.type === "integer") return "integer";
  if (p.type === "number") return "number";
  return "text";
}

export function schemaToFields(schema: JsonSchema): Field[] {
  const required = new Set(schema.required ?? []);
  return Object.entries(schema.properties ?? {}).map(([name, raw]) => {
    const p = unwrap(raw);
    const labels = p["x-ui"]?.labels ?? {};
    return {
      name,
      label: p.title ?? name,
      help: p.description,
      kind: kindOf(p),
      required: required.has(name),
      options: p.enum?.map((v) => ({ value: v, label: labels[v] ?? v })),
      min: p.minimum,
      max: p.maximum,
      exclusiveMin: p.exclusiveMinimum,
      minLength: p.minLength,
      maxLength: p.maxLength,
      pattern: p.pattern,
      showWhen: p["x-ui"]?.showWhen,
      defaultValue: p.default == null ? undefined : String(p.default),
    };
  });
}

export function isVisible(field: Field, values: Values): boolean {
  if (!field.showWhen) return true;
  return Object.entries(field.showWhen).every(([other, allowed]) => allowed.includes(values[other] ?? ""));
}

export function initialValues(fields: Field[]): Values {
  return Object.fromEntries(fields.map((f) => [f.name, f.defaultValue ?? ""]));
}

export function validate(fields: Field[], values: Values): Errors {
  const errors: Errors = {};
  for (const f of fields) {
    if (!isVisible(f, values)) continue;
    const v = (values[f.name] ?? "").trim();
    // A conditional field is required whenever it is shown (the server enforces the same rule).
    if (!v) {
      if (f.required || f.showWhen) errors[f.name] = "Required";
      continue;
    }
    if (f.kind === "number" || f.kind === "integer") {
      const n = Number(v);
      if (Number.isNaN(n) || (f.kind === "integer" && !Number.isInteger(n))) errors[f.name] = "Enter a number";
      else if (f.exclusiveMin !== undefined && n <= f.exclusiveMin) errors[f.name] = `Must be more than ${f.exclusiveMin}`;
      else if (f.min !== undefined && n < f.min) errors[f.name] = `Must be at least ${f.min}`;
      else if (f.max !== undefined && n > f.max) errors[f.name] = `Must be at most ${f.max}`;
    } else {
      if (f.minLength !== undefined && v.length < f.minLength) errors[f.name] = `At least ${f.minLength} characters`;
      else if (f.maxLength !== undefined && v.length > f.maxLength) errors[f.name] = `At most ${f.maxLength} characters`;
      else if (f.pattern && !new RegExp(f.pattern).test(v)) errors[f.name] = "Not in the expected format";
    }
  }
  return errors;
}

// Hidden and empty optional fields are left out, so the server's
// extra="forbid" and conditional rules see exactly what the user meant.
export function toPayload(fields: Field[], values: Values): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const f of fields) {
    if (!isVisible(f, values)) continue;
    const v = (values[f.name] ?? "").trim();
    if (!v) continue;
    out[f.name] = f.kind === "number" || f.kind === "integer" ? Number(v) : v;
  }
  return out;
}

// Map a 422 body from the API onto form fields. Errors without a field go under "_form".
export function serverErrors(body: { fields?: { field: string; message: string }[] }, fields: Field[]): Errors {
  const names = new Set(fields.map((f) => f.name));
  const errors: Errors = {};
  for (const e of body.fields ?? []) {
    const key = names.has(e.field) ? e.field : "_form";
    errors[key] = errors[key] ? `${errors[key]}; ${e.message}` : e.message.replace(/^Value error, /, "");
  }
  return errors;
}
