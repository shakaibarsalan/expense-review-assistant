import { describe, expect, it } from "vitest";
import { initialValues, isVisible, schemaToFields, serverErrors, toPayload, validate, type JsonSchema } from "./schemaForm";

// Trimmed copy of what GET /api/claims/schema returns.
const schema: JsonSchema = {
  type: "object",
  required: ["category", "amount", "description"],
  properties: {
    category: { title: "Category", enum: ["meals", "lodging", "software"], "x-ui": { labels: { meals: "Meals (travel or team)" } } },
    amount: { title: "Amount", type: "number", exclusiveMinimum: 0, maximum: 10000000 },
    currency: { title: "Currency", enum: ["PKR", "USD"], default: "PKR" },
    description: { title: "Business purpose", type: "string", minLength: 10, "x-ui": { widget: "textarea" } },
    attendees: {
      title: "Number of people",
      anyOf: [{ type: "integer", minimum: 1, maximum: 200 }, { type: "null" }],
      "x-ui": { showWhen: { category: ["meals"] } },
    },
    receipt_id: { title: "Receipt number", anyOf: [{ type: "string", pattern: "^[A-Za-z0-9-]{4,40}$" }, { type: "null" }] },
  },
};

const fields = schemaToFields(schema);
const byName = Object.fromEntries(fields.map((f) => [f.name, f]));

describe("schemaToFields", () => {
  it("maps types to widgets", () => {
    expect(byName.category.kind).toBe("select");
    expect(byName.category.options?.[0]).toEqual({ value: "meals", label: "Meals (travel or team)" });
    expect(byName.amount.kind).toBe("number");
    expect(byName.description.kind).toBe("textarea");
    expect(byName.attendees.kind).toBe("integer");
    expect(byName.attendees.min).toBe(1);
    expect(byName.receipt_id.pattern).toBe("^[A-Za-z0-9-]{4,40}$");
  });

  it("uses schema defaults", () => {
    expect(initialValues(fields).currency).toBe("PKR");
  });
});

describe("conditional fields", () => {
  it("shows attendees only for meals", () => {
    expect(isVisible(byName.attendees, { category: "meals" })).toBe(true);
    expect(isVisible(byName.attendees, { category: "software" })).toBe(false);
  });

  it("requires a shown conditional field and drops a hidden one from the payload", () => {
    const values = { category: "meals", amount: "5000", currency: "PKR", description: "Team lunch for the release", attendees: "", receipt_id: "" };
    expect(validate(fields, values).attendees).toBe("Required");
    const software = { ...values, category: "software", attendees: "4" };
    expect(validate(fields, software)).toEqual({});
    expect(toPayload(fields, software)).toEqual({ category: "software", amount: 5000, currency: "PKR", description: "Team lunch for the release" });
  });
});

describe("validate", () => {
  it("checks numbers, lengths and patterns", () => {
    const errors = validate(fields, { category: "lodging", amount: "0", description: "short", receipt_id: "x" });
    expect(errors.amount).toBe("Must be more than 0");
    expect(errors.description).toBe("At least 10 characters");
    expect(errors.receipt_id).toBe("Not in the expected format");
  });
});

describe("serverErrors", () => {
  it("puts field errors on fields and the rest on the form", () => {
    const errors = serverErrors(
      { fields: [{ field: "amount", message: "Input should be greater than 0" }, { field: "__root__", message: "Value error, attendees is required" }] },
      fields,
    );
    expect(errors.amount).toBe("Input should be greater than 0");
    expect(errors._form).toBe("attendees is required");
  });
});
