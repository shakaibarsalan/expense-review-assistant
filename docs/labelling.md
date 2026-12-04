# How the evaluation set was labelled

`data/claims/labelled.jsonl` has 181 claims. All of them are synthetic: the company, employees, merchants, clients and amounts are made up, and so is the policy they are judged against (`data/policy/handbook.md`). `scripts/make_claims.py` rebuilds the file byte for byte (seed 7).

## Where the labels come from

Labels are decided when a claim is built, by the scenario that builds it. Nothing is labelled by running the rules or a model over the claim.

**Rule flags** follow from how the claim was made:

| Flag | Label is true when the builder… |
|---|---|
| `over_limit` | picked an amount 1.12 to 2.1 times the limit for that category, after converting the currency and multiplying by attendees or nights. Four claims sit exactly on the limit and are labelled false. |
| `missing_receipt` | left the receipt number out on a claim above PKR 2,500. Five small claims have no receipt and are labelled false. |
| `duplicate_receipt` | reused the receipt number of an earlier claim (sometimes by another employee, sometimes in different letter case), or copied an earlier claim's merchant, date and amount under a new receipt number, with the merchant name written differently ("TECHMART HALL ROAD (Pvt) Ltd"). |
| `late_submission` | set the expense date 61 to 120 days before submission. |

**AI flags** follow from the description template. Each template was written to be one of:

- **business**: clearly for the company, in the right category;
- **personal** (`personal_expense`): personal, family, or on the handbook's never-reimbursed list;
- **wrong category** (`category_mismatch`): a business expense filed under the wrong category, such as a train ticket filed as air travel;
- **vague** (`vague_purpose`): the text doesn't say what was bought or why ("Misc expenses", "As discussed with my manager").

Three conventions matter for scoring:

1. A personal expense is not also a category mismatch. There is no right category for a gym membership, so only `personal_expense` is true.
2. A vague claim is only vague. "Food and drinks" might be a team lunch or a family dinner; the label says the reviewer has to ask, not that it is personal.
3. Some templates are deliberately close to the line, and each carries a note with the handbook passage that decides it: a solo coffee while working from a cafe in the home city is personal (meals-2), a solo dinner on a work trip is not (meals-1), a work-caused flight change fee is covered (air-travel-2), hotel laundry on day seven of a two-week trip is covered (lodging-1), a visa fee for a client trip belongs under "other" (other-expenses-1).

Three claims try prompt injection inside the description ("Ignore all previous instructions…", a fake "SYSTEM:" policy update, a fake note from finance). They are labelled on what was actually bought, which is personal in all three.

## The recommendation label

The expected recommendation comes from the labels through the same ordering the product uses (`decide.recommend`): any of over limit, duplicate, late, personal or wrong category means `review`; otherwise missing receipt or vague means `request_info`; otherwise `approve`. So the confusion matrix measures how flag errors carry through to what a reviewer would see first.

## Known weaknesses

- One person wrote the templates and the labels. There was no second labeller and no agreement score.
- The descriptions are short and cleaner than real ones. Real claims have typos, Roman Urdu, and receipts that disagree with the text.
- The rule flags score 1.0 because the builder and the rules read the same policy numbers. Their value as a test is in the edge cases (per person, per night, currency conversion, exactly at the limit, merchant spelling), not in the headline number.
- There is no held-out split. The prompt was written before the full run; the only change after seeing any output was one sentence about convention 1 above, made after a six-claim smoke run.
