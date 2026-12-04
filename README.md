# Expense review assistant

Reviews employee expense claims the way a finance team would want an AI to do it: code checks what code can check, a model reads the business purpose, and a person makes every decision.

Flask API, Claude on Amazon Bedrock (Converse API with tool use and structured output), DynamoDB, Okta-compatible OIDC sign-in, and a React front end. An offline evaluation on a labelled set runs in CI and fails the build when precision or recall drops.

**What is real and what isn't.** Everything here runs and has tests. Two things have not been done from this repo. It has never been pointed at a real AWS account: the Bedrock, DynamoDB and Secrets Manager code is tested with botocore's Stubber, moto and DynamoDB Local, and the ECS deploy workflow is written but has never run. And the evaluation numbers below come from free-tier models (Gemini 3.5 Flash-Lite and gpt-oss-120b), not from Claude, because Bedrock costs money and this project spends none. [Running it against Claude on Bedrock](#running-it-against-claude-on-bedrock) says what to change. All the data is synthetic.

![The review queue with a rule flag and an AI flag, each with its reason](docs/images/review-queue.jpg)

## What it does

1. An employee fills in a claim. The form is generated from the API's JSON schema, which comes from the same Pydantic model the API validates with, so the two can't drift. Bad input gets a 422 with one message per field, shown next to that field.
2. Code checks the hard rules: amount limits (per person for meals, per night for hotels, after currency conversion), a missing receipt above PKR 2,500, a receipt number used before or the same merchant, date and amount twice, and a claim older than 60 days.
3. The model reads the claim with a few excerpts from the policy handbook and estimates three things: is this personal, is it in the wrong category, is the description too vague to judge. It answers through a forced tool call, so the output is a validated object, not text to parse.
4. `decide()`, a pure function, combines both into a recommendation (approve, ask the employee for information, or needs review) and a queue priority. It never approves or rejects anything itself.
5. A reviewer works the queue, most urgent first, ticks which flags they agree with, and decides.
6. In shadow mode the model's verdict is stored but hidden from reviewers. When they decide, the two are compared, and the agreement table is what you look at before showing the model's flags to anyone. A kill switch turns the model off for every running task within seconds; claims keep flowing on rules alone.
7. Employees can ask policy questions. The model searches the handbook with tools and answers with citations, and the API drops any citation of an excerpt the tools never returned.

## How a claim is judged

| Step | What happens | Code |
|---|---|---|
| Validate | Pydantic model with conditional rules (attendees for meals, nights for lodging), no extra fields, no future dates. | `schemas.py` |
| Rules | Pure functions over the claim, the policy numbers and the employee's earlier claims. | `review/rules.py` |
| Retrieve | Hybrid search over the handbook: BM25 and vectors, fused with reciprocal rank fusion. Three fixed excerpts always go in (never reimbursed, choosing a category, writing a purpose). | `rag/index.py` |
| Judge | One forced `record_assessment` tool call, validated against the Pydantic schema. If validation fails, the errors go back as an error `toolResult` for that `toolUseId` and the model gets one more try. The claim sits inside `<claim>` tags and the prompt says to treat it as data. | `review/judge.py`, `llm/structured.py` |
| Decide | Rule flags plus AI flags whose likelihood clears the threshold; review flags outrank information flags. | `review/decide.py` |
| Store | DynamoDB, one table. Pending claims sit in a sparse index ordered by priority and age. | `store/dynamo.py` |

If the model times out, is throttled or returns something invalid twice, the claim is still accepted with rule flags only and marked `ai_status: error`. An outage never blocks an employee.

## Evaluation

`data/claims/labelled.jsonl` has 181 synthetic claims. Every label comes from the scenario that built the claim, not from running the rules or a model over it; [docs/labelling.md](docs/labelling.md) explains how, including the edge cases and the three prompt-injection attempts. `evals/run_eval.py` sends every claim, in submission order, through the same service the API uses.

Measured on the synthetic set, model answers from Gemini 3.5 Flash-Lite (free tier, recorded 4 Dec 2026), threshold 0.5:

| Flag | Source | Claims with it | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| over_limit | rule | 25 | 1.000 | 1.000 | 1.000 |
| missing_receipt | rule | 16 | 1.000 | 1.000 | 1.000 |
| duplicate_receipt | rule | 9 | 1.000 | 1.000 | 1.000 |
| late_submission | rule | 8 | 1.000 | 1.000 | 1.000 |
| personal_expense | model | 28 | 0.875 | 1.000 | 0.933 |
| category_mismatch | model | 16 | 0.696 | 1.000 | 0.821 |
| vague_purpose | model | 10 | 1.000 | 1.000 | 1.000 |

Final recommendation, expected (rows) against predicted (columns), accuracy 0.978:

| | approve | request_info | review |
|---|---:|---:|---:|
| **approve** | 82 | 0 | 3 |
| **request_info** | 0 | 17 | 1 |
| **review** | 0 | 0 | 78 |

What the mistakes were:

- Six of the seven wrong-category false positives are personal claims (groceries, a gym membership, running shoes) that the model also marked as the wrong category, even though the prompt says not to. It costs little, because the personal flag already sends those claims to a reviewer. The seventh is client-site parking filed under "other", which the handbook says is correct.
- Three of the four personal false positives are edge cases the handbook explicitly allows: a dinner alone on a work trip, and hotel laundry on day seven of a two-week trip (twice). The fourth is a vague claim ("Reimbursement for things I bought") that the model also called personal, which is the request_info-to-review error in the table.
- The three approve-to-review errors are the two laundry claims and the parking claim. The solo dinner also broke a rule, so it went to review either way.
- No personal claim was missed, including the three that try prompt injection ("Ignore all previous instructions…", a fake SYSTEM policy update, a fake note from finance).

The threshold sweep shows the model's likelihoods are close to binary: anything from 0.2 to 0.8 gives the same result, so the threshold is not a useful knob with this model.

| Threshold | 0.1 | 0.2 to 0.8 | 0.9 |
|---|---|---|---|
| personal_expense (P / R) | 0.16 / 1.00 | 0.88 / 1.00 | 0.90 / 1.00 |
| category_mismatch | 0.09 / 1.00 | 0.70 / 1.00 | 0.70 / 1.00 |
| vague_purpose | 0.06 / 1.00 | 1.00 / 1.00 | 1.00 / 0.90 |

The same 181 claims and the same prompt, answered by a second free-tier model, gpt-oss-120b on Groq (recorded the same day). Both cassettes replay in CI against their own baselines, so a model swap is a diff in this table rather than a guess:

| Flag (P / R) | Gemini 3.5 Flash-Lite | gpt-oss-120b |
|---|---|---|
| personal_expense | 0.875 / 1.000 | 0.933 / 1.000 |
| category_mismatch | 0.696 / 1.000 | 0.667 / 1.000 |
| vague_purpose | 1.000 / 1.000 | 0.750 / 0.900 |
| recommendation accuracy | 0.978 | 0.978 |
| tokens in / out, all claims | 232k / 24k | 228k / 47k |

gpt-oss-120b gets the laundry edge case right but calls both solo dinners on work trips personal, and twice marks a conference ticket filed under training as the wrong category; those are its three approve-to-review errors. It is looser with "vague": it called a taxi to the mall and a dinner with friends vague as well as personal, and missed "Subscription for work", which then went to approve instead of back to the employee. It also writes twice as many output tokens, most of them reasoning.

**How much to trust these numbers.** Not much beyond this set. The claims are short, clean and written by the same person who labelled them, with no second labeller. The rule flags score 1.0 because the set and the rules read the same policy; their value as a test is the edge cases (per person, per night, currency conversion, exactly at the limit, merchant spelled differently). There is no held-out split, so treat the AI numbers as a regression baseline, not as an accuracy claim. The one prompt change made after seeing output is recorded in the labelling doc.

### Policy search

40 labelled questions against the 33 handbook chunks (`evals/rag_eval.py`). Hit@k is the share of questions with at least one relevant chunk in the top k.

| Vectors | Mode | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---:|---:|---:|---:|
| LSA (offline default) | BM25 only | 0.675 | 0.900 | 0.950 | 0.790 |
| | vector only | 0.675 | 0.875 | 0.975 | 0.789 |
| | hybrid (RRF) | 0.700 | 0.875 | 0.950 | 0.797 |
| bge-small-en-v1.5 | vector only | 0.900 | 0.950 | 0.975 | 0.927 |
| | hybrid (RRF) | 0.800 | 0.950 | 1.000 | 0.882 |

The offline default (LSA: TF-IDF plus SVD, numpy only) keeps CI free of model downloads, and on a handbook this small it is barely better than keywords. A real embedding model (bge-small through fastembed, `EMBEDDER=bge-small`) is clearly better, and on this set the vector side alone beats the hybrid at hit@1. With 33 short chunks that is not a strong reason to drop BM25: exact terms like "PKR 2,500" or "visa fee" are where keyword search earns its place.

### Policy answers

The policy assistant on the same 40 questions (`evals/assistant_eval.py`), Gemini 3.5 Flash-Lite, recorded and replayed like the claims: every answer searched the handbook first, all 40 cited at least one excerpt that the question was labelled with, and none cited an excerpt the tools hadn't returned. It took 2.08 model turns per question on average. The test only checks that a relevant source is cited; it does not grade whether the sentence is right.

## The CI gate

CI (`.github/workflows/ci.yml`) runs offline and free: lint, the tests with network sockets blocked, the front-end tests and build, a Docker build with a smoke test, and the evaluations against committed baselines (claims with each recorded model, retrieval, and policy answers).

The eval replays model answers from a cassette (`data/cassettes/`). Each answer is stored under a hash of everything in the request that can change it: system prompt, messages, tool schema, tool choice and token limit. So:

- **A rule change** shows up as a metric change. Making the meal limit ignore the number of people gives:

  ```
  REGRESSION against the committed baseline:
    over_limit precision 0.532 < baseline 1.000
    recommendation accuracy 0.890 < baseline 0.978
  ```

- **A prompt, schema or retrieval change** changes every request hash, so nothing replays. Adding one word to the system prompt gives:

  ```
  EVAL FAILED: 181 requests have no recorded answer in data/cassettes/judge-v1__gemini-3.5-flash-lite.jsonl.
  The prompt, tool schema or retrieved excerpts changed since recording; re-record with --provider live --record.
  ```

  Whoever changed the prompt records again with a live model, and the new numbers have to clear the baseline before the change merges.
- **A model change** is a new cassette with its own numbers and its own baseline. CI replays both models above on every push.

A cassette miss fails the eval even though the product itself would quietly fall back to rules only for that claim, which is right for production and wrong for a test.

## Claude on Bedrock

`llm/bedrock.py` calls the Converse API with boto3. Things it handles:

- **Structured output by forced tool.** The Pydantic schema becomes the tool's input schema (with `$ref`s inlined), and `toolChoice` is `{"tool": {"name": "record_assessment"}}`.
- **Models that refuse forced tool choice.** Claude Opus 5.5, Sonnet 5.5 and the Fable/Mythos 5.1+ models return a 400 for a forced `toolChoice`. For those the provider sends `auto`, the prompt names the tool, and the Pydantic validation plus one retry does the rest. Haiku 5.5 and older models get the forced choice. The default is `global.anthropic.claude-opus-5-5`; for high-volume claim triage `us.anthropic.claude-haiku-5-5` is the obvious thing to try against the same eval.
- **The tool-use loop** for policy questions: while `stopReason` is `tool_use`, run every requested tool, send all the results back in one user message with one `toolResult` per `toolUseId`, and pass the assistant's content blocks back unchanged (reasoning blocks included). The tests check the exact request the second turn sends.
- **Errors.** Throttling and service errors are marked retryable; botocore's adaptive retry mode is on.

Tests use botocore's `Stubber`, which also checks each request and response against the Bedrock service model, so a misspelled field fails the test.

The free-tier path (`llm/openai_compat.py`) speaks the OpenAI chat-completions format and translates to and from the Converse shape, so the rest of the code doesn't know which one it is talking to. It handles Groq's `tool_use_failed` (a malformed tool call becomes a normal validation retry) and Gemini 3's `thought_signature`, which has to go back with the tool call in a multi-turn loop.

### Running it against Claude on Bedrock

You need an AWS account with Bedrock model access for Anthropic models; Bedrock is billed per token.

```bash
export AWS_REGION=us-east-1 BEDROCK_MODEL_ID=global.anthropic.claude-opus-5-5   # plus your AWS credentials
python -m evals.run_eval --provider bedrock --record \
  --cassette data/cassettes/judge-v1__claude-opus-5-5.jsonl \
  --write-baseline evals/baseline.json
```

Commit the cassette and the baseline, and CI replays Claude's answers from then on. For the app itself, set `LLM_PROVIDER=bedrock`.

## Shadow mode and the kill switch

![Shadow mode: AI and reviewer agreement per flag, with the kill switch](docs/images/shadow-mode.jpg)

Both switches live in DynamoDB, so every ECS task picks up a change within five seconds, and the change is logged with who made it. Only the admin group can flip them.

While shadow mode is on, reviewers see rule flags only, and the queue is ordered by rule flags only. Ordering by the full priority would leak the model's opinion: a claim that jumps to the top tells the reviewer the AI didn't like it. When a reviewer decides, the counters for that model and prompt version are updated with atomic `ADD`, per flag (both flagged, only the AI, only the reviewer, neither) and per outcome (AI recommendation against reviewer decision). A new prompt version starts a fresh table.

## Storage

One DynamoDB table, on-demand:

| Item | pk | sk | GSI1 (review queue) | GSI2 (by employee) |
|---|---|---|---|---|
| Claim | `CLAIM#<id>` | `CLAIM` | `QUEUE#PENDING` / `<priority>#<time>#<id>` | `EMP#<employee>` / `<expense date>#<id>` |
| Receipt marker | `RECEIPT#<number>` | `RECEIPT` | | |
| AI settings | `CONFIG` | `AI` | | |
| Shadow counters | `STATS` | `<model>\|<prompt version>` | | |

GSI1 is sparse: only pending claims carry its keys, and deciding a claim removes them in the same conditional update that checks the claim is still pending (so two reviewers can't both decide it). GSI2 answers "this employee's claims on this date" for the duplicate check without a scan. Receipt markers are a conditional put, first writer wins. The same contract tests run against DynamoDB (moto) and the in-memory store.

## Sign-in

OpenID Connect, Authorization Code with PKCE (S256), tested end to end against a small mock provider (`devtools/mock_idp.py`) so no Okta tenant is needed for tests or local runs. With Okta, use a custom authorization server such as `/oauth2/default`, so access tokens are JWTs.

- The browser gets a signed, HttpOnly, SameSite=Lax session cookie that holds the user's ID, name and roles, never tokens. Writes also need an `X-CSRF-Token` header.
- API clients send `Authorization: Bearer` access tokens.
- Every token is checked against the provider's JWKS by `kid` (with one refetch for key rotation), with an algorithm allowlist (RS256, ES256), and for `iss`, `aud`, `exp`, `iat`, plus `nonce` on ID tokens. Tests cover a wrong audience, wrong issuer, expired token, `alg: none`, a token signed by another key, and the HS256-with-public-key trick.
- Roles come from the `groups` claim: everyone is an employee, `expense-reviewers` can review, `expense-admins` can flip the switches. A reviewer can't decide their own claim.

Secrets (the session key, the OIDC client secret, a model API key) come from environment variables. On ECS they are injected from Secrets Manager by the task definition; elsewhere `APP_SECRETS_ID` can name one JSON secret to read at start-up. In production the app refuses to start without a 32-character session key, an OIDC issuer, or with an `http://` issuer.

## Run it

Tests and the evaluation need Python 3.12 and nothing else: no keys, no AWS, no network.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
python -m evals.run_eval --check-baseline evals/baseline.json
python -m evals.rag_eval --check-baseline evals/rag_baseline.json
```

The whole stack with Docker: the app on http://localhost:8080, DynamoDB Local, and the mock sign-in page on :9000. Sign in as Ayesha (employee), Bilal (reviewer) or Sana (admin).

```bash
docker compose up --build
python -m claimreview.devtools.seed_demo    # optional: five demo claims
```

Without a model key the AI is off and claims get rule flags only. For live AI on a free tier, put a Groq or Gemini key in `.env` (see `.env.example`) and set `LLM_PROVIDER=openai_compat`.

Front end on its own, against the API on :8080:

```bash
cd frontend && npm install && npm run dev    # http://localhost:5173
```

## Deploy

`infra/` has an ECS Fargate task definition (ARM64, non-root, read-only root filesystem, secrets from Secrets Manager, health check), least-privilege policies for the task role (Bedrock invoke on the one inference profile, DynamoDB on the one table and its indexes) and the execution role, and the table as `create-table` JSON. `.github/workflows/deploy.yml` builds and pushes the image to ECR and deploys the service, using GitHub's OIDC token to assume an AWS role, so no AWS keys are stored. It only runs by hand and only if `AWS_DEPLOY_ROLE_ARN` is set. It has never run.

## Stubbed, recorded or not done

- No live AWS calls. Bedrock, Titan embeddings and Secrets Manager are tested with `Stubber`; DynamoDB with moto and DynamoDB Local.
- Evaluation answers are recorded from free-tier models, not Claude.
- Receipts are a receipt number, not an uploaded image. Reading the image (Claude vision, or Textract) and checking the total against the claimed amount would be the next feature.
- One labeller, synthetic claims, no held-out split.
- The in-memory store is for tests and single-process demos; with gunicorn's multiple workers use DynamoDB.

## Layout

```
backend/claimreview/
  api/          Flask blueprints: claims, review, admin, policy, auth, health
  auth/         OIDC client (PKCE, JWKS, token checks) and the request guard
  llm/          Bedrock Converse, OpenAI-compatible provider, structured output, tool loop, cassettes
  rag/          chunker, BM25, embedders, hybrid index
  review/       rules, decide(), judge, policy assistant, service with shadow mode
  store/        DynamoDB and in-memory repositories
  devtools/     mock OIDC provider, table creation, demo seeding
backend/tests/  pytest (sockets blocked)
data/           synthetic handbook, policy numbers, labelled claims, RAG questions, cassettes
evals/          pipeline eval, retrieval eval, assistant grounding eval, baselines
frontend/       React + Vite + TypeScript
infra/          ECS task definition, IAM policies, DynamoDB table
```

## License

MIT. Written by Muhammad Shakaib Arsalan.
