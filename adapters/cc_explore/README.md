# cc-explore on H20

`cc-explore` grades the product built by DDB with the configured GLM vision model inside Claude Code. It runs in Harbor's verifier container, after DDB publishes the preview and transfers the workspace. The trainable actor still builds the app through DDB. Slime receives the actor's sampled tokens and Harbor's numeric reward.

## Why this design works

In `ddb_explore`, `test_explore.py` checks the preview and handoff, `judge.py` assembles model messages, dispatches tools, compacts image history and finalizes verdicts, and `probe.py` plus `browser_env/` drive Chromium. The browser lives in the verifier. Changing the model client alone would leave Claude Code without that browser or its evidence records.

The new adapter exposes those same operations through a per-trial MCP server. Headless Claude Code owns tool selection, message history, compaction and session termination. The `rubrics-judge` skill tells the model how to assess leaves. Python checks evidence references, writes the audit artifacts, computes the reward and decides whether Harbor can publish it. A rule about persistence can now be tested by changing what the judge asks the app to do. A rule requiring a second authenticated user would also require a tool that provisions that user.

| Component | Responsibility |
| --- | --- |
| `runtime/cc_run.py` | Validate the transferred workspace, check preview readiness, select skills and run the CLI in a fresh project and home. Pin the primary and helper model aliases to `VLM_MODEL`. Verify the CLI result, reported model usage and completed assessment. |
| `runtime/cc_tools.py` | Hold one Playwright session and one evidence ledger. Expose tabs, accessibility refs, clicks, keyboard, touch, uploads, viewport, storage, text, screenshots, PDF download pages and read-only source tools. Serialize simultaneous calls so refs and evidence IDs stay consistent. |
| `skills/rubrics-judge/SKILL.md` | Direct evidence collection and PASS/FAIL/UNKNOWN judgments. The skill can recover the task, outstanding verdicts and prior observations after compaction. |
| Inherited Harbor verifier | Validate DDB handoff receipts, enforce evidence rules and score critical leaves at weight 2 and ordinary leaves at weight 1. The denominator includes every leaf. The existing reward combiner, bridge and leave-one-trial-out GRPO hook consume the result. |

Screenshots and rendered PDF pages travel to Claude Code as MCP image content with the PNG bytes. The corresponding PNG and JSON stay in `verifier/evidence/`. Each model request carries the three most recently presented images across tools. Earlier observations keep their IDs and text. Calling `read_evidence` with a saved ID presents the original pixels again and uses one of the three slots. The submitted workspace is available through the source tools. The CLI starts in its own project containing the selected trusted skill, with only the rubric MCP tools enabled.

H20's configured SGLang judge serves `/v1/messages` and `/v1/messages/count_tokens`. The launcher gives Harbor the existing `VLM_API_BASE_URL`, key and model. The verifier removes the trailing `/v1` to set `ANTHROPIC_BASE_URL`. The live test used `zai-org/GLM-5.3-Flash` throughout. A different endpoint would need an Anthropic-compatible Messages implementation that supports streaming, tool calls and multimodal tool results. [Gateway configuration](https://code.claude.com/docs/en/llm-gateway) · [Headless CLI flags](https://code.claude.com/docs/en/cli-reference) · [Claude Code skills](https://code.claude.com/docs/en/skills)

## Pilot and observed results

The pilot takes five existing training prompts. The generated task names use the `cc-explore-` prefix. Their instructions, app specifications and rubric files are byte-identical to the source tasks. `manifest.json` records the ID crosswalk, device, leaf count and rubric SHA-256. This selection covers multiple kinds of interaction and includes a task with known comparison apps.

| ID suffix | Product | Device | Leaves |
| --- | --- | --- | ---: |
| `c134eeaecc62` | Gliding game with persistent candle collection | Desktop | 23 |
| `740ace6e31ba` | Three.js map and route journal | Huawei mobile | 33 |
| `bb44dc58ba02` | Slide deck explaining API calls through restaurant ordering | Huawei mobile | 23 |
| `e5ec854e658e` | Interactive translation UI | Huawei mobile | 26 |
| `e1956570fa61` | Conversion funnel presentation | Desktop | 21 |

On November 27, 2026, both judges graded the same two fixed funnel apps in real Harbor oracle trials. Each harness used the same GLM endpoint and rubric. Values below come from the terminal Harbor trial rewards.

| App | ddb-explore | cc-explore | cc-explore PASS / FAIL / UNKNOWN |
| --- | ---: | ---: | --- |
| Good fixture | 0.9333 | 0.9333 | 19 / 2 / 0 |
| Broken fixture | 0.7000 | 0.7333 | 15 / 4 / 2 |

Both failed the broken app on the two intended critical leaves for wrong drop-off percentages and missing annotations. On the good fixture they agreed on every leaf. On the broken fixture, cc-explore used UNKNOWN on two annotation follow-ups that the original judge failed and passed a noncritical check that the original judge left UNKNOWN. The partial credit on the broken app follows the weighted-leaf rule. These are single observations per fixture. A comparison of throughput, compaction or reward variance needs repeated runs on matched app builds.

The tool adapter reuses internal methods from the DDB checkout inspected at `fa4ea0c`. When updating that checkout, regenerate the materialized tasks and rerun the contract and image tests.

A separate live test required GLM to click a control and transcribe a random six-character ticket drawn on a canvas. The code was absent from the rubric, accessibility text and transferred source. The final assessment produced the expected 0.75. This test exposed a defect in the inherited accessibility snapshot: calling `getContext('webgl')` could claim an unused app canvas before the application requested its 2D context. The generator applies `patches/passive-canvas.patch` to the cc task copies so observation uses canvas geometry. A browser-tool test downloaded a real PDF, rendered its first page as an MCP image and retrieved identical PNG bytes by evidence ID. The live image test also loaded an extra rule skill and verified its requested marker in the final summary. Tests also exercised rejected evidence IDs, rejected source-only interaction passes, a completed all-UNKNOWN zero and a CLI exit without a validated assessment.

The CLI owns turn accounting, context compaction, sampling defaults and request retries. The wrapper sets a wall-clock deadline and the CLI request timeout. The legacy temperature and retry-count switches do not tune the CLI. The pilot did not force a context compaction. This draft requires an explicit verdict for each leaf and a successful `finish` before it publishes a score. It accepts a completed all-UNKNOWN assessment as zero. The original judge can score a partially recorded assessment and has forced finalization and repair calls. A cc timeout, CLI failure or missing finish instead produces `evaluator_failed`; Harbor can refill that trial. Track this completion rate alongside scores when comparing the two.

## Run one GRPO update

The dataset is already at `/mnt/data/liurenxi3/szm/harbor/datasets/cc-explore-5`, and the verifier image `cc-explore:cc2.1.332-v1` is cached on H20. The pilot configuration requests five distinct tasks and two accepted attempts per task, yielding a global batch of ten for one update. Both attempts give each other a within-task baseline. There is no initial oversampling and the training bridge retains its two refill rounds.

At handoff, the WebGen rank-pin evaluation still owned the shared runner, proxy and Ray ports. Its runner reported idle and the dashboard listed no active submission. To switch, confirm that the same evaluation is still idle and use its saved configuration for teardown. The following commands identify that particular run.

```bash
ssh h20
cd /mnt/data/liurenxi3/szm/rl
previous=../runs/eval-webgen101-2xtime-c32-qwen35-sft-v1-128k-half-a-v0-20261119-013135-step826_torch_dist-n2-rankpin-20261126T070647Z/eval-config.sh
RL_CONFIG="$previous" ./rl.sh status
# When ready to release that evaluation's services:
RL_CONFIG="$previous" ./rl.sh down
```

Start the pilot in the same H20 shell. Keep these environment variables for status, logs and teardown. A fresh run name gives the update its own checkpoint root.

```bash
export RL_CONFIG=/mnt/data/liurenxi3/szm/harbor/adapters/cc_explore/pilot.env
export CC_RUN_NAME=cc-explore-5-grpo-$(date +%Y%m%d-%H%M%S)
./rl.sh preflight && ./rl.sh up && ./rl.sh cluster-check && ./rl.sh start
./rl.sh logs
```

Verify ten accepted trials, the optimizer update and checkpoint save in the terminal training log. The checkpoint marker should advance to `1` on a fresh base-release run. Use `./rl.sh down` after completion. The pilot passed H20 launcher preflight. The validation runs above exercised the verifier through Harbor using fixed apps. A live DDB policy rollout and Megatron update are the remaining pilot validation.

Trial artifacts under `$RUN_DIR/jobs/h20/rollout_*/<job>/<trial>/verifier/` include `explore.trace.jsonl`, the evidence directory, `explore-report.json`, `evaluation-result.json` and, for successful assessments, `reward.json`. The report records the skill, model, per-leaf reasons, evidence IDs, usage and elapsed time. The paired fixture jobs live under `/mnt/data/liurenxi3/szm/runs/cc-explore-oracle-3tzJQewf/judge` and `/mnt/data/liurenxi3/szm/runs/ddb-cc-comparison-Pfqp3Q4p/judge`.

## Add a judge rule

1. Add a directory under `adapters/cc_explore/skills/` with a named `SKILL.md`. For example, a persistence review skill could ask the judge to save a distinct value, reload, and cite evidence of its recovery for relevant leaves.
2. Generate a fresh dataset directory so Harbor receives the new skill. In the launching shell set `CC_TASKS_DIR` to that directory. Export `CC_JUDGE_RULE_SKILLS` as an ordered comma-separated list of installed rule skills before starting the runner. The verifier appends their text to the primary skill's session and records their names and hashes. To replace the overall grading procedure, set `CC_JUDGE_SKILL` to another primary skill.
3. New evidence procedures can use the existing leaves and weights. To introduce a new scored requirement, add a leaf to the task rubric. To change the aggregation, version the deterministic scorer. Compare the resulting reward definition explicitly with its predecessor.
4. On a fixed panel of saved products, compare per-leaf disagreements, critical failures, UNKNOWN rate, invalid or missing assessments, model tokens and elapsed time. Repeat each judge to estimate within-harness variance. Check whether the ranking of two attempts on the same task changes, since that directly affects the GRPO update.

To regenerate a dataset or rebuild the already-installed image on H20:

```bash
cd /mnt/data/liurenxi3/szm/harbor
python3 adapters/cc_explore/run_adapter.py --out /tmp/cc-explore-check
docker build --network=host -t cc-explore:cc2.1.332-v1 - < adapters/cc_explore/Dockerfile
```

The generator expects the installed `datasets/ddb-explore` and its sibling prompt JSONL by default. Set `--source` and `--prompts` for another location. In the H20 checkout the base image holds Chromium, Playwright and Poppler. The added layer pins Claude Code 2.1.332 and the MCP Python SDK 1.26.0.
