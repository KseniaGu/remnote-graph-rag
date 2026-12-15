# Evaluation

The [interactive evaluation dashboard](https://kseniagu.github.io/remnote-graph-rag/) is pending first publication and verification on GitHub Pages. Download the [standalone HTML](evaluation-report.html) to open it offline. It brings together component experiments, registered application trials, case timelines, evaluator calibration and evaluation history.

## What the framework measures

- **Retrieval and grounding.** Prepared-storage benchmarks measure ranked evidence, required-point coverage and graph relations. Application case views show which evidence reached the model and, where reviewed, which claims or relations it supports. [Retrieval study](evaluation-report.html#retrieval) · [Application evidence](evaluation-report.html#evidence)
- **Workflow and delivery.** Scripted and generated learner episodes test routing, tool use, source permissions, clarification, output modality and continuity. Stage traces distinguish routing, tools and model work from first useful output and final delivery. The report shows retries, token usage and cost where recorded. [Learner benchmark](../../backend/evaluation/cases/tasks/tasks_review.md) · [Observability](../../docs/chat_observability.md)
- **Response quality.** Scoped assessments cover completeness, faithfulness, conversational relevance, continuity, pedagogy and graph quality. Factual accuracy is recorded separately. Evaluator calibration distinguishes raw judgments, AI-assisted corrections and owner-confirmed subsets. [Semantic evaluation](evaluation-report.html#semantic) · [Evaluator assessment](evaluation-report.html#methods?topic=evaluators)

## Findings and engineering decisions

| Area | Result and decision |
| --- | --- |
| **Retrieval ranking** | On nine prepared Analyst cases with pooled, reviewed labels, optimized retrieval raised required-point coverage@10 from **62.6% to 83.0%** and weighted precision@10 from **38.9% to 47.8%**. It took longer and lost two of six protected BERT points, so legacy Analyst retrieval remains the default. |
| **Evidence and graphs** | The application retains evidence accounting after clipping. Hybrid passage formatting raised support from **4/5 to 5/5** positive points on fixed candidates while preserving the negative control. It is validated within experimental optimized retrieval. Graph focus removed unrelated branches in **4/6** positive fixed-evidence replays and remains opt-in. Off-topic maps still appeared in both application arms. |
| **Workflow reliability** | Paired offline checks verified that the learner distinguishes missing or invalid tool selection from a completed lookup with no useful evidence, respects local-only and modality instructions, and asks for clarification before an ambiguous automatic lookup. These safeguards were retained. |
| **Models and prompts** | The 42-request role screen advanced faster routing and retrieval candidates to integration testing. Both Retriever arms made **6/6 native tool calls** and passed **4/6** semantic workload checks, missing the absolute gate. The v6/v7 adoption comparisons were inconclusive, and v8 missed a technical accuracy safeguard. Analyst v6 remains the default. |
| **Application performance** | Across three trials per configuration, the mixed-provider candidate reached first useful output in **9.80 s versus 12.73 s** at the median on 30 matched turns with the same output type. Useful delivery fell from **39/45 to 30/45** planned turns and the text-answer tail worsened. The candidate remains experimental. |

Explore the [component studies](evaluation-report.html#retrieval) and [application comparison](evaluation-report.html#assessment) for the case-level evidence and trade-offs. The default remains OpenRouter with Analyst v6 and legacy Analyst retrieval.

## How to read the results

Component benchmarks, synthetic controls and generated application trials have separate populations and measurement boundaries. A delivered answer or map can still fail the task. First useful output is measured at application presentation. Browser rendering, token-level timing and engine internals are separate measurements and are unavailable for the application comparison.

Matched timings use eligible pairs. Planned delivery counts include skipped follow-ups. The mixed-provider comparison describes the whole configuration, so it cannot isolate the effect of one model or provider. Semantic findings are scoped to the reviewed cases, and automated judge results remain diagnostic. Unavailable measurements are shown separately from recorded zeros. [Evaluation methodology](evaluation-report.html#methods)

## Run, review and regenerate

1. Select a [benchmark suite](../../docs/runtime_evaluation.md#commands). Use scripted tasks or saved replay for offline checks. Hosted collection uses separate approval and request limits.
2. [Register completed runs and compare saved results](../../docs/full_evaluation_report_runbook.md#report-one-run-or-compare-two). Manifests bind results to the recorded settings, benchmark and evidence. Comparative claims require the relevant eligibility checks.
3. [Regenerate the dashboard](../../docs/full_evaluation_report_runbook.md#regenerate-the-evaluation-dashboard) offline from a credential-free source copy and an explicit private selection. New evaluations can appear in History without changing the recorded production decision. The public HTML contains an allowlisted projection. Raw runs, selections, ledgers and review evidence stay private. [Publication instructions](../../docs/full_evaluation_report_runbook.md#publish-a-reviewed-edition)

The [historical publication index](index.md) preserves the August and October reports and their provenance. The [earlier retrieval experiment](experiments/README.md) remains a separate component study. The `latest.*` compatibility files still refer to the frozen October edition.
