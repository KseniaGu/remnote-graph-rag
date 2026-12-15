# Evaluation

The interactive dashboard brings together retrieval and context experiments,
workflow reliability checks, role and prompt comparisons, semantic evaluator
calibration, and end-to-end application evaluations. GitHub Pages publication
is pending. Download the [standalone HTML](evaluation-report.html) to open it
offline.

The results describe the configurations recorded in the report. The evaluation
implementation, observability tooling, and application changes examined in the
study are available on
[`evaluation-observability`](https://github.com/KseniaGu/remnote-graph-rag/tree/evaluation-observability).
Publishing the dashboard leaves the application on `main` and the live demo unchanged.

## Selected findings

- **Retrieval ranking.** On nine Analyst cases with pooled and reviewed labels,
  optimized retrieval raised mean required-point coverage@10 from **62.6% to
  83.0%** and weighted precision@10 from **38.9% to 47.8%**. It took longer and
  missed the protected BERT coverage safeguard. Legacy Analyst retrieval
  remained the default on the evaluation branch.
- **Context, workflows, and graphs.** Offline checks supported retaining
  evidence accounting after clipping, tool-call validation, source-permission
  and modality safeguards, and clarification before ambiguous lookups on the
  evaluation branch. Passage-aware formatting in the experimental optimized
  retrieval path recovered a fifth positive evidence point on fixed candidates
  and preserved the negative control. Graph focus remains opt-in.
- **Models and prompts.** The role comparison identified faster routing and
  retrieval candidates. The Analyst v6/v7 adoption decisions were inconclusive,
  and v8 missed a technical-accuracy safeguard. The evaluation branch retained
  Analyst v6 as its default.
- **Application delivery.** In three trials per configuration, median time to
  first useful output fell from **12.73 s to 9.80 s** on 30 matched turns with
  the same output type. Useful delivery fell from **39/45 to 30/45** planned
  turns and the text-answer tail worsened. The mixed-provider configuration
  remained experimental.

## Methodology and history

Component benchmarks, offline controls, and generated application trials have
separate populations and measurement boundaries. Matched timings use eligible
pairs. Planned delivery counts include withheld follow-ups. First useful output
is measured at application presentation. Browser rendering and inference-engine
timings are unavailable for the application comparison. Semantic findings cover
the reviewed cases, with factual accuracy and assessment provenance reported
separately.

- The [evaluation guide](https://github.com/KseniaGu/remnote-graph-rag/blob/evaluation-observability/docs/runtime_evaluation.md)
  and [report regeneration runbook](https://github.com/KseniaGu/remnote-graph-rag/blob/evaluation-observability/docs/full_evaluation_report_runbook.md#regenerate-the-evaluation-dashboard)
  describe the supported workflows on `evaluation-observability`. The builder
  uses saved evaluations and produces the dashboard offline. Raw runs and
  private selections stay outside the published report.
- The [historical publication index](index.md) retains earlier evaluations and
  their provenance. The [frozen October report](latest.md) and
  [earlier retrieval experiment](experiments/README.md) remain available.

## Publish the dashboard

The [Pages workflow](../../.github/workflows/publish-evaluation-dashboard.yml)
uploads only the standalone HTML, checked against the
[approved SHA-256](evaluation-report.sha256).

1. Before merging the dashboard-only change, disable **Deploy to Cloud Run**
   in GitHub Actions and confirm no deployment run is queued or in progress.
   Leave **Quality** and **Publish Evaluation Dashboard** enabled.
2. In **Settings → Pages**, set the source to **GitHub Actions** and restrict
   the `github-pages` deployment environment to `main`. After the merge, run
   **Publish Evaluation Dashboard** manually from `main`.
3. Download the served HTML, compare its SHA-256 with the approved digest, and
   check navigation. After verification, link the READMEs to the hosted dashboard
   and remove the pending-publication notices.
