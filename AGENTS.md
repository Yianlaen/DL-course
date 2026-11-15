# Reports and submission documentation

- Keep reports focused on assignment answers, experimental methods, measured
  results, analysis, and substantive scientific limitations.
- This rule applies to README files and all submission documentation as well
  as reports. README files contain reader-facing setup and reproduction
  instructions, not conversation history or explanations such as "as requested"
  or "following Assignment 1."
- Do not insert assistant notes about tools, AI assistance, drafting, progress,
  review, rubric compliance, handoff, or why the report uses a particular format
  or structure. Include an assistance disclosure only when explicitly requested.
- Put necessary setup, reproduction, and submission instructions in README
  files. Keep assistant commentary and editorial decisions in AGENTS.md or chat;
  do not move them from a report into its README.
- Show direct `python src/example.py` commands in README files. Do not create
  `run_*.sh` wrappers for assignment experiments.
- The report is submitted as a compiled PDF with figures embedded. Markdown,
  `assets/`, `data/`, and `checkpoints/` are local working/generated files, not
  submission contents. Do not compile a PDF unless the user requests it.
- Follow the user's direct, structured report style. Let headings, tables, and
  findings express the organization instead of announcing the writing plan.
- Keep reflections about the results; remove commentary about how the assistant
  chose to write or present them. Retain experimental controls and specific
  limitations that affect interpretation, stated briefly beside the relevant result.
- During prose cleanup, preserve numerical results, equations, citations, and
  figure links unless the user requests substantive changes.

## Report wording examples

- Describe what was implemented and observed; do not write experiment plans
  or instructions to the reader. Prefer concrete definitions over labels such
  as "plain," "weak," "strong," or "clean" without an explicit meaning.
- Avoid: "Use the plain Assignment 1 model."
  Prefer: "My Assignment 1 model has architecture 2 → 20 → 2, with ReLU in
  the hidden layer and mean cross-entropy loss."
- Avoid: "Generate samples, keep the test set separate, and train the model."
  Prefer: "I generated 1,000 samples, split them 800/200, and trained for
  1,500 updates."
- Avoid: "The full curves matter because a final-score-only report would hide
  instability."
  Prefer: "Validation accuracy fell from 100% at step 2,500 to 20.75% at
  step 10,000."
- Keep prose short: state the setup once, retain result tables and necessary
  dimensions, and give each experimental change one concise interpretation.
- Within each part, finish the numbered assignment tasks and their baseline
  results/analysis first. Put optional changes, ablations, combined runs, and
  their comparisons in a separate "Additional experiments" section afterward.
  Do not mix optional improvements into the required task's performance analysis.

## Assignment 2 experiments

- P1T2 uses He-normal initialization and zero biases in both frameworks,
  with PyTorch's `nn.init.kaiming_normal_`. Do not copy weights between
  frameworks; their independent random draws can produce different trajectories.
- P1T3 compares the MLP baseline, dropout, weight decay, and their combination.
  CNN changes are crop/flip augmentation and weight decay. Keep Adam's global
  learning rate at 0.001; cosine decay has been removed from both comparisons.
- Part III always uses ten-dimensional one-hot digit inputs. The baseline
  uses default PyTorch layer initialization. Additional experiments are
  orthogonal recurrent initialization and a GLU recurrence without a forget
  gate; keep both separate from the required tanh baseline. Do not reintroduce
  scalar-input experiments.
- Every Part III configuration and result plot uses seeds 42, 43, and 44.
  Plot the mean with ±1 sample standard deviation, including learning curves,
  GLU comparisons and input sensitivities. Do not use
  a single seed for a report diagnostic.
- Do not add a separate Limitations section to the report.

## Source scope

- Include only short, readable source needed to reproduce the report figures.
  Do not add check scripts, test suites, environment inventories, benchmarks,
  timing instrumentation, or unused diagnostic outputs to the submission.
- Name task sources with explicit part/task prefixes, such as `p1t2_` and
  `p2t2_`, retaining the instructor's basename after the prefix. Use `shared_`
  for common helpers and plotting. Give different tasks separate entry points.
- When an assignment asks to complete instructor skeletons, implement their
  named model/training files and retain their class interfaces. Extend those
  files for experiments; share necessary logic without redundant entry points.
- Keep numerical verification outside the submitted source. Retain an analysis
  calculation only when it directly supplies a reported result or figure.

- Write report prose for teachers and TAs, using short paragraphs with one main
  point each. Avoid semicolons, use periods or commas instead.
- Omit the Part III per-digit recall analysis and plot, retain the gradient-sensitivity plot.
- Describe the Part III input-gradient plot as gradient sensitivity, without
  a memory-analysis framing or paper citations.
