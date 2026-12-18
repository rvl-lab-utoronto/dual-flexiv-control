# What real-to-sim papers suggest for Jeju Push T

The target here is the hardware success rate of **different frozen checkpoints on the
same task at the same difficulty**. Each rate uses 20 matched resets. The scatterplot
and Pearson correlations use the operators' hardware outcomes as the reference.
Trajectory agreement and camera agreement help diagnose the simulator separately.

## Which results transfer

- [Agentic Real2Sim, sections III and IV](https://arxiv.org/pdf/2607.19190#page=4)
  tests proposed scene corrections using contact and replay evidence. It combines
  a simulated foreground with captured scene appearance. Its
  [reported r of 0.920](https://arxiv.org/pdf/2607.19190#page=7) uses one
  real-trained π0 policy on six pick-and-place tasks. On Jeju the analogous
  comparison across tasks could look strong just because nominal is easier.
  Keep per-condition correlations and remove condition means before pooling.
  For each proposed correction, inspect both the actions at matched states and
  the full rollouts from reset.
- [Agentic RSR](https://arxiv.org/abs/2610.10479) iterates between visual
  refinement and task-specific physical checks.
  [Real2Worlds2Real](https://arxiv.org/abs/2611.31098) revisits scene decisions
  using visual and execution feedback and trains policies across variations.
  For this benchmark, freeze the policies, vary the observation model, and
  separate initial placement from subsequent left return. Compare returns on
  the starts where both the camera and the simulator saw a placement. Inspect
  how many subsequently lost alignment and how many never returned.
- [RoboSimReady](https://arxiv.org/pdf/2612.00957#page=5) tests the evaluator
  itself using deliberately defective scenes. The Jeju analogue is to replace
  a synchronized wrist view with the frame half a recording away while keeping
  robot state, external camera and diffusion noise fixed. If a diagnostic
  cannot distinguish those inputs, it is a poor guide to sensor calibration.
- [SIMPLER, equations 1 and 2](https://arxiv.org/pdf/2405.05941#page=4)
  measures the hardware cost of incorrect policy orderings. For each policy
  take the largest absolute hardware success-rate difference among policies
  for which the strict less-than comparison disagrees across domains. Average
  those differences to obtain mean maximum rank violation (MMRV). Smaller is
  better. Simulation ties can incur a penalty on one side. Report this next
  to Pearson r and absolute error. A model returning zero for every policy
  cannot define r and can still incur rank violations.
- [A Practical Recipe for VLA Evaluation](https://arxiv.org/pdf/2606.10366#page=2)
  compares sensitivity to specific perturbations. The Jeju score reports
  the drop from nominal for the **same checkpoints** available under both
  conditions. The conditions change several factors together, so this cannot
  isolate the effect of illumination, clutter or viewpoint individually.
- [PolaRiS](https://arxiv.org/pdf/2512.16881#page=8) uses 3D Gaussian
  splatting to render moving wrist and external cameras. A useful next
  comparison would reconstruct the static table from training footage and
  keep the moving T, contact and tool independent. Multiple plausible camera
  and latency variants per reset could then measure sensitivity, following
  [SIMPLER's variant aggregation](https://arxiv.org/pdf/2405.05941#page=5).
  Such variants must be selected on training data and share a common noise
  schedule. Reporting the best variation for each checkpoint would overstate
  agreement.

## Applying the checks

The [Jeju run instructions](real2sim-pusht.md) describe the simulator and the
cohort. See the wrist calibration script for the matched-state intervention.
The camera checks use a subset of training recordings excluded from fitting
the color network. Other simulator components such as geometry and camera
assets can use the entire training split. These checks estimate the effect
of replacing a camera view for one request. They do not measure the accuracy
of the deployed commands or the success rate in a full rollout.

For a claim about generalization, look separately at Relit and ViAugFT.
Both were excluded from fitting the simulator. They cover only five policy
and condition combinations and share only two conditions. More checkpoints
per condition and repeated simulation seeds are needed for a precise ranking.
