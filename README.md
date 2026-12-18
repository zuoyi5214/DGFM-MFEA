# Dual-Guided Flow Matching (DGFM) for Evolutionary Multitasking

Official MATLAB implementation of the paper:

> **Dual-Guided Flow Matching as a Plug-and-Play Knowledge Transfer Component for Evolutionary Multitasking**  
> Yu Sun and Hao Xu\*  
> School of Computer and Electronics Information, Guangxi University, Nanning, China  
> Contact: `2413301046@st.gxu.edu.cn`

---

## Overview

**DGFM** (`DGFM_Component.m`) is a lightweight, host-agnostic plug-and-play generative knowledge transfer component for evolutionary multitasking (EMT) and many-task optimization (MaTO), built on top of the [MToP](https://github.com/intLyc/MTO-Platform) MATLAB platform.

Key components:
- **Continual Dual-Guided Preference Flow Matching:** Per-task low-rank residual MLPs trained online in standardized local frames via minibatch optimal-transport conditional flow matching (OT-CFM), converting freshly rejected offspring into directional classifier-free guidance (CFG) repulsion signals with bounded variance-preserving four-step Heun sampling.
- **Three-Channel Cross-Task Velocity Composition:** Adaptively routes cross-task generation across full-space anchor flow, unsupervised REINFORCE subspace masking, and linear-complexity $O(DH)$ canonical aligned velocity composition.
- **Empirical-Bayes Competitive Survival Gate:** Dynamically calibrates intra-task and cross-task injection ratios against the host survival baseline to suppress negative transfer.

---

## Repository Structure

```text
.
├── src/
│   ├── DGFM_Component.m       # Core host-agnostic plug-and-play DGFM transfer component
│   ├── DG_FM_MFEA.m           # DGFM integrated into MFEA
│   ├── DG_FM_MFEA_II.m        # DGFM integrated into MFEA-II
│   ├── DG_FM_MFEA_AKT.m       # DGFM integrated into MFEA-AKT
│   └── DG_FM_MFDE.m           # DGFM integrated into MFDE
├── experiments/
│   ├── exp_init.m                         # Portable MToP path initializer
│   ├── run_exp1_main_benchmarks.m         # Section 4.2: CEC17-MTSO (100k / 50k FE) & WCCI20-MTSO
│   ├── run_exp1_single_task_ga.m          # Section 4.2: Single-task GA (ST-GA) control baseline
│   ├── run_exp2_ablations.m               # Section 4.3: Architectural ladder, channel & mechanism ablations
│   ├── run_exp2c_gate_stress.m            # Section 4.3: Competitive survival gate stress-test on MFEA-II
│   ├── run_exp3_plug_and_play.m           # Section 4.4: Plug-and-play validation across 4 hosts
│   ├── run_exp4_scalability_scp.m         # Section 4.5: 105D real-world SCP & 50-task WCCI20-MaTSO
│   └── run_exp5_trace_sensitivity_runtime.m # Sections 4.6 & 4.7: Traces, sensitivity & runtime
├── LICENSE
└── README.md
```

---

## Requirements

- **MATLAB** R2024a (or compatible recent release)
- **Statistics and Machine Learning Toolbox** (required by MToP)
- **Parallel Computing Toolbox** (optional; set `ParFlag = false` for sequential execution)
- **[MToP](https://github.com/intLyc/MTO-Platform)** (`MTO` directory containing `MTO_CMD.m`)

---

## Quick Start

1. Download or clone [MToP](https://github.com/intLyc/MTO-Platform).
2. Clone this repository and initialize MATLAB paths:

```matlab
addpath('/path/to/this-repo/experiments');
exp_init('/path/to/MTO-Platform/MTO');   % or set environment variable MTOP_ROOT
```

3. Run a single benchmark example via `MTO_CMD`:

```matlab
algo = DG_FM_MFEA();
algo.Name = 'DGFM-MFEA';
prob = CEC17_MTSO1_CI_HS();
MTO_CMD({algo}, {prob}, 'Reps', 5, 'Par_Flag', false, 'Global_Seed', 2026);
```

---

## Plug-and-Play Integration

`DGFM_Component` integrates into any MToP host solver via two standardized modules without modifying native variation or selection operators:

```matlab
% Instantiate once after population initialization
dgfm = DGFM_Component(Prob.T, D, 3, 0.25, 0.6, 4, 0, struct());

% Inside the evolutionary loop:
offspring = Algo.Generation(population);

% Module 1 (Pre-Evaluation): continual flow update + offspring replacement
[offspring, meta] = dgfm.prepareAndInject(population, offspring);

% Standard host task-wise evaluation -> offspringByTask, taskMasks
...

% Module 2 (Post-Evaluation): survival-feedback update
dgfm.update(population, offspringByTask, taskMasks, meta);
```

See `src/DG_FM_MFEA.m`, `src/DG_FM_MFEA_II.m`, `src/DG_FM_MFEA_AKT.m`, and `src/DG_FM_MFDE.m` for complete GA-based and DE-based integration examples.

---

## Default Hyperparameters & Ablation Switches

All paper benchmarks share one fixed default configuration:

| Parameter | Default | Description |
| :--- | :---: | :--- |
| `Mode` | `3` | `0`: Base host, `1`: Local Gaussian, `2`: Intra-task FM, `3`: Full DGFM |
| `PMax` | `0.25` | Maximum generative offspring replacement ratio per task |
| `CFGScale` | `0.6` | Maximum classifier-free guidance scale ($w_{\max}$) |
| `TrainInterval` | `4` | Online continual training interval in generations ($K_{\mathrm{tr}}$) |
| `Config.HeunSteps` | `4` | Second-order Heun ODE integration steps ($K_{\mathrm{heun}}$) |

Optional ablation and diagnostic flags supported via `Algo.Config`:
- `UseOT` (`true`), `UseVP` (`true`), `UseGate` (`true`)
- `FrozenAfterGen` (`0`: continual updates; `>0`: freeze models after specified generation)
- `ChannelMode` (`0`: 3-channel adaptive, `1`: full only, `2`: subspace only, `3`: aligned only, `4`: full + subspace)
- `RecordTrace` (`false`; when `true`, populates `Algo.LastTrace` after `run()`)

---

## Reproducing Paper Experiments

All experiment scripts support resume-safe execution (`Overwrite = false`) and a fast smoke-test mode (`QuickTest = true`):

```matlab
% Fast smoke tests (1 run, sequential)
run_exp1_main_benchmarks(1, false, true, true);
run_exp2_ablations(1, false, true, true);
run_exp2c_gate_stress(1, false, true, true);
run_exp3_plug_and_play(1, false, true, true);
run_exp4_scalability_scp(1, 1, false, true, true);
run_exp5_trace_sensitivity_runtime(1, false, true, true);

% Full paper protocol (default parameters)
run_exp1_main_benchmarks();
run_exp1_single_task_ga();
run_exp2_ablations();
run_exp2c_gate_stress();
run_exp3_plug_and_play();
run_exp4_scalability_scp();
run_exp5_trace_sensitivity_runtime();
```

Results are saved as `.mat` files under `experiments/Results/`.

---

## Citation

If you find this code useful in your research, please cite our paper and the MToP benchmarking platform:

```bibtex
@article{Sun2026DGFM,
  author  = {Sun, Yu and Xu, Hao},
  title   = {Dual-Guided Flow Matching as a Plug-and-Play Knowledge Transfer Component for Evolutionary Multitasking},
  journal = {Swarm and Evolutionary Computation},
  year    = {2026},
  note    = {Submitted}
}

@article{Li2026MToP,
  author  = {Li, Yanchi and Gong, Wenyin and Zhang, Tingyu and Ming, Fei and Li, Shuijia and Gu, Qiong and Ong, Yew-Soon},
  title   = {{MToP}: A {MATLAB} Benchmarking Platform for Evolutionary Multitasking},
  journal = {ACM Transactions on Evolutionary Learning and Optimization},
  year    = {2026},
  volume  = {6},
  number  = {3},
  pages   = {1--30},
  doi     = {10.1145/3812535}
}
```

---

## License

This project is released under the [MIT License](LICENSE).
