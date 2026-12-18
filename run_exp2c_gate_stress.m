function run_exp2c_gate_stress(Reps, ParFlag, Overwrite, QuickTest)
% run_exp2c_gate_stress - Section 4.3: Competitive Survival Gate Stress-Test
%   Evaluates the Empirical-Bayes Competitive Survival Gate under a strong adaptive
%   host (MFEA-II) across low-similarity & complex rotated benchmarks at both
%   default (PMax=0.25) and aggressive (PMax=0.50) injection budgets.
%   Directly demonstrates how adaptive gating prevents severe negative transfer
%   when DGFM is plugged into high-baseline solvers.
%
% Usage:
%   run_exp2c_gate_stress()                       % Full (20 runs)
%   run_exp2c_gate_stress(1, false, true, true)   % Fast smoke test

if nargin < 1 || isempty(Reps),      Reps      = 20;    end
if nargin < 2 || isempty(ParFlag),   ParFlag   = true;  end
if nargin < 3 || isempty(Overwrite), Overwrite = false; end
if nargin < 4 || isempty(QuickTest), QuickTest = false; end

paths = exp_init();
seedBase = 2026;

save2c = fullfile(paths.resDir, 'exp2c_gate_stress.mat');
if Overwrite || ~exist(save2c, 'file')
    fprintf('\n================ EXP 2C: COMPETITIVE SURVIVAL GATE STRESS-TEST ================\n');
    probs2c = { ...
        CEC17_MTSO3_CI_LS(), CEC17_MTSO9_NI_LS(), ...
        WCCI20_MTSO3(), WCCI20_MTSO6(), WCCI20_MTSO10()};
    if QuickTest
        probs2c = {CEC17_MTSO9_NI_LS(), WCCI20_MTSO6()};
        for i = 1:length(probs2c), probs2c{i}.maxFE = 4000; end
    end

    a0 = MFEA_II(); a0.Name = 'MFEA-II';
    a1 = makeGateVar('Gated (P=0.25)',    0.25, true);
    a2 = makeGateVar('w/o Gate (P=0.25)', 0.25, false);
    a3 = makeGateVar('Gated (P=0.50)',    0.50, true);
    a4 = makeGateVar('w/o Gate (P=0.50)', 0.50, false);

    MTO_CMD({a1, a2, a3, a4, a0}, probs2c, ...
        'Reps', Reps, 'Par_Flag', ParFlag, 'Results_Num', 50, ...
        'Save_Dec', false, 'Save_Name', save2c, 'Global_Seed', seedBase);
else
    fprintf('[Skip] Exists: %s\n', save2c);
end

fprintf('\n=== EXP 2C COMPLETE ===\n');
end

function a = makeGateVar(name, pmax, useGate)
    a = DG_FM_MFEA_II();
    a.Mode   = 3;
    a.PMax   = pmax;
    a.Config = struct('UseGate', useGate);
    a.Name   = name;
end
