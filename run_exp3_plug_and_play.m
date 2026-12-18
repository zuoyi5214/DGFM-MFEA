function run_exp3_plug_and_play(Reps, ParFlag, Overwrite, QuickTest)
% run_exp3_plug_and_play - Section 4.4: Host-Agnostic Plug-and-Play Verification
% Tests identical DGFM_Component plugged into 4 diverse multifactorial solvers:
%   1) MFEA     vs DGFM-MFEA      (classic SBX/PM)
%   2) MFEA-II  vs DGFM-MFEA-II   (online RMP + strong mutation)
%   3) MFEA-AKT vs DGFM-MFEA-AKT  (adaptive multi-crossover)
%   4) MFDE     vs DGFM-MFDE      (Differential Evolution paradigm)
%
% Usage:
%   run_exp3_plug_and_play()                     % Full paper settings (30 runs)
%   run_exp3_plug_and_play(1, false, true, true) % Fast smoke test

if nargin < 1 || isempty(Reps),      Reps      = 30;    end
if nargin < 2 || isempty(ParFlag),   ParFlag   = true;  end
if nargin < 3 || isempty(Overwrite), Overwrite = false; end
if nargin < 4 || isempty(QuickTest), QuickTest = false; end

paths = exp_init();
seedBase = 2026;

algosPnP = { ...
    makeHost(DG_FM_MFEA(),     0, 'MFEA'), ...
    makeHost(DG_FM_MFEA(),     3, 'DGFM-MFEA'), ...
    makeHost(DG_FM_MFEA_II(),  0, 'MFEA-II'), ...
    makeHost(DG_FM_MFEA_II(),  3, 'DGFM-MFEA-II'), ...
    makeHost(DG_FM_MFEA_AKT(), 0, 'MFEA-AKT'), ...
    makeHost(DG_FM_MFEA_AKT(), 3, 'DGFM-MFEA-AKT'), ...
    makeHost(DG_FM_MFDE(),     0, 'MFDE'), ...
    makeHost(DG_FM_MFDE(),     3, 'DGFM-MFDE')};

%% Exp 3A: CEC17-MTSO (100k FE)
save3a = fullfile(paths.resDir, 'exp3a_pnp_cec17.mat');
if Overwrite || ~exist(save3a, 'file')
    fprintf('\n================ EXP 3A: PLUG-AND-PLAY ON CEC17-MTSO ================\n');
    probs3a = { ...
        CEC17_MTSO1_CI_HS(), CEC17_MTSO2_CI_MS(), CEC17_MTSO3_CI_LS(), ...
        CEC17_MTSO4_PI_HS(), CEC17_MTSO5_PI_MS(), CEC17_MTSO6_PI_LS(), ...
        CEC17_MTSO7_NI_HS(), CEC17_MTSO8_NI_MS(), CEC17_MTSO9_NI_LS()};
    if QuickTest
        probs3a = {CEC17_MTSO1_CI_HS()};
        probs3a{1}.maxFE = 4000;
    end
    MTO_CMD(algosPnP, probs3a, ...
        'Reps', Reps, 'Par_Flag', ParFlag, 'Results_Num', 50, ...
        'Save_Dec', false, 'Save_Name', save3a, 'Global_Seed', seedBase);
else
    fprintf('[Skip] Exists: %s\n', save3a);
end

%% Exp 3B: WCCI20-MTSO (200k FE)
save3b = fullfile(paths.resDir, 'exp3b_pnp_wcci20.mat');
if Overwrite || ~exist(save3b, 'file')
    fprintf('\n================ EXP 3B: PLUG-AND-PLAY ON WCCI20-MTSO ================\n');
    probs3b = { ...
        WCCI20_MTSO1(), WCCI20_MTSO2(), WCCI20_MTSO3(), WCCI20_MTSO4(), WCCI20_MTSO5(), ...
        WCCI20_MTSO6(), WCCI20_MTSO7(), WCCI20_MTSO8(), WCCI20_MTSO9(), WCCI20_MTSO10()};
    if QuickTest
        probs3b = {WCCI20_MTSO6()};
        probs3b{1}.maxFE = 4000;
    end
    MTO_CMD(algosPnP, probs3b, ...
        'Reps', Reps, 'Par_Flag', ParFlag, 'Results_Num', 50, ...
        'Save_Dec', false, 'Save_Name', save3b, 'Global_Seed', seedBase);
else
    fprintf('[Skip] Exists: %s\n', save3b);
end

fprintf('\n=== EXP 3 COMPLETE ===\n');
end

function a = makeHost(a, mode, name)
    a.Mode = mode;
    a.Name = name;
end
