function run_exp2_ablations(Reps, ParFlag, Overwrite, QuickTest)
% run_exp2_ablations - Section 4.3: Ablation Studies
%   2A: Ladder Ablation (Mode 0 -> Mode 1 -> Mode 2 -> Mode 3) on CEC17 + WCCI20
%   2B: Fine-Grained Component & 3-Channel Ablation (9 variants) on 6 iconic tasks
%
% Usage:
%   run_exp2_ablations()                        % Full paper settings (30/20 runs)
%   run_exp2_ablations(1, false, true, true)    % Fast smoke test

if nargin < 1 || isempty(Reps),      Reps      = 30;    end
if nargin < 2 || isempty(ParFlag),   ParFlag   = true;  end
if nargin < 3 || isempty(Overwrite), Overwrite = false; end
if nargin < 4 || isempty(QuickTest), QuickTest = false; end

paths = exp_init();
seedBase = 2026;

%% ========================================================================
%  Exp 2A: Ladder Ablation (Mode 0 / Mode 1 / Mode 2 / Mode 3)
%  ========================================================================
save2a = fullfile(paths.resDir, 'exp2a_ladder_ablation.mat');
if Overwrite || ~exist(save2a, 'file')
    fprintf('\n================ EXP 2A: LADDER ABLATION (Modes 0-3) ================\n');
    probs2a = { ...
        CEC17_MTSO1_CI_HS(), CEC17_MTSO2_CI_MS(), CEC17_MTSO3_CI_LS(), ...
        CEC17_MTSO4_PI_HS(), CEC17_MTSO5_PI_MS(), CEC17_MTSO6_PI_LS(), ...
        CEC17_MTSO7_NI_HS(), CEC17_MTSO8_NI_MS(), CEC17_MTSO9_NI_LS(), ...
        WCCI20_MTSO1(), WCCI20_MTSO3(), WCCI20_MTSO6(), WCCI20_MTSO10()};
    if QuickTest
        probs2a = {CEC17_MTSO1_CI_HS(), WCCI20_MTSO6()};
        for i = 1:length(probs2a), probs2a{i}.maxFE = 4000; end
    end

    algos2a = { ...
        makeMode('MFEA',       0), ...
        makeMode('DGFM-LG',    1), ...
        makeMode('DGFM-Intra', 2), ...
        makeMode('DGFM-MFEA',  3)};

    MTO_CMD(algos2a, probs2a, ...
        'Reps', Reps, 'Par_Flag', ParFlag, 'Results_Num', 50, ...
        'Save_Dec', false, 'Save_Name', save2a, 'Global_Seed', seedBase);
else
    fprintf('[Skip] Exists: %s\n', save2a);
end

%% ========================================================================
%  Exp 2B: Fine-Grained Component & 3-Channel Ablation
%  ========================================================================
save2b = fullfile(paths.resDir, 'exp2b_component_ablation.mat');
if Overwrite || ~exist(save2b, 'file')
    fprintf('\n================ EXP 2B: FINE-GRAINED COMPONENT ABLATION ================\n');
    reps2b = min(Reps, 20);
    probs2b = { ...
        CEC17_MTSO1_CI_HS(), CEC17_MTSO5_PI_MS(), CEC17_MTSO7_NI_HS(), ...
        CEC17_MTSO9_NI_LS(), WCCI20_MTSO3(), WCCI20_MTSO6()};
    if QuickTest
        probs2b = {CEC17_MTSO1_CI_HS(), WCCI20_MTSO6()};
        for i = 1:length(probs2b), probs2b{i}.maxFE = 4000; end
    end

    algos2b = { ...
        makeVariant('DGFM-MFEA',  0.6, struct()), ...
        makeVariant('DGFM-Full',  0.6, struct('ChannelMode', 1)), ...
        makeVariant('DGFM-Sub',   0.6, struct('ChannelMode', 2)), ...
        makeVariant('DGFM-Align', 0.6, struct('ChannelMode', 3)), ...
        makeVariant('w/o Align',  0.6, struct('ChannelMode', 4)), ...
        makeVariant('w/o Online', 0.6, struct('FrozenAfterGen', 10)), ...
        makeVariant('w/o CFG',    0.0, struct()), ...
        makeVariant('w/o OT',     0.6, struct('UseOT', false)), ...
        makeVariant('w/o VP',     0.6, struct('UseVP', false)), ...
        makeVariant('w/o Gate',   0.6, struct('UseGate', false))};

    MTO_CMD(algos2b, probs2b, ...
        'Reps', reps2b, 'Par_Flag', ParFlag, 'Results_Num', 50, ...
        'Save_Dec', false, 'Save_Name', save2b, 'Global_Seed', seedBase);
else
    fprintf('[Skip] Exists: %s\n', save2b);
end

fprintf('\n=== EXP 2 COMPLETE ===\n');
end

function a = makeMode(name, mode)
    a = DG_FM_MFEA();
    a.Mode = mode;
    a.Name = name;
end

function a = makeVariant(name, cfgScale, cfgStruct)
    a = DG_FM_MFEA();
    a.Mode     = 3;
    a.CFGScale = cfgScale;
    a.Config   = cfgStruct;
    a.Name     = name;
end
