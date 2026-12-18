function run_exp1_main_benchmarks(Reps, ParFlag, Overwrite, QuickTest)
% run_exp1_main_benchmarks - Section 4.2: Main Benchmark Comparisons
%   1A: CEC17-MTSO (50D, 100k FE, 30 runs) vs Non-Generative SOTA EMTs
%   1B: CEC17-MTSO (50D,  50k FE, 30 runs) for Generative EMT Protocol (MFEA-VC / D-MFEA)
%   1C: WCCI20-MTSO (50D, 200k FE, 30 runs) Complex Rotated/Shifted/Hybrid Suite
%
% Usage:
%   run_exp1_main_benchmarks()                  % Full paper settings (30 runs, parallel)
%   run_exp1_main_benchmarks(30, true, false)   % Resume-safe (skips existing .mat files)
%   run_exp1_main_benchmarks(1, false, true, true) % Fast smoke test

if nargin < 1 || isempty(Reps),      Reps      = 30;    end
if nargin < 2 || isempty(ParFlag),   ParFlag   = true;  end
if nargin < 3 || isempty(Overwrite), Overwrite = false; end
if nargin < 4 || isempty(QuickTest), QuickTest = false; end

paths = exp_init();
seedBase = 2026;

%% Helper problem constructors
cec17Probs = { ...
    CEC17_MTSO1_CI_HS(), CEC17_MTSO2_CI_MS(), CEC17_MTSO3_CI_LS(), ...
    CEC17_MTSO4_PI_HS(), CEC17_MTSO5_PI_MS(), CEC17_MTSO6_PI_LS(), ...
    CEC17_MTSO7_NI_HS(), CEC17_MTSO8_NI_MS(), CEC17_MTSO9_NI_LS()};

wcci20Probs = { ...
    WCCI20_MTSO1(), WCCI20_MTSO2(), WCCI20_MTSO3(), WCCI20_MTSO4(), WCCI20_MTSO5(), ...
    WCCI20_MTSO6(), WCCI20_MTSO7(), WCCI20_MTSO8(), WCCI20_MTSO9(), WCCI20_MTSO10()};

if QuickTest
    cec17Probs  = cec17Probs(1:2);
    wcci20Probs = wcci20Probs([1, 6]);
end

%% ========================================================================
%  Exp 1A: CEC17-MTSO (100,000 FEs) vs SOTA EMTs
%  ========================================================================
save1a = fullfile(paths.resDir, 'exp1a_cec17_100k.mat');
if Overwrite || ~exist(save1a, 'file')
    fprintf('\n================ EXP 1A: CEC17-MTSO (100k FE) ================\n');
    for i = 1:length(cec17Probs)
        cec17Probs{i}.maxFE = iff(QuickTest, 4000, 100000);
    end
    algos1a = { ...
        makeDGFM('DGFM-MFEA', 3), ...
        makeBase(MFEA(),     'MFEA'), ...
        makeBase(MFEA_II(),  'MFEA-II'), ...
        makeBase(AT_MFEA(),  'AT-MFEA'), ...
        makeBase(MFEA_AKT(), 'MFEA-AKT'), ...
        makeBase(BLKT_DE(),  'BLKT-DE'), ...
        makeBase(ASCMFDE(),  'ASCMFDE'), ...
        makeBase(MTEA_SaO(), 'MTEA-SaO'), ...
        makeBase(MTES(),     'MTES')};
    if QuickTest, algos1a = algos1a(1:3); end

    MTO_CMD(algos1a, cec17Probs, ...
        'Reps', Reps, 'Par_Flag', ParFlag, 'Results_Num', 50, ...
        'Save_Dec', false, 'Save_Name', save1a, 'Global_Seed', seedBase);
else
    fprintf('[Skip] Exists: %s\n', save1a);
end

%% ========================================================================
%  Exp 1B: CEC17-MTSO (50,000 FEs) Generative EMT Protocol (cf. MFEA-VC & D-MFEA)
%  ========================================================================
save1b = fullfile(paths.resDir, 'exp1b_cec17_50k_gen.mat');
if Overwrite || ~exist(save1b, 'file')
    fprintf('\n================ EXP 1B: CEC17-MTSO (50k FE, Generative Protocol) ================\n');
    for i = 1:length(cec17Probs)
        cec17Probs{i}.maxFE = iff(QuickTest, 4000, 50000);
    end
    algos1b = { ...
        makeDGFM('DGFM-MFEA', 3), ...
        makeBase(EMEA(), 'EMEA'), ...
        makeBase(MFEA(), 'MFEA')};

    MTO_CMD(algos1b, cec17Probs, ...
        'Reps', Reps, 'Par_Flag', ParFlag, 'Results_Num', 50, ...
        'Save_Dec', false, 'Save_Name', save1b, 'Global_Seed', seedBase);
else
    fprintf('[Skip] Exists: %s\n', save1b);
end

%% ========================================================================
%  Exp 1C: WCCI20-MTSO (200,000 FEs) Complex Rotated/Shifted/Hybrid Suite
%  ========================================================================
save1c = fullfile(paths.resDir, 'exp1c_wcci20_200k.mat');
if Overwrite || ~exist(save1c, 'file')
    fprintf('\n================ EXP 1C: WCCI20-MTSO (200k FE) ================\n');
    for i = 1:length(wcci20Probs)
        wcci20Probs{i}.maxFE = iff(QuickTest, 4000, 200000);
    end
    algos1c = { ...
        makeDGFM('DGFM-MFEA', 3), ...
        makeDGFM_II('DGFM-MFEA-II', 3), ...
        makeBase(MFEA(),     'MFEA'), ...
        makeBase(MFEA_II(),  'MFEA-II'), ...
        makeBase(AT_MFEA(),  'AT-MFEA'), ...
        makeBase(MFEA_AKT(), 'MFEA-AKT'), ...
        makeBase(BLKT_DE(),  'BLKT-DE'), ...
        makeBase(ASCMFDE(),  'ASCMFDE'), ...
        makeBase(MTEA_SaO(), 'MTEA-SaO'), ...
        makeBase(MTES(),     'MTES')};
    if QuickTest, algos1c = algos1c(1:4); end

    MTO_CMD(algos1c, wcci20Probs, ...
        'Reps', Reps, 'Par_Flag', ParFlag, 'Results_Num', 50, ...
        'Save_Dec', false, 'Save_Name', save1c, 'Global_Seed', seedBase);
else
    fprintf('[Skip] Exists: %s\n', save1c);
end

fprintf('\n=== EXP 1 COMPLETE ===\n');
end

function a = makeDGFM(name, mode)
    a = DG_FM_MFEA();
    a.Mode = mode;
    a.Name = name;
end

function a = makeDGFM_II(name, mode)
    a = DG_FM_MFEA_II();
    a.Mode = mode;
    a.Name = name;
end

function a = makeBase(a, name)
    a.Name = name;
end

function out = iff(cond, tVal, fVal)
    if cond, out = tVal; else, out = fVal; end
end
