function run_exp4_scalability_scp(RepsSCP, RepsMaTSO, ParFlag, Overwrite, QuickTest)
% run_exp4_scalability_scp - Section 4.5: Real-World SCP & 50-Task Scalability
%   4A: 105D Sensor Coverage Problem (SCP 29-32, 27-33, 25-35)
%   4B: 50-Task WCCI20-MaTSO1..10 Scalability Benchmark
%
% Usage:
%   run_exp4_scalability_scp()                         % Full (SCP=30, MaTSO=20)
%   run_exp4_scalability_scp(1, 1, false, true, true)  % Fast smoke test

if nargin < 1 || isempty(RepsSCP),   RepsSCP   = 30;    end
if nargin < 2 || isempty(RepsMaTSO), RepsMaTSO = 20;    end
if nargin < 3 || isempty(ParFlag),   ParFlag   = true;  end
if nargin < 4 || isempty(Overwrite), Overwrite = false; end
if nargin < 5 || isempty(QuickTest), QuickTest = false; end

paths = exp_init();
seedBase = 2026;

%% ========================================================================
%  Exp 4A: 105D Sensor Coverage Problem (SCP 29-32, 27-33, 25-35)
%  ========================================================================
save4a = fullfile(paths.resDir, 'exp4a_scp.mat');
if Overwrite || ~exist(save4a, 'file')
    fprintf('\n================ EXP 4A: 105D SENSOR COVERAGE PROBLEM ================\n');
    p_scp1 = makeSCP('SCP-29-32', 29, 32, QuickTest);
    p_scp2 = makeSCP('SCP-27-33', 27, 33, QuickTest);
    p_scp3 = makeSCP('SCP-25-35', 25, 35, QuickTest);
    scpProbs = {p_scp1, p_scp2, p_scp3};
    if QuickTest, scpProbs = {p_scp1}; end

    a_dg = DG_FM_MFEA(); a_dg.Mode = 3; a_dg.Name = 'DGFM-MFEA';
    algos4a = { ...
        a_dg, ...
        setName(MFEA(),     'MFEA'), ...
        setName(MFEA_II(),  'MFEA-II'), ...
        setName(MFMP(),     'MFMP'), ...
        setName(DEORA(),    'DEORA'), ...
        setName(MTSRA(),    'MTSRA'), ...
        setName(MTEA_SaO(), 'MTEA-SaO')};
    if QuickTest, algos4a = algos4a(1:3); end

    MTO_CMD(algos4a, scpProbs, ...
        'Reps', RepsSCP, 'Par_Flag', ParFlag, 'Results_Num', 50, ...
        'Save_Dec', false, 'Save_Name', save4a, 'Global_Seed', seedBase);
else
    fprintf('[Skip] Exists: %s\n', save4a);
end

%% ========================================================================
%  Exp 4B: 50-Task WCCI20-MaTSO1..10 Scalability
%  ========================================================================
save4b = fullfile(paths.resDir, 'exp4b_wcci20_matso.mat');
if Overwrite || ~exist(save4b, 'file')
    fprintf('\n================ EXP 4B: 50-TASK WCCI20-MaTSO1..10 ================\n');
    maProbs = { ...
        WCCI20_MaTSO1(), WCCI20_MaTSO2(), WCCI20_MaTSO3(), WCCI20_MaTSO4(), WCCI20_MaTSO5(), ...
        WCCI20_MaTSO6(), WCCI20_MaTSO7(), WCCI20_MaTSO8(), WCCI20_MaTSO9(), WCCI20_MaTSO10()};
    if QuickTest
        maProbs = {WCCI20_MaTSO1()};
        % Init uses 50*100*50 = 250,000 FEs; add 5 gens = 25,000 FEs
        maProbs{1}.maxFE = 275000;
    end

    a_dg = DG_FM_MFEA(); a_dg.Mode = 3; a_dg.Name = 'DGFM-MFEA';
    algos4b = { ...
        a_dg, ...
        setName(MFEA(),      'MFEA'), ...
        setName(KR_MTEA(),   'KR-MTEA'), ...
        setName(DTSKT(),     'DTSKT'), ...
        setName(MaTDE(),     'MaTDE'), ...
        setName(SBGA(),      'SBGA'), ...
        setName(EMaTO_MKT(), 'EMaTO-MKT')};
    if QuickTest, algos4b = algos4b(1:3); end

    MTO_CMD(algos4b, maProbs, ...
        'Reps', RepsMaTSO, 'Par_Flag', ParFlag, 'Results_Num', 50, ...
        'Save_Dec', false, 'Save_Name', save4b, 'Global_Seed', seedBase);
else
    fprintf('[Skip] Exists: %s\n', save4b);
end

fprintf('\n=== EXP 4 COMPLETE ===\n');
end

function p = makeSCP(name, nmin, nmax, QuickTest)
    p = SCP(name);
    nT = nmax - nmin + 1;
    maxFE = 1000 * 50 * nT;
    if QuickTest
        % Init uses nT*N*nT FEs; ensure at least 5 evolution gens
        maxFE = p.N * nT * nT + 5 * p.N * nT;
    end
    p.setParameter({num2str(p.N), num2str(maxFE), num2str(nmin), num2str(nmax)});
    p.maxFE = maxFE; % Ensure custom/QuickTest maxFE is not reset by SCP.setParameter
    p.Name = name;
end

function a = setName(a, name)
    a.Name = name;
end
