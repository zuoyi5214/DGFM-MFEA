function run_exp5_trace_sensitivity_runtime(RepsSens, ParFlag, Overwrite, QuickTest)
% run_exp5_trace_sensitivity_runtime - Sections 4.6 and 4.7
%   5A: Interpretability Traces (3-Channel prob, Gate pIn/pCr/rGa, PI dimProb)
%       Runs single-threaded (Par_Flag=false) so LastTrace handle state is captured.
%   5B: Hyperparameter Sensitivity (PMax, CFGScale, TrainInterval, HeunSteps)
%   5C: Clean Single-Thread Wall-Clock Runtime Benchmark (2-task / 11-task SCP / 50-task MaTSO)
%
% Usage:
%   run_exp5_trace_sensitivity_runtime()                      % Full paper settings
%   run_exp5_trace_sensitivity_runtime(1, false, true, true)  % Fast smoke test

if nargin < 1 || isempty(RepsSens),  RepsSens  = 20;    end
if nargin < 2 || isempty(ParFlag),   ParFlag   = true;  end
if nargin < 3 || isempty(Overwrite), Overwrite = false; end
if nargin < 4 || isempty(QuickTest), QuickTest = false; end

paths = exp_init();
seedBase = 2026;

%% ========================================================================
%  Exp 5A: Mechanistic Interpretability Traces (MUST run Par_Flag = false)
%  ========================================================================
save5a = fullfile(paths.resDir, 'exp5a_traces.mat');
if Overwrite || ~exist(save5a, 'file')
    fprintf('\n================ EXP 5A: INTERPRETABILITY TRACES ================\n');
    nTraceReps = iff(QuickTest, 1, 5);
    traceSpecs = { ...
        struct('Tag', 'CI_HS_MFEA',   'Prob', CEC17_MTSO1_CI_HS(), 'Host', 'MFEA'), ...
        struct('Tag', 'PI_MS_MFEA',   'Prob', CEC17_MTSO5_PI_MS(), 'Host', 'MFEA'), ...
        struct('Tag', 'NI_HS_MFEA',   'Prob', CEC17_MTSO7_NI_HS(), 'Host', 'MFEA'), ...
        struct('Tag', 'NI_LS_MFEA',   'Prob', CEC17_MTSO9_NI_LS(), 'Host', 'MFEA'), ...
        struct('Tag', 'WCCI6_MFEA',   'Prob', WCCI20_MTSO6(),      'Host', 'MFEA'), ...
        struct('Tag', 'WCCI6_MFEAII', 'Prob', WCCI20_MTSO6(),      'Host', 'MFEA-II')};
    if QuickTest
        traceSpecs = traceSpecs([1, 2, 5, 6]);
    end

    TraceData = struct();
    for s = 1:length(traceSpecs)
        sp = traceSpecs{s};
        p  = sp.Prob;
        if QuickTest, p.maxFE = 6000; end
        fprintf('  Tracing [%s] (%d reps)...\n', sp.Tag, nTraceReps);
        repTraces = cell(1, nTraceReps);
        for r = 1:nTraceReps
            rng(seedBase + r - 1);
            p.setTasks();
            if strcmp(sp.Host, 'MFEA-II')
                a = DG_FM_MFEA_II();
            else
                a = DG_FM_MFEA();
            end
            a.Mode = 3;
            a.Result_Num = 20;
            a.Config = struct('RecordTrace', true, 'TraceDimStride', iff(QuickTest, 5, 10));
            a.reset();
            a.run(p);
            repTraces{r} = a.LastTrace;
        end
        TraceData.(sp.Tag) = struct('Host', sp.Host, 'ProbName', p.Name, 'Reps', {repTraces});
    end
    save(save5a, 'TraceData');
    fprintf('Saved: %s\n', save5a);
else
    fprintf('[Skip] Exists: %s\n', save5a);
end

%% ========================================================================
%  Exp 5B: Hyperparameter Sensitivity Analysis
%  ========================================================================
save5b = fullfile(paths.resDir, 'exp5b_sensitivity.mat');
if Overwrite || ~exist(save5b, 'file')
    fprintf('\n================ EXP 5B: HYPERPARAMETER SENSITIVITY ================\n');
    sensProbs = {CEC17_MTSO1_CI_HS(), CEC17_MTSO5_PI_MS(), CEC17_MTSO7_NI_HS(), WCCI20_MTSO6()};
    if QuickTest
        sensProbs = sensProbs([1, 4]);
        for i = 1:length(sensProbs), sensProbs{i}.maxFE = 4000; end
    end

    % Default baseline + 1-factor-at-a-time sweeps
    algos5b = { ...
        makeSens('Default',      0.25, 0.6, 4, 4), ...
        makeSens('PMax-0.15',    0.15, 0.6, 4, 4), ...
        makeSens('PMax-0.35',    0.35, 0.6, 4, 4), ...
        makeSens('CFG-0.0',      0.25, 0.0, 4, 4), ...
        makeSens('CFG-0.3',      0.25, 0.3, 4, 4), ...
        makeSens('CFG-1.0',      0.25, 1.0, 4, 4), ...
        makeSens('TrainInt-2',   0.25, 0.6, 2, 4), ...
        makeSens('TrainInt-8',   0.25, 0.6, 8, 4), ...
        makeSens('Heun-2',       0.25, 0.6, 4, 2), ...
        makeSens('Heun-8',       0.25, 0.6, 4, 8)};

    MTO_CMD(algos5b, sensProbs, ...
        'Reps', RepsSens, 'Par_Flag', ParFlag, 'Results_Num', 20, ...
        'Save_Dec', false, 'Save_Name', save5b, 'Global_Seed', seedBase);
else
    fprintf('[Skip] Exists: %s\n', save5b);
end

%% ========================================================================
%  Exp 5C: Dedicated Zero-Contention Wall-Clock Runtime Benchmark
%  ========================================================================
save5c = fullfile(paths.resDir, 'exp5c_runtime.mat');
if Overwrite || ~exist(save5c, 'file')
    fprintf('\n================ EXP 5C: WALL-CLOCK RUNTIME BENCHMARK ================\n');
    repsRT = iff(QuickTest, 1, 3);

    p_c1 = CEC17_MTSO1_CI_HS();
    p_w6 = WCCI20_MTSO6();
    p_sc = SCP('SCP-25-35');
    p_ma = WCCI20_MaTSO1();
    if QuickTest
        p_c1.maxFE = 4000;
        p_w6.maxFE = 4000;
        p_sc.setParameter({num2str(p_sc.N), num2str(p_sc.N * 11 * 11 + 3 * p_sc.N * 11), '25', '35'});
        p_sc.maxFE = p_sc.N * 11 * 11 + 3 * p_sc.N * 11;
        p_ma.maxFE = 265000; % init 250k + 3 gens
    end
    rtProbs = {p_c1, p_w6, p_sc, p_ma};

    a1 = DG_FM_MFEA(); a1.Mode = 1; a1.Name = 'DGFM-M1';
    a2 = DG_FM_MFEA(); a2.Mode = 2; a2.Name = 'DGFM-M2';
    a3 = DG_FM_MFEA(); a3.Mode = 3; a3.Name = 'DGFM-M3';
    % Note: BLKT-DE is excluded from 11-task SCP / 50-task MaTSO due to its O((T*N*D)^2)
    % dynamic array growth & kmeans bottleneck in MToP; its 2-task runtime is recorded in Exp 1A/1C.
    rtAlgos = { ...
        setName(MFEA(),     'MFEA'), ...
        setName(MFEA_II(),  'MFEA-II'), ...
        setName(MFEA_AKT(), 'MFEA-AKT'), ...
        setName(MTEA_SaO(), 'MTEA-SaO'), ...
        a1, a2, a3};
    if QuickTest, rtAlgos = {setName(MFEA(), 'MFEA'), a2, a3}; end

    MTO_CMD(rtAlgos, rtProbs, ...
        'Reps', repsRT, 'Par_Flag', false, 'Results_Num', 10, ...
        'Save_Dec', false, 'Save_Name', save5c, 'Global_Seed', seedBase);
else
    fprintf('[Skip] Exists: %s\n', save5c);
end

fprintf('\n=== EXP 5 COMPLETE ===\n');
end

function a = makeSens(name, pmax, cfg, trInt, heun)
    a = DG_FM_MFEA();
    a.Mode          = 3;
    a.PMax          = pmax;
    a.CFGScale      = cfg;
    a.TrainInterval = trInt;
    a.Config        = struct('HeunSteps', heun);
    a.Name          = name;
end

function a = setName(a, name)
    a.Name = name;
end

function out = iff(cond, tVal, fVal)
    if cond, out = tVal; else, out = fVal; end
end
