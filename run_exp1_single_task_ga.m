function run_exp1_single_task_ga(Reps, ParFlag, Overwrite)
% run_exp1_single_task_ga - Single-task control baseline (ST-GA) under identical
%   CEC17-MTSO (100k FE) and WCCI20-MTSO (200k FE) budgets and seeds (Global_Seed=2026).
%   Provides the single-task positive-transfer reference for Section 4.2.

if nargin < 1 || isempty(Reps),      Reps      = 30;    end
if nargin < 2 || isempty(ParFlag),   ParFlag   = true;  end
if nargin < 3 || isempty(Overwrite), Overwrite = false; end

paths = exp_init();
seedBase = 2026;

a_ga = GA(); a_ga.Name = 'ST-GA';

%% CEC17-MTSO (100k FE)
save1a = fullfile(paths.resDir, 'exp1a_st_ga_cec17.mat');
if Overwrite || ~exist(save1a, 'file')
    fprintf('\n=== Running ST-GA on CEC17-MTSO (100k FE, %d runs) ===\n', Reps);
    probs17 = { ...
        CEC17_MTSO1_CI_HS(), CEC17_MTSO2_CI_MS(), CEC17_MTSO3_CI_LS(), ...
        CEC17_MTSO4_PI_HS(), CEC17_MTSO5_PI_MS(), CEC17_MTSO6_PI_LS(), ...
        CEC17_MTSO7_NI_HS(), CEC17_MTSO8_NI_MS(), CEC17_MTSO9_NI_LS()};
    MTO_CMD({a_ga}, probs17, ...
        'Reps', Reps, 'Par_Flag', ParFlag, 'Results_Num', 50, ...
        'Save_Dec', false, 'Save_Name', save1a, 'Global_Seed', seedBase);
else
    fprintf('[Skip] Exists: %s\n', save1a);
end

%% WCCI20-MTSO (200k FE)
save1c = fullfile(paths.resDir, 'exp1c_st_ga_wcci20.mat');
if Overwrite || ~exist(save1c, 'file')
    fprintf('\n=== Running ST-GA on WCCI20-MTSO (200k FE, %d runs) ===\n', Reps);
    probs20 = { ...
        WCCI20_MTSO1(), WCCI20_MTSO2(), WCCI20_MTSO3(), WCCI20_MTSO4(), WCCI20_MTSO5(), ...
        WCCI20_MTSO6(), WCCI20_MTSO7(), WCCI20_MTSO8(), WCCI20_MTSO9(), WCCI20_MTSO10()};
    MTO_CMD({a_ga}, probs20, ...
        'Reps', Reps, 'Par_Flag', ParFlag, 'Results_Num', 50, ...
        'Save_Dec', false, 'Save_Name', save1c, 'Global_Seed', seedBase);
else
    fprintf('[Skip] Exists: %s\n', save1c);
end

fprintf('\n=== ST-GA BASELINE COMPLETE ===\n');
end
