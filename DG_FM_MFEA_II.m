classdef DG_FM_MFEA_II < Algorithm
% <Multi-task> <Single-objective> <None/Constrained> <Year: 2026>
% MFEA-II enhanced with Dual-Guided Flow Matching (DGFM_Component)

properties (SetAccess = public)
    MuC = 2
    MuM = 5
    Swap = 0.5
    Mode = 3           % 0:Base MFEA-II, 1:Local-Gauss, 2:Intra-FM, 3:Full DGFM
    PMax = 0.25
    CFGScale = 0.6
    TrainInterval = 4
    Verbose = 0
    Config = struct()  % Optional ablation or trace configuration
    LastTrace = []     % Populated when Config.RecordTrace is true
end

methods
    function Parameter = getParameter(Algo)
        Parameter = { ...
            'MuC: Simulated Binary Crossover', num2str(Algo.MuC), ...
            'MuM: Polynomial Mutation', num2str(Algo.MuM), ...
            'probSwap: Variable Swap Probability', num2str(Algo.Swap), ...
            'Mode (0:Base 1:Gauss 2:IntraFM 3:DualFM)', num2str(Algo.Mode), ...
            'PMax: Max Generative Ratio', num2str(Algo.PMax), ...
            'CFGScale: Max CFG Guidance Scale', num2str(Algo.CFGScale), ...
            'TrainInterval: Update Interval', num2str(Algo.TrainInterval), ...
            'Verbose (0/1)', num2str(Algo.Verbose)};
    end

    function Algo = setParameter(Algo, Parameter)
        i = 1;
        Algo.MuC = str2double(Parameter{i}); i = i + 1;
        Algo.MuM = str2double(Parameter{i}); i = i + 1;
        Algo.Swap = str2double(Parameter{i}); i = i + 1;
        Algo.Mode = round(str2double(Parameter{i})); i = i + 1;
        Algo.PMax = str2double(Parameter{i}); i = i + 1;
        Algo.CFGScale = max(0, str2double(Parameter{i})); i = i + 1;
        Algo.TrainInterval = max(1, round(str2double(Parameter{i}))); i = i + 1;
        Algo.Verbose = round(str2double(Parameter{i})); i = i + 1;
    end

    function run(Algo, Prob)
        population = Initialization_MF(Algo, Prob, Individual_MF);

        dgfm = [];
        Algo.LastTrace = [];
        if Algo.Mode > 0
            D = size(population(1).Dec, 2);
            dgfm = DGFM_Component(Prob.T, D, Algo.Mode, Algo.PMax, ...
                Algo.CFGScale, Algo.TrainInterval, Algo.Verbose, Algo.Config);
        end

        while Algo.notTerminated(Prob, population)
            % Online RMP estimation
            subpops = struct('data', cell(1, Prob.T));
            for i = 1:length(population)
                tf = population(i).MFFactor;
                subpops(tf).data = [subpops(tf).data; population(i).Dec];
            end
            RMP = learnRMP(subpops, Prob.D);

            % Base MFEA-II Generation
            offspring = Algo.Generation(population, RMP);

            % DGFM Module 1: Pre-evaluation offspring replacement
            if ~isempty(dgfm)
                [offspring, meta] = dgfm.prepareAndInject(population, offspring);
            end

            % Task-wise offspring evaluation
            offFactors      = [offspring.MFFactor];
            offspringByTask = cell(1, Prob.T);
            taskMasks       = cell(1, Prob.T);
            for t = 1:Prob.T
                taskMasks{t} = (offFactors == t);
                off_t = offspring(taskMasks{t});
                if ~isempty(off_t)
                    off_t = Algo.Evaluation(off_t, Prob, t);
                    for i = 1:length(off_t)
                        off_t(i).MFObj = inf(1, Prob.T);
                        off_t(i).MFCV  = inf(1, Prob.T);
                        off_t(i).MFObj(t) = off_t(i).Obj;
                        off_t(i).MFCV(t)  = off_t(i).CV;
                    end
                end
                offspringByTask{t} = off_t;
            end

            % DGFM Module 2: Post-evaluation survival feedback
            if ~isempty(dgfm)
                dgfm.update(population, offspringByTask, taskMasks, meta);
            end

            offspring  = [offspringByTask{:}];
            population = Selection_MF(population, offspring, Prob);
        end
        if ~isempty(dgfm) && dgfm.RecordTrace
            Algo.LastTrace = dgfm.getTrace();
        end
    end

    function offspring = Generation(Algo, population, RMP)
        populationSize = length(population);
        offspringCount = 2 * ceil(populationSize / 2);
        offspring(1, offspringCount) = population(1);
        indorder = randperm(populationSize);
        count = 1;
        for i = 1:ceil(populationSize / 2)
            p1 = indorder(i);
            p2 = indorder(i + fix(populationSize / 2));
            rmp = RMP(population(p1).MFFactor, population(p2).MFFactor);
            offspring(count) = population(p1);
            offspring(count + 1) = population(p2);

            if (population(p1).MFFactor == population(p2).MFFactor) || rand() < rmp
                [offspring(count).Dec, offspring(count + 1).Dec] = GA_Crossover(population(p1).Dec, population(p2).Dec, Algo.MuC);
                offspring(count).Dec = GA_Mutation(offspring(count).Dec, Algo.MuM);
                offspring(count + 1).Dec = GA_Mutation(offspring(count + 1).Dec, Algo.MuM);
                swap_indicator = (rand(1, length(population(p1).Dec)) >= Algo.Swap);
                temp = offspring(count + 1).Dec(swap_indicator);
                offspring(count + 1).Dec(swap_indicator) = offspring(count).Dec(swap_indicator);
                offspring(count).Dec(swap_indicator) = temp;
                p = [p1, p2];
                offspring(count).MFFactor = population(p(randi(2))).MFFactor;
                offspring(count + 1).MFFactor = population(p(randi(2))).MFFactor;
            else
                p = [p1, p2];
                for x = 1:2
                    find_idx = find([population.MFFactor] == population(p(x)).MFFactor);
                    idx = find_idx(randi(length(find_idx)));
                    while idx == p(x)
                        idx = find_idx(randi(length(find_idx)));
                    end
                    offspring_temp = population(idx);
                    [offspring(count + x - 1).Dec, offspring_temp.Dec] = GA_Crossover(population(p(x)).Dec, population(idx).Dec, Algo.MuC);
                    offspring(count + x - 1).Dec = GA_Mutation(offspring(count + x - 1).Dec, Algo.MuM);
                    offspring_temp.Dec = GA_Mutation(offspring_temp.Dec, Algo.MuM);
                    swap_indicator = (rand(1, length(population(p(x)).Dec)) >= Algo.Swap);
                    offspring(count + x - 1).Dec(swap_indicator) = offspring_temp.Dec(swap_indicator);
                    offspring(count + x - 1).MFFactor = population(p(x)).MFFactor;
                end
            end
            for x = count:count + 1
                offspring(x).Dec = BoundaryClip(offspring(x).Dec);
            end
            count = count + 2;
        end
    end
end
end