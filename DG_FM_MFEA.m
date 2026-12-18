classdef DG_FM_MFEA < Algorithm
% <Multi-task> <Single-objective> <None/Constrained> <Year: 2026>
% MFEA enhanced with Dual-Guided Flow Matching (DGFM_Component)

properties (SetAccess = public)
    RMP = 0.3
    MuC = 2
    MuM = 5
    Mode = 3           % 0:Base MFEA, 1:Local-Gauss, 2:Intra-FM, 3:Full DGFM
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
            'RMP: Random Mating Probability', num2str(Algo.RMP), ...
            'MuC: Simulated Binary Crossover', num2str(Algo.MuC), ...
            'MuM: Polynomial Mutation', num2str(Algo.MuM), ...
            'Mode (0:Base 1:Gauss 2:IntraFM 3:DualFM)', num2str(Algo.Mode), ...
            'PMax: Max Generative Ratio', num2str(Algo.PMax), ...
            'CFGScale: Max CFG Guidance Scale', num2str(Algo.CFGScale), ...
            'TrainInterval: Update Interval', num2str(Algo.TrainInterval), ...
            'Verbose (0/1)', num2str(Algo.Verbose)};
    end

    function setParameter(Algo, Parameter)
        i = 1;
        Algo.RMP = str2double(Parameter{i}); i = i + 1;
        Algo.MuC = str2double(Parameter{i}); i = i + 1;
        Algo.MuM = str2double(Parameter{i}); i = i + 1;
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
            % Base EA Generation
            offspring = Algo.Generation(population);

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

    function offspring = Generation(Algo, population)
        populationSize = length(population);
        offspringCount = 2 * ceil(populationSize / 2);
        offspring(1, offspringCount) = population(1);
        indorder = randperm(populationSize);
        count = 1;
        for i = 1:ceil(populationSize / 2)
            p1 = indorder(i);
            p2 = indorder(i + fix(populationSize / 2));
            offspring(count) = population(p1);
            offspring(count + 1) = population(p2);

            if (population(p1).MFFactor == population(p2).MFFactor) || rand() < Algo.RMP
                [offspring(count).Dec, offspring(count + 1).Dec] = GA_Crossover(population(p1).Dec, population(p2).Dec, Algo.MuC);
                p = [p1, p2];
                offspring(count).MFFactor = population(p(randi(2))).MFFactor;
                offspring(count + 1).MFFactor = population(p(randi(2))).MFFactor;
            else
                offspring(count).Dec = GA_Mutation(population(p1).Dec, Algo.MuM);
                offspring(count + 1).Dec = GA_Mutation(population(p2).Dec, Algo.MuM);
                offspring(count).MFFactor = population(p1).MFFactor;
                offspring(count + 1).MFFactor = population(p2).MFFactor;
            end
            for x = count:count + 1
                offspring(x).Dec = BoundaryClip(offspring(x).Dec);
            end
            count = count + 2;
        end
    end
end
end