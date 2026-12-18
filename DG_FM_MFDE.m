classdef DG_FM_MFDE < Algorithm
% <Multi-task> <Single-objective> <None/Constrained> <Year: 2026>
% MFDE enhanced with Dual-Guided Flow Matching (DGFM_Component)

properties (SetAccess = public)
    RMP = 0.3
    F = 0.5
    CR = 0.9
    Mode = 3           % 0:Base MFDE, 1:Local-Gauss, 2:Intra-FM, 3:Full DGFM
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
            'F: Mutation Factor', num2str(Algo.F), ...
            'CR: Crossover Rate', num2str(Algo.CR), ...
            'Mode (0:Base 1:Gauss 2:IntraFM 3:DualFM)', num2str(Algo.Mode), ...
            'PMax: Max Generative Ratio', num2str(Algo.PMax), ...
            'CFGScale: Max CFG Guidance Scale', num2str(Algo.CFGScale), ...
            'TrainInterval: Update Interval', num2str(Algo.TrainInterval), ...
            'Verbose (0/1)', num2str(Algo.Verbose)};
    end

    function Algo = setParameter(Algo, Parameter)
        i = 1;
        Algo.RMP = str2double(Parameter{i}); i = i + 1;
        Algo.F = str2double(Parameter{i}); i = i + 1;
        Algo.CR = str2double(Parameter{i}); i = i + 1;
        Algo.Mode = round(str2double(Parameter{i})); i = i + 1;
        Algo.PMax = str2double(Parameter{i}); i = i + 1;
        Algo.CFGScale = max(0, str2double(Parameter{i})); i = i + 1;
        Algo.TrainInterval = max(1, round(str2double(Parameter{i}))); i = i + 1;
        Algo.Verbose = round(str2double(Parameter{i})); i = i + 1;
    end

    function run(Algo, Prob)
        % Initialize population
        population = Initialization_MF(Algo, Prob, Individual_MF);

        dgfm = [];
        Algo.LastTrace = [];
        if Algo.Mode > 0
            D = size(population(1).Dec, 2);
            dgfm = DGFM_Component(Prob.T, D, Algo.Mode, Algo.PMax, ...
                Algo.CFGScale, Algo.TrainInterval, Algo.Verbose, Algo.Config);
        end

        while Algo.notTerminated(Prob, population)
            % Base MFDE Generation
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
                        off_t(i).MFCV = inf(1, Prob.T);
                        off_t(i).MFObj(t) = off_t(i).Obj;
                        off_t(i).MFCV(t) = off_t(i).CV;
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
        for i = 1:length(population)
            offspring(i) = population(i);

            x1 = randi(length(population));
            while x1 == i || population(x1).MFFactor ~= population(i).MFFactor
                x1 = randi(length(population));
            end
            if rand() < Algo.RMP
                x2 = randi(length(population));
                while population(x2).MFFactor == population(i).MFFactor
                    x2 = randi(length(population));
                end
                x3 = randi(length(population));
                while x3 == x2 || population(x3).MFFactor == population(i).MFFactor
                    x3 = randi(length(population));
                end
                MFFactors = [population([x1, x2, x3]).MFFactor];
                offspring(i).MFFactor = MFFactors(randi(3));
            else
                x2 = randi(length(population));
                while x2 == i || x2 == x1 || population(x2).MFFactor ~= population(i).MFFactor
                    x2 = randi(length(population));
                end
                x3 = randi(length(population));
                while x3 == i || x3 == x1 || x3 == x2 || population(x3).MFFactor ~= population(i).MFFactor
                    x3 = randi(length(population));
                end
                offspring(i).MFFactor = population(i).MFFactor;
            end

            offspring(i).Dec = population(x1).Dec + Algo.F * (population(x2).Dec - population(x3).Dec);
            offspring(i).Dec = DE_Crossover(offspring(i).Dec, population(i).Dec, Algo.CR);

            offspring(i).Dec = BoundaryClip(offspring(i).Dec);
        end
    end
end
end
