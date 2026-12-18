classdef DG_FM_MFEA_AKT < Algorithm
% <Multi-task> <Single-objective> <None> <Year: 2026>
% MFEA-AKT enhanced with Dual-Guided Flow Matching (DGFM_Component)

properties (SetAccess = public)
    RMP = 0.3
    Gap = 20
    MuC = 2
    MuM = 5
    Mode = 3           % 0:Base MFEA-AKT, 1:Local-Gauss, 2:Intra-FM, 3:Full DGFM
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
            'Gap', num2str(Algo.Gap), ...
            'MuC: Simulated Binary Crossover', num2str(Algo.MuC), ...
            'MuM: Polynomial Mutation', num2str(Algo.MuM), ...
            'Mode (0:Base 1:Gauss 2:IntraFM 3:DualFM)', num2str(Algo.Mode), ...
            'PMax: Max Generative Ratio', num2str(Algo.PMax), ...
            'CFGScale: Max CFG Guidance Scale', num2str(Algo.CFGScale), ...
            'TrainInterval: Update Interval', num2str(Algo.TrainInterval), ...
            'Verbose (0/1)', num2str(Algo.Verbose)};
    end

    function Algo = setParameter(Algo, Parameter)
        i = 1;
        Algo.RMP = str2double(Parameter{i}); i = i + 1;
        Algo.Gap = str2double(Parameter{i}); i = i + 1;
        Algo.MuC = str2double(Parameter{i}); i = i + 1;
        Algo.MuM = str2double(Parameter{i}); i = i + 1;
        Algo.Mode = round(str2double(Parameter{i})); i = i + 1;
        Algo.PMax = str2double(Parameter{i}); i = i + 1;
        Algo.CFGScale = max(0, str2double(Parameter{i})); i = i + 1;
        Algo.TrainInterval = max(1, round(str2double(Parameter{i}))); i = i + 1;
        Algo.Verbose = round(str2double(Parameter{i})); i = i + 1;
    end

    function run(Algo, Prob)
        % Initialize population
        population = Initialization_MF(Algo, Prob, Individual_AKT);
        cfb_record = [];
        for i = 1:length(population)
            population(i).isTran = 0;
            population(i).CXFactor = randi(6);
            population(i).parNum = 0;
        end

        dgfm = [];
        Algo.LastTrace = [];
        if Algo.Mode > 0
            D = size(population(1).Dec, 2);
            dgfm = DGFM_Component(Prob.T, D, Algo.Mode, Algo.PMax, ...
                Algo.CFGScale, Algo.TrainInterval, Algo.Verbose, Algo.Config);
        end

        while Algo.notTerminated(Prob, population)
            % Base MFEA-AKT Generation
            offspring = Algo.Generation(population);

            % DGFM Module 1: Pre-evaluation offspring replacement (reset AKT parent flags)
            if ~isempty(dgfm)
                [offspring, meta] = dgfm.prepareAndInject(population, offspring);
                genSlots = find(meta.originTag ~= 0);
                for k = 1:length(genSlots)
                    s = genSlots(k);
                    offspring(s).parNum = 0;
                    offspring(s).isTran = 0;
                end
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
                        off_t(i).MFObj(t) = off_t(i).Obj;
                    end
                end
                offspringByTask{t} = off_t;
            end

            % DGFM Module 2: Post-evaluation survival feedback
            if ~isempty(dgfm)
                dgfm.update(population, offspringByTask, taskMasks, meta);
            end

            offspring = [offspringByTask{:}];

            % Update best crossover operator
            imp_num = zeros(1, 6);
            for i = 1:length(offspring)
                if offspring(i).parNum ~= 0
                    cfc = offspring(i).MFObj(offspring(i).MFFactor);
                    pfc = population(offspring(i).parNum).MFObj(population(offspring(i).parNum).MFFactor);
                    if (pfc - cfc) / pfc > imp_num(offspring(i).CXFactor)
                        imp_num(offspring(i).CXFactor) = (pfc - cfc) / pfc;
                    end
                end
            end
            prcfb_count = zeros(1, 6);
            if any(imp_num)
                [~, max_idx] = max(imp_num);
            else
                if Algo.Gen <= Algo.Gap + 1
                    record_temp = cfb_record(2:Algo.Gen - 1);
                else
                    record_temp = cfb_record(Algo.Gen - Algo.Gap:Algo.Gen - 1);
                end
                unique_temp = unique(record_temp);
                hist_temp = hist(record_temp, unique_temp);
                hist_temp(hist_temp == 0) = [];
                prcfb_count(unique_temp) = prcfb_count(unique_temp) + hist_temp;
                [~, max_idx] = max(prcfb_count);
            end
            cfb_record(Algo.Gen) = max_idx;

            % Adaptive CXFactor
            for i = 1:length(offspring)
                if offspring(i).parNum ~= 0
                    cfc = offspring(i).MFObj(offspring(i).MFFactor);
                    pfc = population(offspring(i).parNum).MFObj(population(offspring(i).parNum).MFFactor);
                    if (pfc - cfc) / pfc < 0
                        offspring(i).CXFactor = max_idx;
                    end
                else
                    x = [max_idx, randi(6)];
                    offspring(i).CXFactor = x(randi(2));
                end
            end

            % Selection
            population = Selection_MF(population, offspring, Prob);
        end
        if ~isempty(dgfm) && dgfm.RecordTrace
            Algo.LastTrace = dgfm.getTrace();
        end
    end

    function offspring = Generation(Algo, population)
        indorder = randperm(length(population));
        count = 1;
        for i = 1:ceil(length(population) / 2)
            p1 = indorder(i);
            p2 = indorder(i + fix(length(population) / 2));
            offspring(count) = population(p1);
            offspring(count + 1) = population(p2);

            if (population(p1).MFFactor == population(p2).MFFactor) || rand() < Algo.RMP
                p = [p1, p2];
                if (population(p1).MFFactor == population(p2).MFFactor)
                    [offspring(count).Dec, offspring(count + 1).Dec] = GA_Crossover(population(p1).Dec, population(p2).Dec, Algo.MuC);
                    offspring(count).CXFactor = population(p1).CXFactor;
                    offspring(count + 1).CXFactor = population(p2).CXFactor;
                    offspring(count).isTran = 0;
                    offspring(count + 1).isTran = 0;
                else
                    alpha = population(p(randi(2))).CXFactor;
                    [offspring(count).Dec, offspring(count + 1).Dec] = Algo.hyberCX(population(p1).Dec, population(p2).Dec, alpha);
                    offspring(count).CXFactor = alpha;
                    offspring(count + 1).CXFactor = alpha;
                    offspring(count).isTran = 1;
                    offspring(count + 1).isTran = 1;
                end
                rand_p = p(randi(2));
                offspring(count).MFFactor = population(rand_p).MFFactor;
                if offspring(count).isTran == 1
                    offspring(count).parNum = rand_p;
                end
                rand_p = p(randi(2));
                offspring(count + 1).MFFactor = population(rand_p).MFFactor;
                if offspring(count + 1).isTran == 1
                    offspring(count + 1).parNum = rand_p;
                end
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

    function [OffDec1, OffDec2] = hyberCX(Algo, ParDec1, ParDec2, alpha)
        switch alpha
            case 1
                OffDec1 = Algo.TPCrossover(ParDec1, ParDec2);
                OffDec2 = Algo.TPCrossover(ParDec2, ParDec1);
            case 2
                OffDec1 = Algo.UFCrossover(ParDec1, ParDec2);
                OffDec2 = Algo.UFCrossover(ParDec2, ParDec1);
            case 3
                OffDec1 = Algo.ARICrossover(ParDec1, ParDec2);
                OffDec2 = Algo.ARICrossover(ParDec2, ParDec1);
            case 4
                OffDec1 = Algo.GEOCrossover(ParDec1, ParDec2);
                OffDec2 = Algo.GEOCrossover(ParDec2, ParDec1);
            case 5
                a = 0.3;
                OffDec1 = Algo.BLXACrossover(ParDec1, ParDec2, a);
                OffDec2 = Algo.BLXACrossover(ParDec2, ParDec1, a);
            case 6
                [OffDec1, OffDec2] = GA_Crossover(ParDec1, ParDec2, Algo.MuC);
        end
    end

    function OffDec = TPCrossover(~, ParDec1, ParDec2)
        i = randi([1, length(ParDec1)], 1, 1);
        j = randi([1, length(ParDec1)], 1, 1);
        if i > j
            t = i; i = j; j = t;
        end
        OffDec = [ParDec1(1:i - 1), ParDec2(i:j), ParDec1(j + 1:end)];
    end

    function OffDec = UFCrossover(~, ParDec1, ParDec2)
        i = 1;
        while i <= length(ParDec1)
            u = randi([0, 1], 1, 1);
            if u == 0
                OffDec(i) = ParDec1(i);
            else
                OffDec(i) = ParDec2(i);
            end
            i = i + 1;
        end
    end

    function OffDec = ARICrossover(~, ParDec1, ParDec2)
        i = 1; len = length(ParDec1);
        r = 0.25;
        while i <= len
            OffDec(i) = r * ParDec1(i) + (1 - r) * ParDec2(i);
            i = i + 1;
        end
    end

    function OffDec = GEOCrossover(~, ParDec1, ParDec2)
        i = 1; len = length(ParDec1);
        r = 0.2;
        while i <= len
            OffDec(i) = ParDec1(i)^r * ParDec2(i)^(1 - r);
            i = i + 1;
        end
    end

    function OffDec = BLXACrossover(~, ParDec1, ParDec2, a)
        i = 1; len = length(ParDec1);
        while i <= len
            if ParDec1(i) < ParDec2(i)
                Cmin = ParDec1(i);
                Cmax = ParDec2(i);
            else
                Cmin = ParDec2(i);
                Cmax = ParDec1(i);
            end
            I = Cmax - Cmin;
            OffDec(i) = (Cmin - I * a) + (I + 2 * I * a) * rand(1, 1);
            i = i + 1;
        end
    end
end
end
