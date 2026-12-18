classdef DGFM_Component < handle
% Dual-Guided Flow Matching (DGFM) Plug-and-Play Knowledge Transfer Component
% Host-agnostic transfer component for evolutionary multitasking (MToP).
%   Mode 1: Local Gaussian baseline
%   Mode 2: Intra-task dual-guided VP flow matching
%   Mode 3: Full DGFM (intra-task + three-channel cross-task transfer)

properties (Access = public)
    T
    D
    Mode
    PMax
    CFGScale
    TrainInterval
    Verbose
    % Optional ablation and diagnostic switches
    UseOT          = true
    UseVP          = true
    UseGate        = true
    FrozenAfterGen = 0      % 0: continual online updates; >0: freeze after given generation
    ChannelMode    = 0      % 0:Adaptive 3-Ch, 1:Full, 2:Subspace, 3:Aligned, 4:Full+Sub
    RecordTrace    = false
    TraceDimStride = 10
    Trace          = []
end

properties (Access = private)
    modelStream
    models
    prevRejected

    alphaGate = 0.25
    rFloor    = 0.08
    rGaEMA
    pIntra
    rIntraEMA
    coolIntra
    intraBackoff
    intraFailCnt

    pCross
    rCrossEMA
    coolCross
    crossBackoff
    crossFailCnt

    dimProb
    rFullEMA
    rSubEMA
    rAlignEMA
    srcScore

    hiddenDim
    trainSteps = 12
    batchSize  = 32
    lr         = 3e-3
    wd         = 2e-3
    nHeunSteps = 4
    warmupGen  = 2
    gen        = 0
end

methods
    function obj = DGFM_Component(T, D, Mode, PMax, CFGScale, TrainInterval, Verbose, Opts)
        obj.T             = T;
        obj.D             = D;
        obj.Mode          = Mode;
        obj.PMax          = PMax;
        obj.CFGScale      = max(0, CFGScale);
        obj.TrainInterval = max(1, round(TrainInterval));
        obj.Verbose       = Verbose;

        % Apply optional configuration overrides
        if nargin >= 8 && isstruct(Opts)
            if isfield(Opts, 'UseOT'),          obj.UseOT          = logical(Opts.UseOT); end
            if isfield(Opts, 'UseVP'),          obj.UseVP          = logical(Opts.UseVP); end
            if isfield(Opts, 'UseGate'),        obj.UseGate        = logical(Opts.UseGate); end
            if isfield(Opts, 'FrozenAfterGen'), obj.FrozenAfterGen = max(0, round(Opts.FrozenAfterGen)); end
            if isfield(Opts, 'ChannelMode'),    obj.ChannelMode    = round(Opts.ChannelMode); end
            if isfield(Opts, 'HeunSteps'),      obj.nHeunSteps     = max(1, round(Opts.HeunSteps)); end
            if isfield(Opts, 'RecordTrace'),    obj.RecordTrace    = logical(Opts.RecordTrace); end
            if isfield(Opts, 'TraceDimStride'), obj.TraceDimStride = max(1, round(Opts.TraceDimStride)); end
        end

        % Independent per-component RNG stream seeded from current global RNG state
        rs = rng;
        st = double(rs.State(:));
        h  = mod(double(rs.Seed) + 202631 + T * 131 + D * 17 + st(end) * 997, 2147483647);
        for idx = 1:min(length(st), 32)
            h = mod(h * 131 + st(idx), 2147483647);
        end
        seedVal = max(1, round(h));
        obj.modelStream = RandStream('mt19937ar', 'Seed', seedVal);

        % Compact hidden width H
        obj.hiddenDim = min(32, max(24, round(0.3 * D)));

        % Per-task velocity networks and rejected-offspring pools
        obj.models       = cell(1, T);
        obj.prevRejected = cell(1, T);

        % Empirical-Bayes competitive survival gate state
        obj.rGaEMA       = 0.25 * ones(1, T);
        obj.pIntra       = min(0.12, 0.50 * PMax) * ones(1, T);
        obj.rIntraEMA    = 0.25 * ones(1, T);
        obj.coolIntra    = zeros(1, T);
        obj.intraBackoff = 5 * ones(1, T);
        obj.intraFailCnt = zeros(1, T);

        obj.pCross       = min(0.06, 0.25 * PMax) * ones(1, T);
        obj.rCrossEMA    = 0.25 * ones(1, T);
        obj.coolCross    = zeros(1, T);
        obj.crossBackoff = 8 * ones(1, T);
        obj.crossFailCnt = zeros(1, T);

        % Cross-task source selection, channel routing, and subspace mask state
        obj.dimProb   = cell(T, T);
        obj.rFullEMA  = 0.30 * ones(T, T);
        obj.rSubEMA   = 0.30 * ones(T, T);
        obj.rAlignEMA = 0.30 * ones(T, T);
        obj.srcScore  = 0.30 * ones(T, T);

        % Fixed injection ratios when survival gating is disabled
        if ~obj.UseGate
            if obj.Mode == 3 && obj.T >= 2
                obj.pIntra = 0.60 * PMax * ones(1, T);
                obj.pCross = 0.40 * PMax * ones(1, T);
            else
                obj.pIntra = PMax * ones(1, T);
                obj.pCross = zeros(1, T);
            end
        end

        % Optional diagnostic trace buffer
        if obj.RecordTrace
            obj.Trace = struct( ...
                'gen',       [], ...
                'pIntra',    [], ...
                'pCross',    [], ...
                'rGaEMA',    [], ...
                'rIntraEMA', [], ...
                'rCrossEMA', [], ...
                'rFull',     [], ...
                'rSub',      [], ...
                'rAlign',    [], ...
                'chProb',    [], ...
                'dimGen',    [], ...
                'dimProb',   {{}});
        end
    end

    function tr = getTrace(obj)
        tr = obj.Trace;
    end

    function [offspring, meta] = prepareAndInject(obj, population, offspring)
        % Module 1 (Pre-Evaluation): update local flow models and replace selected offspring
        obj.gen = obj.gen + 1;
        effCfg  = obj.CFGScale * (0.10 + 0.90 * min(1.0, obj.gen / 120.0));

        popFactors = [population.MFFactor];
        offFactors = [offspring.MFFactor];

        % Update standardized local coordinate frames
        taskDecs  = cell(1, obj.T);
        taskStats = cell(1, obj.T);
        for t = 1:obj.T
            pop_t = population(popFactors == t);
            if length(pop_t) < 6
                continue;
            end
            sortedDec   = obj.SortTaskPop(pop_t);
            taskDecs{t} = sortedDec;

            nHalf = max(5, ceil(0.5 * size(sortedDec, 1)));
            mu_t  = mean(sortedDec(1:nHalf, :), 1);
            sd_t  = max(std(sortedDec(1:nHalf, :), 0, 1), 1e-8);
            taskStats{t} = struct('mu', mu_t, 'sd', sd_t);
        end

        % Continual warm-start OT-CFM training
        allowTrain = (obj.FrozenAfterGen <= 0) || (obj.gen <= obj.FrozenAfterGen);
        if allowTrain && (obj.Mode == 2 || obj.Mode == 3) && obj.gen >= obj.warmupGen && ...
           (obj.gen == obj.warmupGen || mod(obj.gen - obj.warmupGen, obj.TrainInterval) == 0)
            for t = 1:obj.T
                if isempty(taskDecs{t}), continue; end
                [Y_pos, probPos, Y_neg] = obj.BuildPreferenceClouds( ...
                    taskDecs{t}, obj.prevRejected{t}, taskStats{t});
                if size(Y_pos, 1) < 8 || size(Y_neg, 1) < 6
                    continue;
                end
                if isempty(obj.models{t})
                    obj.models{t} = obj.InitCFGResMLP(obj.D, obj.hiddenDim);
                    stepsNow = obj.trainSteps * 2;
                else
                    stepsNow = obj.trainSteps;
                end
                obj.models{t} = obj.TrainCFGResMLP( ...
                    obj.models{t}, Y_pos, probPos, Y_neg, stepsNow);
            end
        end

        % Offspring provenance tags: 0=Host, 1=Intra, 2=Full, 3=Subspace, 4=Aligned
        nTotalOff         = length(offspring);
        meta.originTag    = zeros(1, nTotalOff);
        meta.srcTag       = zeros(1, nTotalOff);
        meta.maskTag      = false(nTotalOff, obj.D);
        meta.isIntraProbe = false(1, obj.T);
        meta.isCrossProbe = false(1, obj.T);

        if obj.gen < obj.warmupGen
            return;
        end

        % Per-generation sample cache
        poolFlow    = cell(1, obj.T);
        poolMuBar   = cell(1, obj.T);
        poolVpScale = cell(1, obj.T);

        for t = 1:obj.T
            if isempty(taskStats{t}), continue; end
            idx_t  = find(offFactors == t);
            nOff_t = length(idx_t);
            if nOff_t < 6, continue; end
            maxCap = min(nOff_t, max(4, floor(obj.PMax * nOff_t)));

            % Cross-task injection count
            nCross = 0;
            if obj.Mode == 3 && obj.T >= 2 && ~isempty(obj.models{t})
                if obj.coolCross(t) > 0
                    obj.coolCross(t) = obj.coolCross(t) - 1;
                    if obj.coolCross(t) == 0
                        nCross = min(4, maxCap);
                        meta.isCrossProbe(t) = true;
                    end
                else
                    nCross = round(obj.pCross(t) * nOff_t);
                end
            end

            % Intra-task injection count
            nIntra = 0;
            if obj.coolIntra(t) > 0
                obj.coolIntra(t) = obj.coolIntra(t) - 1;
                if obj.coolIntra(t) == 0
                    nIntra = min(4, maxCap);
                    meta.isIntraProbe(t) = true;
                end
            else
                nIntra = round(obj.pIntra(t) * nOff_t);
            end

            % Shared budget reconciliation
            if nIntra + nCross > maxCap
                if meta.isCrossProbe(t)
                    nCross = min(4, maxCap);
                    nIntra = min(nIntra, max(0, maxCap - nCross));
                elseif meta.isIntraProbe(t)
                    nIntra = min(4, maxCap);
                    nCross = min(nCross, max(0, maxCap - nIntra));
                else
                    wCr = (obj.rCrossEMA(t)^2) / (obj.rCrossEMA(t)^2 + obj.rIntraEMA(t)^2 + 1e-8);
                    wCr = min(0.50, wCr);
                    if wCr >= 0.08
                        nCross = min(nCross, max(2, round(wCr * maxCap)));
                    else
                        nCross = min(nCross, round(wCr * maxCap));
                    end
                    nIntra = min(nIntra, max(0, maxCap - nCross));
                end
            end

            nGenTotal = nIntra + nCross;
            if nGenTotal <= 0, continue; end

            permSlots = idx_t(randperm(obj.modelStream, nOff_t, nGenTotal));
            cursor    = 0;

            % Branch 1: Intra-task generation
            if nIntra > 0
                if obj.Mode == 1 || isempty(obj.models{t})
                    Z = randn(obj.modelStream, nIntra, obj.D);
                    candIntra = taskStats{t}.mu + taskStats{t}.sd .* Z;
                else
                    if isempty(poolFlow{t}) || size(poolFlow{t}, 1) < nIntra
                        [poolFlow{t}, poolMuBar{t}, poolVpScale{t}] = obj.SampleIntraVPCFG( ...
                            obj.models{t}, taskStats{t}, max(32, nIntra), effCfg, obj.nHeunSteps);
                    end
                    pickIn    = randperm(obj.modelStream, size(poolFlow{t}, 1), nIntra);
                    candIntra = poolFlow{t}(pickIn, :);
                end
                for k = 1:nIntra
                    slot = permSlots(cursor + k);
                    offspring(slot).Dec      = BoundaryClip(candIntra(k, :));
                    offspring(slot).MFFactor = t;
                    meta.originTag(slot)     = 1;
                end
                cursor = cursor + nIntra;
            end

            % Branch 2: Three-channel cross-task transfer
            if nCross > 0
                s = obj.SelectSourceTask(t);
                if s > 0 && ~isempty(obj.models{s}) && ~isempty(taskStats{s})
                    if isempty(obj.dimProb{s, t})
                        obj.dimProb{s, t} = 0.35 * ones(1, obj.D);
                    end

                    % Adaptive channel routing
                    chScores = [obj.rFullEMA(s, t), obj.rSubEMA(s, t), obj.rAlignEMA(s, t)];
                    chW      = chScores / (sum(chScores) + 1e-8);
                    chW      = max(0.10, chW);
                    chW      = chW / sum(chW);
                    chCdf    = cumsum(chW);

                    chType = zeros(nCross, 1);
                    if obj.ChannelMode == 1
                        chType(:) = 2;
                    elseif obj.ChannelMode == 2
                        chType(:) = 3;
                    elseif obj.ChannelMode == 3
                        chType(:) = 4;
                    elseif obj.ChannelMode == 4
                        % Positional channels only
                        wfPos = obj.rFullEMA(s, t) / (obj.rFullEMA(s, t) + obj.rSubEMA(s, t) + 1e-8);
                        wfPos = max(0.15, min(0.85, wfPos));
                        for k = 1:nCross
                            if meta.isCrossProbe(t) && nCross >= 2
                                if k <= floor(nCross / 2), chType(k) = 2; else, chType(k) = 3; end
                            else
                                if rand(obj.modelStream) < wfPos, chType(k) = 2; else, chType(k) = 3; end
                            end
                        end
                    else
                        for k = 1:nCross
                            if meta.isCrossProbe(t) && nCross >= 3
                                if k == 1
                                    chType(k) = 2;
                                elseif k == 2
                                    chType(k) = 3;
                                elseif k == 3
                                    chType(k) = 4;
                                else
                                    [~, bestCh] = max(chScores);
                                    chType(k) = bestCh + 1;
                                end
                            else
                                r = rand(obj.modelStream);
                                if r <= chCdf(1)
                                    chType(k) = 2;
                                elseif r <= chCdf(2)
                                    chType(k) = 3;
                                else
                                    chType(k) = 4;
                                end
                            end
                        end
                    end

                    idxPos   = find(chType == 2 | chType == 3);
                    idxAlign = find(chType == 4);
                    candCross = zeros(nCross, obj.D);
                    maskCross = false(nCross, obj.D);

                    % Channels 1 & 2: full-space and subspace anchor flows
                    if ~isempty(idxPos)
                        nPosC = length(idxPos);
                        if isempty(poolFlow{s})
                            [poolFlow{s}, poolMuBar{s}, poolVpScale{s}] = obj.SampleIntraVPCFG( ...
                                obj.models{s}, taskStats{s}, 32, effCfg, obj.nHeunSteps);
                        end

                        nPoolS    = size(poolFlow{s}, 1);
                        idxAnc    = randi(obj.modelStream, nPoolS, nPosC, 1);
                        X_anchors = max(min(poolFlow{s}(idxAnc, :), 1.0), 0.0);

                        gp     = obj.dimProb{s, t};
                        G_mask = zeros(nPosC, obj.D);
                        for j = 1:nPosC
                            if chType(idxPos(j)) == 2
                                if rand(obj.modelStream) < 0.55
                                    lam = 1.0;
                                else
                                    lam = 0.5 + 0.5 * rand(obj.modelStream);
                                end
                                G_mask(j, :) = lam;
                                maskCross(idxPos(j), :) = true;
                            else
                                m = (rand(obj.modelStream, 1, obj.D) < gp);
                                if ~any(m)
                                    m(randi(obj.modelStream, obj.D)) = true;
                                elseif all(m)
                                    m(randi(obj.modelStream, obj.D)) = false;
                                end
                                G_mask(j, :) = double(m);
                                maskCross(idxPos(j), :) = m;
                            end
                        end

                        needTargetPool = any(any(G_mask < 1.0 - 1e-9, 2));
                        if needTargetPool && isempty(poolFlow{t})
                            [poolFlow{t}, poolMuBar{t}, poolVpScale{t}] = obj.SampleIntraVPCFG( ...
                                obj.models{t}, taskStats{t}, 32, effCfg, obj.nHeunSteps);
                        end

                        candPos = obj.SampleCompositionalODE( ...
                            obj.models{t}, taskStats{t}, X_anchors, G_mask, ...
                            effCfg, obj.nHeunSteps, poolMuBar{t}, poolVpScale{t});
                        candCross(idxPos, :) = candPos;
                    end

                    % Channel 3: canonical aligned velocity composition
                    if ~isempty(idxAlign)
                        if isempty(poolFlow{t})
                            [poolFlow{t}, poolMuBar{t}, poolVpScale{t}] = obj.SampleIntraVPCFG( ...
                                obj.models{t}, taskStats{t}, 32, effCfg, obj.nHeunSteps);
                        end
                        candAl = obj.SampleAlignedCompositionalODE( ...
                            obj.models{t}, obj.models{s}, taskStats{t}, length(idxAlign), ...
                            effCfg, obj.nHeunSteps, poolMuBar{t}, poolVpScale{t});
                        candCross(idxAlign, :) = candAl;
                    end

                    for k = 1:nCross
                        slot = permSlots(cursor + k);
                        offspring(slot).Dec      = BoundaryClip(candCross(k, :));
                        offspring(slot).MFFactor = t;
                        meta.srcTag(slot)        = s;
                        meta.originTag(slot)     = chType(k);
                        meta.maskTag(slot, :)    = maskCross(k, :);
                    end
                end
            end
        end
    end

    function update(obj, population, offspringByTask, taskMasks, meta)
        % Module 2 (Post-Evaluation): update rejected pools, survival gates, routing, and masks
        popFactors = [population.MFFactor];

        for t = 1:obj.T
            pop_t = population(popFactors == t);
            off_t = offspringByTask{t};
            if isempty(off_t) || isempty(pop_t), continue; end

            m_t    = taskMasks{t};
            oTag_t = meta.originTag(m_t);
            sTag_t = meta.srcTag(m_t);
            mTag_t = meta.maskTag(m_t, :);

            survMask = obj.ComputeSurvivalMask(pop_t, off_t);

            % Update rejected-offspring pool
            rejOff = off_t(~survMask);
            if ~isempty(rejOff)
                rejDec = vertcat(rejOff.Dec);
                if size(rejDec, 1) > 60
                    pickRej = randperm(obj.modelStream, size(rejDec, 1), 60);
                    rejDec  = rejDec(pickRej, :);
                end
                obj.prevRejected{t} = rejDec;
            end

            if obj.gen < obj.warmupGen, continue; end

            gaIdx = (oTag_t == 0);
            inIdx = (oTag_t == 1);
            crIdx = (oTag_t == 2 | oTag_t == 3 | oTag_t == 4);

            if any(gaIdx)
                obj.rGaEMA(t) = (1 - obj.alphaGate) * obj.rGaEMA(t) + ...
                                obj.alphaGate * mean(survMask(gaIdx));
            end

            if any(inIdx)
                rIn = mean(survMask(inIdx));
                if obj.UseGate
                    [obj.pIntra(t), obj.rIntraEMA(t), obj.coolIntra(t), obj.intraBackoff(t), obj.intraFailCnt(t)] = ...
                        obj.UpdateCompetitiveGate( ...
                            obj.pIntra(t), obj.rIntraEMA(t), rIn, obj.rGaEMA(t), obj.PMax, ...
                            meta.isIntraProbe(t), obj.intraBackoff(t), 16, obj.intraFailCnt(t), ...
                            obj.alphaGate, sum(inIdx));
                else
                    obj.rIntraEMA(t) = (1 - obj.alphaGate) * obj.rIntraEMA(t) + obj.alphaGate * rIn;
                end
            end

            if obj.Mode == 3 && any(crIdx)
                rCr = mean(survMask(crIdx));
                if obj.UseGate
                    [obj.pCross(t), obj.rCrossEMA(t), obj.coolCross(t), obj.crossBackoff(t), obj.crossFailCnt(t)] = ...
                        obj.UpdateCompetitiveGate( ...
                            obj.pCross(t), obj.rCrossEMA(t), rCr, obj.rGaEMA(t), 0.5 * obj.PMax, ...
                            meta.isCrossProbe(t), obj.crossBackoff(t), 32, obj.crossFailCnt(t), ...
                            obj.alphaGate, sum(crIdx));
                else
                    obj.rCrossEMA(t) = (1 - obj.alphaGate) * obj.rCrossEMA(t) + obj.alphaGate * rCr;
                end

                usedSources = unique(sTag_t(crIdx));
                for idxS = 1:length(usedSources)
                    s = usedSources(idxS);
                    if s <= 0, continue; end
                    sAll = crIdx & (sTag_t == s);
                    obj.srcScore(s, t) = 0.80 * obj.srcScore(s, t) + 0.20 * mean(survMask(sAll));

                    fullMask  = (oTag_t == 2) & (sTag_t == s);
                    subMask   = (oTag_t == 3) & (sTag_t == s);
                    alignMask = (oTag_t == 4) & (sTag_t == s);

                    if any(fullMask)
                        obj.rFullEMA(s, t) = (1 - obj.alphaGate) * obj.rFullEMA(s, t) + ...
                                             obj.alphaGate * mean(survMask(fullMask));
                    end
                    if any(alignMask)
                        obj.rAlignEMA(s, t) = (1 - obj.alphaGate) * obj.rAlignEMA(s, t) + ...
                                              obj.alphaGate * mean(survMask(alignMask));
                    end
                    if any(subMask)
                        survSub  = survMask(subMask);
                        masksSub = double(mTag_t(subMask, :));
                        obj.rSubEMA(s, t) = (1 - obj.alphaGate) * obj.rSubEMA(s, t) + ...
                                            obj.alphaGate * mean(survSub);

                        gp = obj.dimProb{s, t};
                        if any(survSub) && ~all(survSub)
                            adv     = double(survSub(:)) - mean(survSub);
                            dimGrad = (adv' * masksSub) / length(survSub);
                            gp      = gp + 0.30 * dimGrad;
                        elseif all(survSub)
                            gp = gp + 0.08 * mean(masksSub, 1);
                        else
                            gp = gp - 0.04 * mean(masksSub, 1);
                        end
                        obj.dimProb{s, t} = max(0.05, min(0.95, gp));
                    end
                end
            end
        end

        if obj.RecordTrace
            obj.Trace.gen(end + 1, 1)       = obj.gen;
            obj.Trace.pIntra(end + 1, :)    = obj.pIntra;
            obj.Trace.pCross(end + 1, :)    = obj.pCross;
            obj.Trace.rGaEMA(end + 1, :)    = obj.rGaEMA;
            obj.Trace.rIntraEMA(end + 1, :) = obj.rIntraEMA;
            obj.Trace.rCrossEMA(end + 1, :) = obj.rCrossEMA;

            if obj.T == 2
                rf = [obj.rFullEMA(2, 1), obj.rFullEMA(1, 2)];
                rs = [obj.rSubEMA(2, 1),  obj.rSubEMA(1, 2)];
                ra = [obj.rAlignEMA(2, 1), obj.rAlignEMA(1, 2)];
                obj.Trace.rFull(end + 1, :)  = rf;
                obj.Trace.rSub(end + 1, :)   = rs;
                obj.Trace.rAlign(end + 1, :) = ra;

                pRow = zeros(1, 6);
                for tt = 1:2
                    sc = [rf(tt), rs(tt), ra(tt)];
                    w  = max(0.10, sc / (sum(sc) + 1e-8));
                    w  = w / sum(w);
                    pRow((tt - 1) * 3 + (1:3)) = w;
                end
                obj.Trace.chProb(end + 1, :) = pRow;

                if mod(obj.gen, obj.TraceDimStride) == 0 || obj.gen == obj.warmupGen
                    obj.Trace.dimGen(end + 1, 1) = obj.gen;
                    d21 = 0.35 * ones(1, obj.D);
                    d12 = 0.35 * ones(1, obj.D);
                    if ~isempty(obj.dimProb{2, 1}), d21 = obj.dimProb{2, 1}; end
                    if ~isempty(obj.dimProb{1, 2}), d12 = obj.dimProb{1, 2}; end
                    obj.Trace.dimProb{end + 1} = [d21; d12];
                end
            end
        end

        if obj.Verbose && mod(obj.gen, 50) == 0
            if obj.Mode == 3 && obj.T == 2
                g21 = 0.35; g12 = 0.35;
                if ~isempty(obj.dimProb{2, 1}), g21 = mean(obj.dimProb{2, 1}); end
                if ~isempty(obj.dimProb{1, 2}), g12 = mean(obj.dimProb{1, 2}); end
                fprintf('[Gen %3d | M%d] pIn=[%s] pCr=[%s] rGa=[%s] rIn=[%s] rCr=[%s] rCh1=[%.2f %.2f %.2f] bo=[%d %d] gMean=[%.2f %.2f]\n', ...
                    obj.gen, obj.Mode, ...
                    num2str(obj.pIntra, '%.2f '), num2str(obj.pCross, '%.2f '), ...
                    num2str(obj.rGaEMA, '%.2f '), num2str(obj.rIntraEMA, '%.2f '), num2str(obj.rCrossEMA, '%.2f '), ...
                    obj.rFullEMA(2, 1), obj.rSubEMA(2, 1), obj.rAlignEMA(2, 1), ...
                    obj.crossBackoff(1), obj.crossBackoff(2), g21, g12);
            else
                fprintf('[Gen %3d | M%d] pIn=[%.2f] pCr=[%.2f] rGa=[%.2f] rIn=[%.2f] rCr=[%.2f]\n', ...
                    obj.gen, obj.Mode, mean(obj.pIntra), mean(obj.pCross), ...
                    mean(obj.rGaEMA), mean(obj.rIntraEMA), mean(obj.rCrossEMA));
            end
        end
    end
end

methods (Access = private)
    %% Empirical-Bayes Competitive Survival Gate
    function [pNew, rEMA, coolNew, backoffNew, failNew] = UpdateCompetitiveGate( ...
            obj, pCur, rEMA, rNow, rGaRef, pCap, isProbe, backoffCur, backoffMax, failCur, alpha, nBatch)
        backoffNew = backoffCur;
        failNew    = failCur;
        coolNew    = 0;
        rBase      = max(rGaRef, obj.rFloor);

        if isProbe
            % Empirical-Bayes probe evaluation
            if rNow > 0 && rNow >= max(0.50 * rGaRef, 0.20)
                rEff       = (rNow * nBatch + 1.0 * rGaRef) / (nBatch + 2.0);
                rEMA       = max(rEMA, rEff);
                pNew       = max(0.04, 0.25 * pCap);
                backoffNew = min(backoffCur, max(5, floor(backoffMax / 4)));
                failNew    = 0;
            else
                rEMA    = (1 - alpha) * rEMA + alpha * rNow;
                pNew    = 0.0;
                failNew = failCur + 1;
                if failNew >= 2
                    backoffNew = min(backoffMax, backoffCur * 2);
                    failNew    = 0;
                end
                coolNew = backoffNew;
            end
            return;
        end

        % Regular competitive survival update
        rEMA = (1 - alpha) * rEMA + alpha * rNow;
        if rNow > 0
            share   = (rEMA^2) / (rEMA^2 + rBase^2 + 1e-8);
            pTarget = pCap * min(1.0, 2.0 * share);
            pNew    = (1 - alpha) * pCur + alpha * pTarget;
            if share >= 0.35
                backoffNew = min(backoffCur, max(5, floor(backoffMax / 4)));
                failNew    = 0;
            end
        else
            pNew = (1 - alpha) * pCur;
        end

        if pNew < 0.015
            pNew    = 0.0;
            coolNew = backoffNew;
        end
    end

    %% Ranking, Preference Clouds, and Source Selection
    function sortedDec = SortTaskPop(~, pop_t)
        N    = length(pop_t);
        decs = vertcat(pop_t.Dec);
        objs = [pop_t.Obj]';
        cvs  = [pop_t.CV]';
        if isempty(cvs) || length(cvs) ~= N
            cvs = zeros(N, 1);
        end
        [~, order] = sortrows([cvs, objs], [1, 2]);
        sortedDec  = decs(order, :);
    end

    function survMask = ComputeSurvivalMask(~, pop_t, off_t)
        nPop    = length(pop_t);
        nOff    = length(off_t);
        allInds = [pop_t, off_t];
        objs    = [allInds.Obj]';
        cvs     = [allInds.CV]';
        if isempty(cvs) || length(cvs) ~= (nPop + nOff)
            cvs = zeros(nPop + nOff, 1);
        end
        [~, order] = sortrows([cvs, objs], [1, 2]);
        survived   = false(1, nPop + nOff);
        survived(order(1:nPop)) = true;
        survMask   = survived(nPop + 1:end);
    end

    function [Y_pos, probPos, Y_neg] = BuildPreferenceClouds(~, sortedDec, rejDec, stat)
        N     = size(sortedDec, 1);
        nPos  = max(8, ceil(0.50 * N));
        X_pos = sortedDec(1:nPos, :);
        Y_pos = max(min((X_pos - stat.mu) ./ stat.sd, 4.0), -4.0);

        w       = exp(-1.2 * linspace(0, 1, nPos))';
        probPos = w / sum(w);

        nBot  = max(6, ceil(0.30 * N));
        X_bot = sortedDec(N - nBot + 1:end, :);
        if ~isempty(rejDec)
            X_neg = [rejDec; X_bot];
        else
            X_neg = X_bot;
        end
        Y_neg = max(min((X_neg - stat.mu) ./ stat.sd, 3.5), -3.5);
    end

    function s = SelectSourceTask(obj, t)
        if obj.T < 2
            s = 0;
        elseif obj.T == 2
            s = 3 - t;
        else
            others = [1:t-1, t+1:obj.T];
            if rand(obj.modelStream) < 0.20
                s = others(randi(obj.modelStream, length(others)));
            else
                sc  = obj.srcScore(others, t);
                p   = exp(3.0 * (sc - max(sc)));
                p   = p / sum(p);
                idx = find(rand(obj.modelStream) <= cumsum(p), 1, 'first');
                if isempty(idx), idx = length(others); end
                s = others(idx);
            end
        end
    end

    %% Low-Rank ResMLP Flow Matching and Compositional ODEs
    function net = InitCFGResMLP(obj, D, H)
        inDim    = D + 10;
        net.D    = D;
        net.H    = H;
        net.step = 0;

        net.W1 = randn(obj.modelStream, H, inDim) * sqrt(2 / inDim);
        net.b1 = zeros(H, 1);
        net.W2 = randn(obj.modelStream, H, H) * sqrt(2 / H);
        net.b2 = zeros(H, 1);

        % Zero-initialize output layer
        net.W3 = zeros(D, H);
        net.b3 = zeros(D, 1);

        fields = {'W1', 'b1', 'W2', 'b2', 'W3', 'b3'};
        for i = 1:length(fields)
            f = fields{i};
            net.m.(f) = zeros(size(net.(f)));
            net.v.(f) = zeros(size(net.(f)));
        end
    end

    function tEmb = TimeEmbed(~, tRow)
        freqs  = [1; 2; 4; 8] * pi;
        angles = freqs * tRow;
        tEmb   = [sin(angles); cos(angles)];
    end

    function V = ForwardCFG(obj, net, X_col, tRow, cMat)
        tEmb = obj.TimeEmbed(tRow);
        Xin  = [X_col; tEmb; cMat];

        Z1 = net.W1 * Xin + net.b1;
        S1 = 1 ./ (1 + exp(-max(min(Z1, 30), -30)));
        A1 = Z1 .* S1;

        Z2 = net.W2 * A1 + net.b2;
        S2 = 1 ./ (1 + exp(-max(min(Z2, 30), -30)));
        A2 = A1 + (Z2 .* S2);

        V = net.W3 * A2 + net.b3;
    end

    function [Z_out, Y_out] = PairMinibatchOT(~, Z, Y)
        B     = size(Z, 1);
        sqZ   = sum(Z.^2, 2);
        sqY   = sum(Y.^2, 2)';
        C     = max(0, sqZ + sqY - 2 * (Z * Y'));
        pairs = matchpairs(C, 1e9);
        if size(pairs, 1) == B
            Z_out = Z(pairs(:, 1), :);
            Y_out = Y(pairs(:, 2), :);
        else
            Z_out = Z;
            Y_out = Y;
        end
    end

    function net = TrainCFGResMLP(obj, net, Y_pos, probPos, Y_neg, nSteps)
        [Mp, D] = size(Y_pos);
        Mn      = size(Y_neg, 1);
        Bp      = min(floor(obj.batchSize / 2), Mp);
        Bn      = min(floor(obj.batchSize / 2), Mn);
        B       = Bp + Bn;

        cdfPos   = cumsum(probPos);
        beta1    = 0.9;
        beta2    = 0.999;
        epsAdam  = 1e-8;
        posNoise = 0.12;
        negNoise = 0.12;

        cMat = [[ones(1, Bp); zeros(1, Bp)], [zeros(1, Bn); ones(1, Bn)]];

        for s = 1:nSteps
            u    = rand(obj.modelStream, Bp, 1);
            idxP = min(sum(u > cdfPos', 2) + 1, Mp);
            idxN = randi(obj.modelStream, Mn, Bn, 1);

            Yp_b = Y_pos(idxP, :) + posNoise * randn(obj.modelStream, Bp, D);
            Yn_b = Y_neg(idxN, :) + negNoise * randn(obj.modelStream, Bn, D);
            Zp_b = randn(obj.modelStream, Bp, D);
            Zn_b = randn(obj.modelStream, Bn, D);

            if obj.UseOT
                [Zp_b, Yp_b] = obj.PairMinibatchOT(Zp_b, Yp_b);
                [Zn_b, Yn_b] = obj.PairMinibatchOT(Zn_b, Yn_b);
            end

            X0       = [Zp_b; Zn_b]';
            X1       = [Yp_b; Yn_b]';
            tRow     = rand(obj.modelStream, 1, B);
            Xt       = X0 .* (1 - tRow) + X1 .* tRow;
            U_target = X1 - X0;

            % Forward
            tEmb = obj.TimeEmbed(tRow);
            Xin  = [Xt; tEmb; cMat];

            Z1 = net.W1 * Xin + net.b1;
            S1 = 1 ./ (1 + exp(-max(min(Z1, 30), -30)));
            A1 = Z1 .* S1;

            Z2 = net.W2 * A1 + net.b2;
            S2 = 1 ./ (1 + exp(-max(min(Z2, 30), -30)));
            A2 = A1 + (Z2 .* S2);

            V = net.W3 * A2 + net.b3;

            % Backward
            dV   = (V - U_target) / (B * D);
            g.W3 = dV * A2';
            g.b3 = sum(dV, 2);

            dA2  = net.W3' * dV;
            dZ2  = dA2 .* (S2 .* (1 + Z2 .* (1 - S2)));
            g.W2 = dZ2 * A1';
            g.b2 = sum(dZ2, 2);

            dA1  = dA2 + net.W2' * dZ2;
            dZ1  = dA1 .* (S1 .* (1 + Z1 .* (1 - S1)));
            g.W1 = dZ1 * Xin';
            g.b1 = sum(dZ1, 2);

            % AdamW update
            net.step = net.step + 1;
            bc1 = 1 - beta1^net.step;
            bc2 = 1 - beta2^net.step;

            wFields = {'W1', 'W2', 'W3'};
            bFields = {'b1', 'b2', 'b3'};
            for k = 1:3
                wf = wFields{k};
                gw = g.(wf);
                gn = norm(gw, 'fro');
                if gn > 5.0, gw = gw * (5.0 / gn); end
                net.m.(wf) = beta1 * net.m.(wf) + (1 - beta1) * gw;
                net.v.(wf) = beta2 * net.v.(wf) + (1 - beta2) * (gw.^2);
                net.(wf)   = net.(wf) * (1 - obj.lr * obj.wd) - obj.lr * (net.m.(wf) / bc1) ./ (sqrt(net.v.(wf) / bc2) + epsAdam);

                bf = bFields{k};
                gb = g.(bf);
                gn = norm(gb);
                if gn > 5.0, gb = gb * (5.0 / gn); end
                net.m.(bf) = beta1 * net.m.(bf) + (1 - beta1) * gb;
                net.v.(bf) = beta2 * net.v.(bf) + (1 - beta2) * (gb.^2);
                net.(bf)   = net.(bf) - obj.lr * (net.m.(bf) / bc1) ./ (sqrt(net.v.(bf) / bc2) + epsAdam);
            end
        end
    end

    function [X_dec, muBar, vpScale] = SampleIntraVPCFG(obj, net, stat, nSamples, maxCfgScale, nSteps)
        % Second-order Heun integration with bounded variance-preserving decoding
        D     = net.D;
        M_int = max(nSamples, 32);
        X     = randn(obj.modelStream, D, M_int);
        wRow  = rand(obj.modelStream, 1, M_int) * maxCfgScale;

        cPos = [ones(1, M_int); zeros(1, M_int)];
        cNeg = [zeros(1, M_int); ones(1, M_int)];
        dt   = 1.0 / nSteps;

        for step = 0:nSteps-1
            t0 = repmat(step * dt, 1, M_int);
            t1 = repmat((step + 1) * dt, 1, M_int);

            vp0 = obj.ForwardCFG(net, X, t0, cPos);
            vn0 = obj.ForwardCFG(net, X, t0, cNeg);
            k1  = max(min(vp0 + wRow .* (vp0 - vn0), 6.0), -6.0);

            X_pred = X + dt * k1;

            vp1 = obj.ForwardCFG(net, X_pred, t1, cPos);
            vn1 = obj.ForwardCFG(net, X_pred, t1, cNeg);
            k2  = max(min(vp1 + wRow .* (vp1 - vn1), 6.0), -6.0);

            X = X + 0.5 * dt * (k1 + k2);
        end

        X_batch = X';
        muBar   = mean(X_batch, 1);
        sd_g    = std(X_batch, 0, 1);
        if obj.UseVP
            vpScale = min(max(sd_g, 0.95), 1.25) ./ (sd_g + 1e-8);
        else
            vpScale = ones(1, D);
        end
        X_vp    = muBar + vpScale .* (X_batch - muBar);

        X_dec = stat.mu + stat.sd .* X_vp(1:nSamples, :);
    end

    function X_out = SampleCompositionalODE(obj, net_t, stat_t, X_anchors, G_mask, ...
            maxCfgScale, nSteps, muBar_t, vpScale_t)
        % Decision-space compositional flow ODE (Channels 1 & 2)
        nC    = size(X_anchors, 1);
        D     = net_t.D;
        X_out = zeros(nC, D);

        bypassIdx = all(G_mask >= 1.0 - 1e-9, 2);
        if any(bypassIdx)
            X_out(bypassIdx, :) = X_anchors(bypassIdx, :);
        end
        odeIdx = find(~bypassIdx);
        if isempty(odeIdx)
            return;
        end

        nOde     = length(odeIdx);
        mu_c     = stat_t.mu';
        sd_c     = stat_t.sd';
        Z        = randn(obj.modelStream, D, nOde);
        X0       = mu_c + sd_c .* Z;
        X        = X0;
        V_anchor = X_anchors(odeIdx, :)' - X0;
        G        = G_mask(odeIdx, :)';
        wRow     = rand(obj.modelStream, 1, nOde) * maxCfgScale;

        cPos = [ones(1, nOde); zeros(1, nOde)];
        cNeg = [zeros(1, nOde); ones(1, nOde)];
        dt   = 1.0 / nSteps;

        for step = 0:nSteps-1
            t0 = repmat(step * dt, 1, nOde);
            t1 = repmat((step + 1) * dt, 1, nOde);

            X_tilde0 = max(min((X - mu_c) ./ sd_c, 4.0), -4.0);
            vp0      = obj.ForwardCFG(net_t, X_tilde0, t0, cPos);
            vn0      = obj.ForwardCFG(net_t, X_tilde0, t0, cNeg);
            v_tgt0   = max(min(vp0 + wRow .* (vp0 - vn0), 6.0), -6.0);
            k1       = (1 - G) .* (sd_c .* v_tgt0) + G .* V_anchor;

            X_pred = X + dt * k1;

            X_tilde1 = max(min((X_pred - mu_c) ./ sd_c, 4.0), -4.0);
            vp1      = obj.ForwardCFG(net_t, X_tilde1, t1, cPos);
            vn1      = obj.ForwardCFG(net_t, X_tilde1, t1, cNeg);
            v_tgt1   = max(min(vp1 + wRow .* (vp1 - vn1), 6.0), -6.0);
            k2       = (1 - G) .* (sd_c .* v_tgt1) + G .* V_anchor;

            X = X + 0.5 * dt * (k1 + k2);
        end

        X_tilde_end = (X - mu_c) ./ sd_c;
        X_vp_tilde  = muBar_t' + vpScale_t' .* (X_tilde_end - muBar_t');
        X_vp        = mu_c + sd_c .* X_vp_tilde;
        X_composed  = (1 - G) .* X_vp + G .* X;
        X_out(odeIdx, :) = X_composed';
    end

    function X_out = SampleAlignedCompositionalODE(obj, net_t, net_s, stat_t, nSamples, ...
            maxCfgScale, nSteps, muBar_t, vpScale_t)
        % Canonical standardized-frame compositional flow ODE (Channel 3)
        D    = net_t.D;
        X    = randn(obj.modelStream, D, nSamples);
        wRow = rand(obj.modelStream, 1, nSamples) * maxCfgScale;
        beta = 0.25 + 0.30 * rand(obj.modelStream, 1, nSamples);

        cPos = [ones(1, nSamples); zeros(1, nSamples)];
        cNeg = [zeros(1, nSamples); ones(1, nSamples)];
        dt   = 1.0 / nSteps;

        for step = 0:nSteps-1
            t0 = repmat(step * dt, 1, nSamples);
            t1 = repmat((step + 1) * dt, 1, nSamples);

            vpt0 = obj.ForwardCFG(net_t, X, t0, cPos);
            vnt0 = obj.ForwardCFG(net_t, X, t0, cNeg);
            vt0  = max(min(vpt0 + wRow .* (vpt0 - vnt0), 6.0), -6.0);

            vps0 = obj.ForwardCFG(net_s, X, t0, cPos);
            vns0 = obj.ForwardCFG(net_s, X, t0, cNeg);
            vs0  = max(min(vps0 + 0.5 * wRow .* (vps0 - vns0), 6.0), -6.0);

            k1     = (1 - beta) .* vt0 + beta .* vs0;
            X_pred = X + dt * k1;

            vpt1 = obj.ForwardCFG(net_t, X_pred, t1, cPos);
            vnt1 = obj.ForwardCFG(net_t, X_pred, t1, cNeg);
            vt1  = max(min(vpt1 + wRow .* (vpt1 - vnt1), 6.0), -6.0);

            vps1 = obj.ForwardCFG(net_s, X_pred, t1, cPos);
            vns1 = obj.ForwardCFG(net_s, X_pred, t1, cNeg);
            vs1  = max(min(vps1 + 0.5 * wRow .* (vps1 - vns1), 6.0), -6.0);

            k2 = (1 - beta) .* vt1 + beta .* vs1;
            X  = X + 0.5 * dt * (k1 + k2);
        end

        X_vp_tilde = muBar_t' + vpScale_t' .* (X - muBar_t');
        X_out      = stat_t.mu + stat_t.sd .* X_vp_tilde';
    end
end
end
