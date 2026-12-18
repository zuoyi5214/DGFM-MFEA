function paths = exp_init(mtoRoot)
% exp_init - Initialize MATLAB paths for DGFM experiments on MToP.
%
% Usage:
%   paths = exp_init()                 % Uses env var MTOP_ROOT or auto-detects MTO/
%   paths = exp_init('/path/to/MTO')   % Explicit path to MToP's MTO directory

expDir   = fileparts(mfilename('fullpath'));
repoRoot = fileparts(expDir);
srcDir   = fullfile(repoRoot, 'src');

if nargin < 1 || isempty(mtoRoot)
    mtoRoot = getenv('MTOP_ROOT');
end

if isempty(mtoRoot) || ~exist(mtoRoot, 'dir')
    % Auto-detect if repository is placed inside or alongside an MToP installation
    probe = repoRoot;
    for k = 1:6
        if exist(fullfile(probe, 'MTO_CMD.m'), 'file')
            mtoRoot = probe;
            break;
        end
        cand = fullfile(probe, 'MTO');
        if exist(fullfile(cand, 'MTO_CMD.m'), 'file')
            mtoRoot = cand;
            break;
        end
        parent = fileparts(probe);
        if strcmp(parent, probe), break; end
        probe = parent;
    end
end

if isempty(mtoRoot) || ~exist(fullfile(mtoRoot, 'MTO_CMD.m'), 'file')
    error('DGFM:MToPNotFound', ...
        ['MToP directory (containing MTO_CMD.m) not found.\n' ...
         'Set environment variable MTOP_ROOT or call exp_init(''/path/to/MTO'').']);
end

cd(mtoRoot);
addpath(genpath(mtoRoot));
addpath(srcDir, '-begin');
addpath(expDir, '-begin');

warning('off', 'stats:kmeans:FailedToConverge');
warning('off', 'stats:kmeans:FailedToConvergeRep');

resDir = fullfile(expDir, 'Results');
if ~exist(resDir, 'dir')
    mkdir(resDir);
end

paths = struct( ...
    'mtoRoot',  mtoRoot, ...
    'repoRoot', repoRoot, ...
    'srcDir',   srcDir, ...
    'expDir',   expDir, ...
    'resDir',   resDir);
end
