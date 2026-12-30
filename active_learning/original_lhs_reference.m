clc;
clear;
close all;

%% 50-sample LHS design with Time (NO TOOLBOX REQUIRED)
% Uses basic MATLAB functions only: randperm, rand/randi, matrices, writecell.
% Generates 50 new input combinations; it does NOT run an FDM simulation.
% The last two columns remain blank until simulation results are available.

rng(42, 'twister');   % Reproducible result
nSamples   = 50;
nVariables = 7;

%% Exact input ranges from Final Dataset(10).xlsx
% Order: VolumeFraction, HeatFlux, Height, Time (seconds),
%        InletTemperature, AmbientTemperature, ConvectionCoefficient
lowerBound = [0,     600, 0.1, 101.3900733490086, 30, 25,  1];
upperBound = [0.06, 1500, 0.8, 596.7085199338637, 35, 30, 10];

%% Toolbox-free LATIN HYPERCUBE SAMPLING (LHS)
% Divide each parameter range into 50 equally sized intervals (strata).
% Use the center of each interval, then randomly permute the order per
% variable. Therefore each of the 50 strata is used EXACTLY ONCE per input.
% Compare several LHS designs and keep the one with the largest minimum
% pairwise distance in normalized 7-dimensional input space (maximin).

levels = ((0:nSamples-1)' + 0.5) / nSamples;
nCandidates = 250;
bestDesign = [];
bestMinDistance = -Inf;

for trial = 1:nCandidates
    U = zeros(nSamples, nVariables);
    for j = 1:nVariables
        permutation = randperm(nSamples);
        U(:,j) = levels(permutation(:));
    end

    % Pairwise squared Euclidean distances: no pdist() toolbox call.
    sums = sum(U.^2, 2);
    D2 = sums + sums' - 2*(U*U');
    D2 = max(D2, 0);  % Remove tiny negative floating-point roundoff
    D2(1:nSamples+1:end) = Inf; % Exclude self-distance
    minDistance = sqrt(min(D2(:)));

    if minDistance > bestMinDistance
        bestMinDistance = minDistance;
        bestDesign = U;
    end
end

%% Optional additional spacing improvement by swapping LHS positions
% A swap within one column preserves the Latin hypercube property.
% Minimize an inverse-distance penalty to discourage very close pairs.
U = bestDesign;
sums = sum(U.^2, 2);
D2 = max(sums + sums' - 2*(U*U'), 0);
D2(1:nSamples+1:end) = Inf;
currentPenalty = sum(D2(:).^(-5));
nSwapTrials = 5000;

for trial = 1:nSwapTrials
    col = randi(nVariables);
    pair = randperm(nSamples, 2);
    proposed = U;
    proposed(pair, col) = proposed(pair([2 1]), col);

    sums = sum(proposed.^2, 2);
    proposedD2 = max(sums + sums' - 2*(proposed*proposed'), 0);
    proposedD2(1:nSamples+1:end) = Inf;
    proposedPenalty = sum(proposedD2(:).^(-5));

    if proposedPenalty < currentPenalty
        U = proposed;
        currentPenalty = proposedPenalty;
        minDistance = sqrt(min(proposedD2(:)));
        if minDistance > bestMinDistance
            bestMinDistance = minDistance;
            bestDesign = U;
        end
    end
end

%% Scale normalized LHS points into real physical units
X = lowerBound + bestDesign .* (upperBound - lowerBound);

% Round for easier viewing in Excel
X(:,1) = round(X(:,1), 4);  % Volume fraction
X(:,2) = round(X(:,2), 2); % Heat flux
X(:,3) = round(X(:,3), 4); % Collector height
X(:,4) = round(X(:,4), 2); % Time in seconds
X(:,5) = round(X(:,5), 2); % Inlet temperature
X(:,6) = round(X(:,6), 2); % Ambient temperature
X(:,7) = round(X(:,7), 2); % Convection coefficient

%% Export 10-column dataset in the same format as original workbook
headers = {'S.NO', 'VolumeFraction', 'HeatFlux', 'Height', 'Time ', ...
           'InletTemperature', 'AmbientTemperature', ...
           'ConvectionCoefficient', 'Outlet  Temperature', ...
           'Thermal Efficiency'};

% Simulation outputs are unknown and therefore left empty.
rows = [num2cell([(1:nSamples)', X]), repmat({''}, nSamples, 2)];
outputFile = fullfile(pwd, 'LHS_50_Maximin_WithTime.xlsx');
writecell([headers; rows], outputFile, 'Sheet', 'Sheet1');

%% Verification and display
assert(size(X,1) == 50 && size(X,2) == 7, 'Unexpected DOE dimensions.');
assert(all(X(:,4) >= lowerBound(4) & X(:,4) <= upperBound(4)), ...
       'Simulation Time is outside its allowed range.');

fprintf('\nGenerated %d LHS samples with %d input parameters.\n', ...
        nSamples, nVariables);
fprintf('Simulation time range: %.2f to %.2f seconds.\n', ...
        min(X(:,4)), max(X(:,4)));
fprintf('Minimum normalized 7-D point distance: %.4f\n', bestMinDistance);
fprintf('Saved Excel file: %s\n\n', outputFile);
disp('First 10 rows [S.NO, 7 input parameters]:');
disp([(1:10)', X(1:10,:)]);
