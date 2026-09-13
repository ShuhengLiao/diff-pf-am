function analyze_sandwich_mtex_2d(outputDir, mtexDir, stage)
% Sandwich full-donor XZ grain morphology; MTEX 7.1.0, no segmentation by angle.
% Export check-stage boundary data, inspect the Python-rendered map, then analyze.
% MATLAB exports data only; diagnostics/plot_sandwich_mtex_2d.py renders it.
% Euler angles retain production specimen xyz. The spatial chart alone maps
% physical x,z to MTEX x,y; no crystallographic interpretation of this chart.
if nargin < 3, stage = 'check'; end
assert(ismember(stage, {'check','analyze'}));
originalDir = pwd;
cleanup = onCleanup(@() cd(originalDir));
cd(mtexDir); startup_mtex; cd(originalDir);
assert(strcmp(getMTEXpref('version'),'mtex-7.1.0'));
inputDir = fullfile(outputDir,'input');
meta = jsondecode(fileread(fullfile(inputDir,'metadata.json')));
cs = {'notIndexed', crystalSymmetry('m-3m','mineral','PF')};
verify_rotations(meta, cs{2});
[fixture, ~, fixtureIds, fixtureTable] = reconstruct(fullfile(inputDir,'fixture_mtex.csv'),cs);
assert(length(fixture) == meta.fixture_count);
% MTEX's Voronoi MEX introduces sub-nanometre coordinate roundoff.
assert(max(abs(sort(fixture.area) - sort(accumarray(fixtureTable.grainId,4)))) < 0.01);
axesFixture = fixture.longAxis;
horizontalId = fixtureTable.grainId(fixtureTable.x_um==3 & fixtureTable.z_um==3);
verticalId = fixtureTable.grainId(fixtureTable.x_um==25 & fixtureTable.z_um==9);
assert(abs(axesFixture(fixtureIds==horizontalId).y) < 0.01);
assert(abs(axesFixture(fixtureIds==verticalId).x) < 0.01);
fprintf('Fixture passed: connectivity, area, horizontal/vertical principal axes.\n');

reference = readtable(fullfile(inputDir,'python_reference.csv'),'TextType','string');
states = {'Target','u0','u97'};
boundaries = cell(1,5); properties = cell(1,5);
for s = 1:5
    source = meta.sources(s);
    [grains, ebsd, pfIds, raw] = reconstruct(fullfile(inputDir,source.input_file),cs);
    assert(height(raw)==13000 && length(grains)==source.component_count);
    assert(max(abs([min(grains.allV.x),max(grains.allV.x), ...
        min(grains.allV.y),max(grains.allV.y)]-[0,520,0,100])) < 0.01);
    assert(abs(sum(grains.area)-52000) < 0.1);
    pfIds = pfIds + source.grain_id_offset;
    r = reference(reference.source==string(source.name),:);
    [found, indices] = ismember(pfIds,r.grain_id);
    assert(all(found)); r = r(indices,:);
    assert(all(grains.numPixel(:)==r.cell_count));
    boundaryFlag = grains.isBoundary;
    assert(all(logical(boundaryFlag(:))==logical(r.touches_outer_boundary)));
    assert(sum(r.selected)==source.selected_count);
    gb = grains.boundary; v = gb.allV; faces = gb.F;
    boundaries{s} = table(repmat(string(source.state),size(faces,1),1), ...
        v.x(faces(:,1))+source.x_shift_um,v.y(faces(:,1)), ...
        v.x(faces(:,2))+source.x_shift_um,v.y(faces(:,2)), ...
        repmat(source.display_x_min_um,size(faces,1),1), ...
        repmat(source.display_x_max_um,size(faces,1),1), ...
        repmat(string(source.name),size(faces,1),1), ...
        'VariableNames',{'state','x1_um','z1_um','x2_um','z2_um', ...
        'display_x_min_um','display_x_max_um','source'});
    if strcmp(stage,'analyze')
        % Compute every component together using the official array API.
        ar = grains.aspectRatio; a = grains.longAxis; c = grains.centroid;
        area = grains.area; radius = grains.equivalentRadius;
        keep = logical(r.selected);
        assert(all(isfinite(ar(keep)) & ar(keep)>=1));
        assert(all(isfinite(norm(a(keep))) & norm(a(keep))>0));
        angle = mod(atan2(a.y,a.x)/degree,180);
        properties{s} = table(repmat(string(source.state),length(grains),1), ...
            pfIds(:),grains.id(:),r.selected,r.touches_outer_boundary,r.cell_count, ...
            r.python_ar,ar(:),ar(:)-r.python_ar,r.python_area_um2,area(:), ...
            r.python_diameter_um,2*radius(:),c.x(:)+source.x_shift_um,c.y(:),a.x(:),a.y(:),angle(:), ...
            'VariableNames',{'state','pf_grain_id','mtex_grain_id','selected', ...
            'touches_outer_boundary','cell_count','python_ar','mtex_ar','ar_difference', ...
            'python_area_um2','mtex_area_um2','python_diameter_um','mtex_diameter_um', ...
            'centroid_x_um','centroid_z_um','long_half_axis_x_um','long_half_axis_z_um', ...
            'long_axis_deg_from_x'});
        properties{s}.source = repmat(string(source.name),length(grains),1);
        properties{s}.centroid_native_x_um = c.x(:);
        properties{s}.display_x_min_um = repmat(source.display_x_min_um,length(grains),1);
        properties{s}.display_x_max_um = repmat(source.display_x_max_um,length(grains),1);
    end
    fprintf('%s: %d components; %d selected; %d cells; area %.0f um^2\n', ...
        source.name,length(grains),sum(r.selected),length(ebsd),sum(grains.area));
end
csvDir = fullfile(outputDir,'csv');
if ~isfolder(csvDir), mkdir(csvDir); end
if strcmp(stage,'check')
    boundaryPath = fullfile(csvDir,'sandwich_mtex_boundaries.csv');
    assert(~isfile(boundaryPath),'Refusing to overwrite boundary export.');
    writetable(vertcat(boundaries{:}),boundaryPath);
    fprintf('Render boundary CSV locally with Python, inspect, then run analyze.\n');
    return
end
assert(isfile(fullfile(outputDir,'figures','sandwich_mtex_grain_check.png')), ...
    'Run check, render locally and inspect the segmentation before analysis.');
assert(~isfile(fullfile(csvDir,'sandwich_mtex_grain_properties.csv')), ...
    'Refusing to overwrite existing statistics.');
allProperties = vertcat(properties{:});
writetable(allProperties,fullfile(csvDir,'sandwich_mtex_grain_properties.csv'));
selected = allProperties(logical(allProperties.selected),:);
summary = table;
roseEdges = 0:10:180;
roseProbability = zeros(3,18);
for s = 1:3
    p = selected(selected.state==states{s},:);
    assert(height(p)==meta.expected_selected_counts(s));
    py = [quantile_linear(p.python_ar,0.5),mean(p.python_ar),quantile_linear(p.python_ar,0.9)];
    mt = [quantile_linear(p.mtex_ar,0.5),mean(p.mtex_ar),quantile_linear(p.mtex_ar,0.9)];
    weight = p.mtex_area_um2.*(p.mtex_ar-1);
    [~,~,bin] = histcounts(p.long_axis_deg_from_x,roseEdges);
    roseProbability(s,:) = accumarray(bin,weight,[18,1]).'/sum(weight);
    [peak, peakBin] = max(roseProbability(s,:));
    row = table(string(states{s}),height(p),py(1),py(2),py(3),mt(1),mt(2),mt(3), ...
        mt(1)-py(1),mt(2)-py(2),mt(3)-py(3), ...
        quantile_linear(p.mtex_diameter_um,0.5),mean(p.mtex_diameter_um), ...
        quantile_linear(p.mtex_diameter_um,0.9),mean(p.mtex_area_um2), ...
        mean(p.mtex_ar>3),mean(p.mtex_ar>5),sum(p.touches_outer_boundary), ...
        roseEdges(peakBin),roseEdges(peakBin+1),peak, ...
        'VariableNames',{'state','grain_count','python_median_ar','python_mean_ar', ...
        'python_p90_ar','mtex_median_ar','mtex_mean_ar','mtex_p90_ar', ...
        'median_ar_difference','mean_ar_difference','p90_ar_difference', ...
        'median_diameter_um','mean_diameter_um','p90_diameter_um','mean_area_um2', ...
        'fraction_ar_gt3','fraction_ar_gt5','boundary_grain_count', ...
        'spo_peak_bin_start_deg','spo_peak_bin_end_deg','spo_peak_probability'});
    summary = [summary;row]; %#ok<AGROW>
end
summary.matlab_version = repmat(string(version),3,1);
summary.mtex_version = repmat(string(getMTEXpref('version')),3,1);
writetable(summary,fullfile(csvDir,'sandwich_mtex_summary.csv'));
disp(summary);
fprintf('MATLAB %s; MTEX %s; analysis complete.\n',version,getMTEXpref('version'));
end

function [grains,ebsd,pfIds,raw] = reconstruct(filename,cs)
raw = readtable(filename);
ebsd = EBSD.load(filename,'CS',cs,'interface','generic','ColumnNames', ...
    {'x','y','Euler1','Euler2','Euler3','phase','pf_id'},'Columns',1:7, ...
    'delimiter',',','header',1,'Bunge');
% EBSD.load gridifies and reorders the raster; join by physical centers.
[found,order] = ismember([ebsd.x(:),ebsd.y(:)],[raw.x_um,raw.z_um],'rows');
assert(all(found) && numel(unique(order))==height(raw));
raw = raw(order,:);
ebsd.grainId = ebsd.prop.pf_id;
assert(all(ebsd.grainId(:)==raw.grainId));
expectedRotation = rotation.byEuler(raw.Euler1_deg*degree,raw.Phi_deg*degree,raw.Euler2_deg*degree);
assert(max(angle(ebsd.rotations(:),expectedRotation))<1e-6, ...
    'Imported Euler angles changed.');
ebsd.scanUnit = 'um';
[grains,ebsd] = calcGrains(ebsd,'grainId','minPixel',1);
pairs = unique([ebsd.grainId(:),raw.grainId],'rows');
assert(size(pairs,1)==length(grains) && numel(unique(pairs(:,2)))==length(grains), ...
    'MTEX changed PF membership.');
[found,index] = ismember(grains.id,pairs(:,1)); assert(all(found));
pfIds = pairs(index,2);
end

function verify_rotations(meta,cs)
angles = meta.euler_degrees;
ori = orientation.byEuler(angles(:,1)*degree,angles(:,2)*degree,angles(:,3)*degree,cs);
mat = matrix(ori);
for k = 1:20
    expected = squeeze(meta.sample_to_crystal_matrices(k,:,:)).';
    assert(max(abs(mat(:,:,k)-expected),[],'all')<1e-10, ...
        'Bunge production/MTEX rotation convention mismatch.');
end
% Positive 90-degree rotation about z maps crystal x to sample y in MTEX.
known = orientation.byEuler(90*degree,0,0,cs)*vector3d.X;
assert(norm(known-vector3d.Y)<1e-10);
end

function value = quantile_linear(values,p)
% NumPy's default linear interpolation, to isolate geometry differences.
values = sort(values(:)); t = 1+(numel(values)-1)*p;
value = values(floor(t))+(t-floor(t))*(values(ceil(t))-values(floor(t)));
end
