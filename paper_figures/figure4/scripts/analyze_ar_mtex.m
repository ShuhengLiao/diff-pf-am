function analyze_ar_mtex(inputDir, mtexDir)
% Offline MTEX geometry of strictly ROI-clipped native components.
originalDir = pwd;
cleanup = onCleanup(@() cd(originalDir));
cd(mtexDir); startup_mtex; cd(originalDir);
assert(strcmp(getMTEXpref('version'),'mtex-7.1.0'));
cs = {'notIndexed', crystalSymmetry('m-3m','mineral','IN718')};
files = dir(fullfile(inputDir,'*.mat'));
for k = 1:numel(files)
    source = load(fullfile(files(k).folder,files(k).name));
    ids = double(source.grain_labels);
    active = ids > 0;
    assert(all(ids(~logical(source.roi_mask)) == 0));
    [x,y] = meshgrid((1:size(ids,2))-.5,(1:size(ids,1))-.5);
    % Geometry-only reconstruction: rotations cannot change supplied grainId.
    rot = rotation.id(size(ids));
    ebsd = EBSDsquare(vector3d(x,y,0),rot,2*ones(size(ids)),[0 1],cs);
    ebsd.grainId = ids;
    ebsd.scanUnit = 'px';
    % Remove background measurements entirely. alpha=0 disables MTEX's
    % default hole/concavity closing, so no outside pixels grow back in.
    ebsd = ebsd(active);
    [grains,ebsd] = calcGrains(ebsd,'grainId','minPixel',1,'alpha',0);
    assert(length(ebsd)==nnz(active) && all(grains.isIndexed));
    pairs = unique([ebsd.grainId(:),ids(active)],'rows');
    assert(size(pairs,1)==length(grains) && numel(unique(pairs(:,2)))==length(grains));
    [found,index] = ismember(grains.id,pairs(:,1)); assert(all(found));
    nativeIds = pairs(index,2);
    assert(all(nativeIds > 0));
    counts = accumarray(ids(active),1);
    assert(all(grains.numPixel(:)==counts(nativeIds)));
    area = grains.area;
    assert(max(abs(area(:)-counts(nativeIds)))<.01);
    % MTEX jitters dummy Voronoi sites by <0.001 px, so polygon area errors
    % accumulate; membership and total pixel coverage are checked exactly.
    assert(sum(grains.numPixel)==nnz(active));
    ar = grains.aspectRatio;
    centroid = grains.centroid;
    result = table(nativeIds(:),grains.id(:),grains.numPixel(:),ar(:),area(:), ...
        centroid.x(:),centroid.y(:), ...
        'VariableNames',{'grain_id','mtex_grain_id','cell_count','aspect_ratio', ...
        'area_px2','mtex_centroid_x_px','mtex_centroid_y_px'});
    [~,stem] = fileparts(files(k).name);
    writetable(result,fullfile(inputDir,[stem '_geometry.csv']));
    fprintf('%s: %d ROI components, %d pixels; background excluded, membership and area verified.\n', ...
        stem,length(grains),nnz(active));
end
fprintf('MATLAB %s; MTEX %s.\n',version,getMTEXpref('version'));
end
