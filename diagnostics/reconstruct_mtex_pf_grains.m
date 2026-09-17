function [grains,ebsd,pfIds,raw] = reconstruct_mtex_pf_grains(filename,cs)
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
