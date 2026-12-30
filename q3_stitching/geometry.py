"""Normalized DLT, robust RANSAC, global transforms and bilinear inverse warp."""
import itertools
import numpy as np

def project_points(h, points):
    p = np.column_stack([np.asarray(points, np.float64), np.ones(len(points))]) @ np.asarray(h).T
    z = p[:, 2]
    result = np.full((len(p), 2), np.nan)
    valid = np.abs(z) > 1e-12
    result[valid] = p[valid, :2]/z[valid, None]
    return result

def _normalize(points):
    mean = points.mean(axis=0)
    distance = np.linalg.norm(points-mean, axis=1).mean()
    if distance < 1e-10:
        raise ValueError('点分布退化')
    scale = np.sqrt(2)/distance
    t = np.array([[scale,0,-scale*mean[0]], [0,scale,-scale*mean[1]], [0,0,1.]])
    return (points-mean)*scale, t

def dlt(source, target):
    source, target = np.asarray(source, np.float64), np.asarray(target, np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 2 or len(source) < 4:
        raise ValueError('DLT 至少需要四对二维对应点')
    s, ts = _normalize(source)
    d, td = _normalize(target)
    x, y = s.T
    u, v = d.T
    zero, one = np.zeros(len(x)), np.ones(len(x))
    a = np.empty((2*len(x), 9))
    a[0::2] = np.stack([-x,-y,-one,zero,zero,zero,u*x,u*y,u], axis=1)
    a[1::2] = np.stack([zero,zero,zero,-x,-y,-one,v*x,v*y,v], axis=1)
    _, singular, vt = np.linalg.svd(a, full_matrices=(len(source) == 4))
    if np.count_nonzero(singular > singular[0]*1e-10) < 8:
        raise ValueError('DLT 矩阵秩不足')
    h = np.linalg.solve(td, vt[-1].reshape(3, 3)) @ ts
    denominator = h[2, 2] if abs(h[2, 2]) > 1e-12 else np.linalg.norm(h)
    return h/denominator

def reprojection_errors(h, source, target):
    e = np.linalg.norm(project_points(h, source)-target, axis=1)
    e[~np.isfinite(e)] = np.inf
    return e

def _nondegenerate(points):
    extent = np.ptp(points, axis=0)
    area_scale = max(float(extent[0]*extent[1]), 1.)
    for indices in itertools.combinations(range(4), 3):
        a, b, c = points[list(indices)]
        ab, ac = b-a, c-a
        if abs(ab[0]*ac[1]-ab[1]*ac[0]) < 1e-4*area_scale:
            return False
    return True

def ransac_homography(source, target, threshold=3., confidence=.995, max_trials=5000, seed=2026):
    source, target = np.asarray(source, np.float64), np.asarray(target, np.float64)
    if len(source) < 4 or source.shape != target.shape:
        raise ValueError('有效匹配不足四对')
    if threshold <= 0 or not 0 < confidence < 1 or max_trials < 1:
        raise ValueError('RANSAC 参数无效')
    rng = np.random.default_rng(seed)
    best, best_key, trials, limit = None, (-1, -np.inf), 0, max_trials
    while trials < limit:
        trials += 1
        ids = rng.choice(len(source), 4, replace=False)
        if not _nondegenerate(source[ids]) or not _nondegenerate(target[ids]):
            continue
        try:
            h = dlt(source[ids], target[ids])
        except (ValueError, np.linalg.LinAlgError):
            continue
        e = reprojection_errors(h, source, target)
        mask = e <= threshold
        count = int(mask.sum())
        key = (count, -float(np.median(e[mask])) if count else -np.inf)
        if key > best_key:
            best, best_key = (h, mask), key
            rate = count/len(source)
            if rate == 1:
                limit = trials
            elif rate > 0:
                required = np.log(1-confidence)/np.log1p(-rate**4)
                limit = min(limit, max(trials, int(np.ceil(required))))
    if best is None or best[1].sum() < 4:
        raise ValueError('RANSAC 未找到可靠单应模型')
    h, mask = best
    for _ in range(4):
        refined = dlt(source[mask], target[mask])
        e = reprojection_errors(refined, source, target)
        candidate = e <= threshold
        # Keep the best consensus; geometric least squares is not guaranteed
        # to improve a linear DLT fit, so do not silently replace a better one.
        key = (int(candidate.sum()), -float(np.median(e[candidate])) if candidate.any() else -np.inf)
        if key >= best_key:
            h, best_key = refined, key
        if np.array_equal(candidate, mask) or candidate.sum() < 4:
            break
        mask = candidate
    errors = reprojection_errors(h, source, target)
    mask = errors <= threshold
    return h, mask, {'trials': trials, 'inliers': int(mask.sum()),
                      'inlier_rate': float(mask.mean()), 'mean_error_px': float(errors[mask].mean())}

def global_transforms(pairwise, reference):
    """pairwise[i] maps image i -> image i+1, column homogeneous coordinates."""
    n = len(pairwise)+1
    if not 0 <= reference < n:
        raise ValueError('基准帧索引越界')
    transforms = [np.eye(3) for _ in range(n)]
    for i in range(reference-1, -1, -1):
        transforms[i] = transforms[i+1] @ pairwise[i]
    for i in range(reference+1, n):
        transforms[i] = transforms[i-1] @ np.linalg.inv(pairwise[i-1])
    return [h/h[2, 2] for h in transforms]

def canvas_geometry(images, transforms, max_pixels=24000000):
    all_corners = []
    for image, h in zip(images, transforms):
        height, width = image.shape[:2]
        corners = np.array([[0.,0.], [width-1.,0.], [width-1.,height-1.], [0.,height-1.]])
        # A horizon crossing inside a source image makes a finite panorama invalid.
        z = np.column_stack([corners, np.ones(4)]) @ h[2]
        if z.min() <= 0 <= z.max():
            raise ValueError('投影地平线穿过图像，单应矩阵不适合有限画布')
        all_corners.append(project_points(h, corners))
    points = np.concatenate(all_corners)
    if not np.isfinite(points).all():
        raise ValueError('角点投影无效')
    xmin, ymin = np.floor(points.min(axis=0)).astype(int)
    xmax, ymax = np.ceil(points.max(axis=0)).astype(int)
    size = (int(xmax-xmin+1), int(ymax-ymin+1))
    if min(size) <= 0 or size[0]*size[1] > max_pixels:
        raise ValueError(f'画布异常：{size}，请检查误匹配和拍摄视差')
    translation = np.array([[1.,0.,-xmin], [0.,1.,-ymin], [0.,0.,1.]])
    return size, translation

def inverse_warp_bilinear(image, transform, size, block_rows=128):
    """Inverse mapping with a separate support mask; black pixels remain valid."""
    width, height = size
    ih, iw = image.shape[:2]
    color = image.ndim == 3
    output = np.zeros((height, width, image.shape[2]) if color else (height, width), np.float64)
    mask = np.zeros((height, width), bool)
    inverse = np.linalg.inv(transform)
    for top in range(0, height, block_rows):
        bottom = min(height, top+block_rows)
        y, x = np.mgrid[top:bottom, :width]
        homogeneous = np.stack([x.ravel(), y.ravel(), np.ones(x.size)], axis=1) @ inverse.T
        z = homogeneous[:, 2]
        valid_z = np.abs(z) > 1e-12
        sx = np.full(x.size, -1.)
        sy = np.full(x.size, -1.)
        sx[valid_z] = homogeneous[valid_z, 0]/z[valid_z]
        sy[valid_z] = homogeneous[valid_z, 1]/z[valid_z]
        valid = valid_z & (sx >= 0) & (sx <= iw-1) & (sy >= 0) & (sy <= ih-1)
        if not valid.any():
            continue
        xx, yy = sx[valid], sy[valid]
        x0, y0 = np.floor(xx).astype(int), np.floor(yy).astype(int)
        x1, y1 = np.minimum(x0+1, iw-1), np.minimum(y0+1, ih-1)
        dx, dy = xx-x0, yy-y0
        if color:
            dx, dy = dx[:, None], dy[:, None]
        values = ((1-dx)*(1-dy)*image[y0, x0] + dx*(1-dy)*image[y0, x1]
                  + (1-dx)*dy*image[y1, x0] + dx*dy*image[y1, x1])
        output[top:bottom].reshape((-1, image.shape[2]) if color else (-1,))[valid] = values
        mask[top:bottom] = valid.reshape(x.shape)
    return np.clip(np.rint(output), 0, 255).astype(np.uint8), mask
