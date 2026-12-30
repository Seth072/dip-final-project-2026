"""Gaussian, gradients, both NMS variants, classification and BFS are explicit."""
from collections import deque
import numpy as np
from q1_conv_freq.core import gaussian_vector, convolve_separable, convolve2d, sobel_gradients

def gaussian_smooth(image, sigma, k=None):
    k = k if k is not None else 2*int(np.ceil(3*sigma))+1
    g = gaussian_vector(k, sigma)
    return convolve_separable(image, g, g, 'replicate')

def nms_quantized(magnitude, direction):
    """Four directions in image coordinates: x right, y down; radians input."""
    m = np.asarray(magnitude)
    angle = np.rad2deg(direction[1:-1, 1:-1]) % 180
    c = m[1:-1, 1:-1]
    output = np.zeros_like(m)
    dst = output[1:-1, 1:-1]
    neighbors = [
        (((angle < 22.5) | (angle >= 157.5)), m[1:-1, 2:], m[1:-1, :-2]),
        (((angle >= 22.5) & (angle < 67.5)), m[2:, 2:], m[:-2, :-2]),
        (((angle >= 67.5) & (angle < 112.5)), m[2:, 1:-1], m[:-2, 1:-1]),
        (((angle >= 112.5) & (angle < 157.5)), m[2:, :-2], m[:-2, 2:])]
    for select, forward, backward in neighbors:
        # Resolve flat ridges deterministically instead of keeping both pixels.
        keep = select & (c > forward) & (c >= backward)
        dst[keep] = c[keep]
    return output

def _sample_bilinear(a, x, y):
    x = np.clip(x, 0, a.shape[1]-1)
    y = np.clip(y, 0, a.shape[0]-1)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0+1, a.shape[1]-1), np.minimum(y0+1, a.shape[0]-1)
    dx, dy = x-x0, y-y0
    return ((1-dx)*(1-dy)*a[y0, x0] + dx*(1-dy)*a[y0, x1]
            + (1-dx)*dy*a[y1, x0] + dx*dy*a[y1, x1])

def nms_interpolated(magnitude, direction):
    y, x = np.mgrid[0:magnitude.shape[0], 0:magnitude.shape[1]]
    dx, dy = np.cos(direction), np.sin(direction)
    # Map orientations to [0,pi), making tie-breaking comparable to NMS4.
    reverse = dy < 0
    dx, dy = np.where(reverse, -dx, dx), np.where(reverse, -dy, dy)
    f = _sample_bilinear(magnitude, x+dx, y+dy)
    b = _sample_bilinear(magnitude, x-dx, y-dy)
    out = np.where((magnitude > f) & (magnitude >= b), magnitude, 0.)
    out[[0, -1], :] = 0
    out[:, [0, -1]] = 0
    return out

def classify(nms, low, high):
    if not 0 < low < high:
        raise ValueError('双阈值必须满足 0 < low < high')
    state = np.zeros(nms.shape, np.uint8)
    state[nms >= low] = 1
    state[nms >= high] = 2
    return state

def hysteresis(state):
    """Eight-neighbor BFS. Every newly accepted weak pixel enters queue once."""
    out = state == 2
    queue = deque(zip(*np.nonzero(out)))
    h, w = state.shape
    while queue:
        y, x = queue.popleft()
        for ny in range(max(0, y-1), min(h, y+2)):
            for nx in range(max(0, x-1), min(w, x+2)):
                if state[ny, nx] == 1 and not out[ny, nx]:
                    out[ny, nx] = True
                    queue.append((ny, nx))
    return out

def canny(image, sigma=1.5, low=40, high=100, nms_mode='quantized'):
    smoothed = gaussian_smooth(image, sigma)
    gx, gy = sobel_gradients(smoothed)
    magnitude, direction = np.hypot(gx, gy), np.arctan2(gy, gx)
    if nms_mode not in ('quantized', 'interpolated'):
        raise ValueError('unknown NMS mode')
    thin = (nms_quantized if nms_mode == 'quantized' else nms_interpolated)(magnitude, direction)
    state = classify(thin, low, high)
    return {'smooth': smoothed, 'gx': gx, 'gy': gy, 'magnitude': magnitude,
            'direction': direction, 'nms': thin, 'state': state, 'edges': hysteresis(state)}

def zero_crossings(response, contrast=8.):
    """Compare four opposing neighbor pairs, localize to the closer-to-zero side.

    A sign change alone is insufficient: require peak-to-peak contrast and
    choose one endpoint per transition to reduce double-width contours.
    """
    a = np.asarray(response, np.float64)
    out = np.zeros(a.shape, bool)
    h, w = a.shape
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        y0, y1 = max(0, -dy), min(h, h-dy)
        x0, x1 = max(0, -dx), min(w, w-dx)
        first = a[y0:y1, x0:x1]
        second = a[y0+dy:y1+dy, x0+dx:x1+dx]
        crossing = (((first <= 0) & (second > 0)) | ((first > 0) & (second <= 0))) & (np.abs(first-second) >= contrast)
        closer = np.abs(first) <= np.abs(second)
        out[y0:y1, x0:x1] |= crossing & closer
        out[y0+dy:y1+dy, x0+dx:x1+dx] |= crossing & ~closer
    out[[0, -1], :] = False
    out[:, [0, -1]] = False
    return out

def log_edges(image, sigma=1.5, contrast=8.):
    smoothed = gaussian_smooth(image, sigma)
    laplace = convolve2d(smoothed, np.array([[0.,1.,0.],[1.,-4.,1.],[0.,1.,0.]]))
    return zero_crossings(laplace, contrast), laplace
