"""Core convolution is implemented here; no library filter is used."""
import numpy as np

def gaussian_vector(k, sigma):
    if k < 1 or k % 2 != 1 or sigma <= 0:
        raise ValueError('高斯核长度应为正奇数，sigma 应为正数')
    x = np.arange(k, dtype=np.float64)-k//2
    g = np.exp(-x*x/(2*sigma*sigma))
    return g/g.sum()

def _pad(image, py, px, border):
    if border not in ('zero', 'replicate', 'reflect'):
        raise ValueError('border must be zero, replicate or reflect')
    modes = {'zero': 'constant', 'replicate': 'edge', 'reflect': 'reflect'}
    return np.pad(np.asarray(image, np.float64), ((py, py), (px, px)), mode=modes[border])

def convolve2d(image, kernel, border='replicate'):
    """True mathematical convolution, same output size, odd kernel dimensions.

    Each kernel coefficient is accumulated over an image slice. NumPy only
    vectorizes the independent pixel arithmetic; K*K accumulation is explicit.
    """
    a, kernel = np.asarray(image, np.float64), np.asarray(kernel, np.float64)
    if a.ndim != 2 or kernel.ndim != 2 or any(s % 2 != 1 for s in kernel.shape):
        raise ValueError('需要二维图像和奇数尺寸二维核')
    kh, kw = kernel.shape
    p = _pad(a, kh//2, kw//2, border)
    flipped = kernel[::-1, ::-1]
    h, w = a.shape
    out = np.zeros_like(a)
    for y in range(kh):
        for x in range(kw):
            out += flipped[y, x]*p[y:y+h, x:x+w]
    return out

def convolve_separable(image, vertical, horizontal, border='replicate'):
    """Convolve with outer(vertical, horizontal), in two explicit 1D passes."""
    a = np.asarray(image, np.float64)
    v, h = np.asarray(vertical, np.float64), np.asarray(horizontal, np.float64)
    if a.ndim != 2 or v.ndim != 1 or h.ndim != 1 or len(v)%2 != 1 or len(h)%2 != 1:
        raise ValueError('需要二维图像与奇数长度一维卷积核')
    height, width = a.shape
    p = _pad(a, 0, len(h)//2, border)
    temp = np.zeros_like(a)
    for x, coefficient in enumerate(h[::-1]):
        temp += coefficient*p[:, x:x+width]
    p = _pad(temp, len(v)//2, 0, border)
    out = np.zeros_like(a)
    for y, coefficient in enumerate(v[::-1]):
        out += coefficient*p[y:y+height, :]
    return out

def sobel_gradients(image, border='replicate'):
    # Under true convolution, [1,0,-1] gives a positive right/down derivative.
    smooth = np.array([1., 2., 1.])
    derivative = np.array([1., 0., -1.])
    return (convolve_separable(image, smooth, derivative, border),
            convolve_separable(image, derivative, smooth, border))

def centered_dft(image):
    return np.fft.fftshift(np.fft.fft2(np.asarray(image, np.float64)))

def centered_idft(spectrum):
    # ifftshift rather than fftshift also handles odd-sized images correctly.
    return np.fft.ifft2(np.fft.ifftshift(spectrum))
