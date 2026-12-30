"""Shared I/O and plotting helpers. Algorithm code lives in each question folder."""
from pathlib import Path
import csv
import json
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
                     'axes.unicode_minus': False, 'figure.dpi': 130,
                     'savefig.dpi': 160, 'font.size': 10})

def read_image(path, gray=True):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'缺少输入图像：{path}')
    data = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8),
                        cv2.IMREAD_GRAYSCALE if gray else cv2.IMREAD_COLOR)
    if data is None:
        raise ValueError(f'图像解码失败：{path}')
    return data

def save_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(image)
    if a.dtype == bool:
        a = a.astype(np.uint8) * 255
    elif a.dtype != np.uint8:
        a = np.clip(np.rint(a), 0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(path.suffix, a)
    if not ok:
        raise OSError(f'编码失败：{path}')
    encoded.tofile(str(path))

def stretch(a):
    a = np.asarray(a, np.float64)
    lo, hi = float(a.min()), float(a.max())
    return np.zeros(a.shape, np.uint8) if hi == lo else np.rint((a-lo)*255/(hi-lo)).astype(np.uint8)

def panel(path, items, columns=3, size=4.2):
    """items = (title, array[, cmap]); color arrays use RGB order."""
    rows = (len(items)+columns-1)//columns
    heights=[]
    for row in range(rows):
        group=items[row*columns:(row+1)*columns]
        heights.append(max(size*np.asarray(item[1]).shape[0]/np.asarray(item[1]).shape[1] for item in group)+.42)
    fig, axes = plt.subplots(rows, columns, figsize=(columns*size, sum(heights)),
                             squeeze=False, constrained_layout=True,
                             gridspec_kw={'height_ratios':heights})
    for ax, item in zip(axes.flat, items):
        title, arr, *cm = item
        ax.imshow(arr, cmap=cm[0] if cm else 'gray', **(cm[1] if len(cm)>1 else {}))
        ax.set_title(title, fontsize=10)
        ax.axis('off')
    for ax in list(axes.flat)[len(items):]:
        ax.axis('off')
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)

def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')

def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def edge_metrics(test, reference):
    a, b = np.asarray(test, bool), np.asarray(reference, bool)
    tp = int(np.count_nonzero(a & b))
    na, nb = int(a.sum()), int(b.sum())
    union = int(np.count_nonzero(a | b))
    return {'edge_fraction': na/a.size, 'reference_fraction': nb/b.size,
            'iou': tp/union if union else 1.,
            'precision': tp/na if na else float(nb == 0),
            'recall': tp/nb if nb else float(na == 0)}
