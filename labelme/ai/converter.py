import numpy as np

from .models import AiDependencyError


def polygon_area(points):
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3:
        return 0.0
    x = pts[:, 0]
    y = pts[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2.0)


def simplify_rdp(points, epsilon):
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 3 or epsilon is None or float(epsilon) <= 0:
        return pts.copy()
    keep = np.zeros(len(pts), dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack = [(0, len(pts) - 1)]
    while stack:
        start, end = stack.pop()
        if end <= start + 1:
            continue
        seg = pts[end] - pts[start]
        seg_len_sq = float(np.dot(seg, seg))
        inner = pts[start + 1 : end]
        if seg_len_sq == 0.0:
            dists = np.linalg.norm(inner - pts[start], axis=1)
        else:
            t = np.clip(
                np.dot(inner - pts[start], seg) / seg_len_sq, 0.0, 1.0
            )
            proj = pts[start] + t[:, None] * seg
            dists = np.linalg.norm(inner - proj, axis=1)
        max_idx = int(np.argmax(dists))
        if float(dists[max_idx]) > float(epsilon):
            mid = start + 1 + max_idx
            keep[mid] = True
            stack.append((start, mid))
            stack.append((mid, end))
    return pts[keep]


class MaskConverter(object):
    def __init__(self, threshold=0.5, epsilon=1.5, min_area=16):
        self.threshold = float(threshold)
        self.epsilon = float(epsilon)
        self.min_area = float(min_area)

    def mask_to_polygons(
        self,
        mask,
        threshold=None,
        epsilon=None,
        min_area=None,
        width=None,
        height=None,
    ):
        if mask is None:
            return []
        arr = np.asarray(mask)
        if arr.ndim != 2:
            raise ValueError("mask must be a 2D array")
        if arr.size == 0:
            return []
        try:
            from skimage import measure
        except ImportError as exc:
            raise AiDependencyError(
                "AI 掩膜转换需要 scikit-image，请安装: pip install 'labelme[ai]'"
            ) from exc
        threshold = self.threshold if threshold is None else float(threshold)
        epsilon = self.epsilon if epsilon is None else float(epsilon)
        min_area = self.min_area if min_area is None else float(min_area)
        if arr.dtype == bool:
            binary = arr
        else:
            binary = arr > threshold
        if not np.any(binary):
            return []
        height = int(arr.shape[0] if height is None else height)
        width = int(arr.shape[1] if width is None else width)
        # find_contours separates foreground pixels that only touch at a
        # corner. Use the same connectivity so neither polygon is discarded.
        labels = measure.label(binary, connectivity=1)
        polygons = []
        for region in measure.regionprops(labels):
            if float(region.area) < min_area:
                continue
            top, left, _, _ = region.bbox
            comp = region.image
            # Pad with a false border so components touching the image edge
            # still produce a closed contour instead of an open polyline.
            padded = np.pad(
                comp.astype(np.float32),
                1,
                mode="constant",
                constant_values=0.0,
            )
            contours = measure.find_contours(padded, 0.5)
            if not contours:
                continue
            # A winding hole can have a longer perimeter than the exterior.
            contour = max(contours, key=polygon_area)
            pts = np.column_stack(
                [contour[:, 1] + left - 1.0, contour[:, 0] + top - 1.0]
            ).astype(np.float64)
            pts[:, 0] = np.clip(pts[:, 0], 0.0, max(0.0, width - 1.0))
            pts[:, 1] = np.clip(pts[:, 1], 0.0, max(0.0, height - 1.0))
            pts = simplify_rdp(pts, epsilon)
            if len(pts) > 1 and np.allclose(pts[0], pts[-1]):
                pts = pts[:-1]
            if len(pts) < 3:
                continue
            area = polygon_area(pts)
            if area <= 0 or area < min_area:
                continue
            polygons.append(pts)
        polygons.sort(key=polygon_area, reverse=True)
        return polygons
