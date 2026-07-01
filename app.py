import io
import os
import math
import gc
import re
from typing import List, Tuple

import cv2
import numpy as np
import requests
from PIL import Image, ImageOps
from flask import Flask, request, jsonify, send_file

app = Flask(__name__)
Image.MAX_IMAGE_PIXELS = None

SERVICE = "midstudio-mockup-render"
VERSION = 22


def _download_image(url: str, timeout: int = 120) -> Image.Image:
    """Download image robustly.

    ImgBB direct URLs can sometimes return 404/HTML to server-side requests even
    when they open in a browser. This function:
    1) sends browser-like headers;
    2) if a direct i.ibb.co URL fails, tries the corresponding ibb.co page;
    3) extracts og:image/twitter:image from that page and retries.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/125.0 Safari/537.36",
        "Accept": "image/avif,image/webp,image/apng,image/svg+xml,image/*,*/*;q=0.8",
        "Referer": "https://ibb.co/",
    }

    def _open_response(resp: requests.Response) -> Image.Image:
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content)).convert("RGBA")

    try:
        r = requests.get(url, timeout=timeout, headers=headers, allow_redirects=True)
        return _open_response(r)
    except Exception as first_error:
        # Try to recover ImgBB direct links by opening the public page and reading og:image.
        m = re.search(r"https?://i\.ibb\.co/([^/]+)/", url)
        if not m:
            raise first_error

        page_url = f"https://ibb.co/{m.group(1)}"
        try:
            page = requests.get(
                page_url,
                timeout=timeout,
                headers={
                    "User-Agent": headers["User-Agent"],
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                },
                allow_redirects=True,
            )
            page.raise_for_status()
            html = page.text

            candidates = []
            for pattern in [
                r'<meta[^>]+property=["\\']og:image["\\'][^>]+content=["\\']([^"\\']+)["\\']',
                r'<meta[^>]+name=["\\']twitter:image["\\'][^>]+content=["\\']([^"\\']+)["\\']',
                r'<link[^>]+rel=["\\']image_src["\\'][^>]+href=["\\']([^"\\']+)["\\']',
            ]:
                candidates.extend(re.findall(pattern, html, flags=re.I))

            for candidate in candidates:
                candidate = candidate.replace("&amp;", "&")
                try:
                    rr = requests.get(candidate, timeout=timeout, headers=headers, allow_redirects=True)
                    return _open_response(rr)
                except Exception:
                    continue
        except Exception:
            pass

        raise first_error


def _as_bool(v, default=False) -> bool:
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    return str(v).strip().lower() in {"1", "true", "yes", "y", "sim"}


def _normalize_corners(corners, width: int, height: int, normalized: bool = False) -> np.ndarray:
    if not isinstance(corners, list) or len(corners) != 4:
        raise ValueError("corners must be a list of 4 points in TL,TR,BR,BL order")
    pts = np.array(corners, dtype=np.float32)
    if pts.shape != (4, 2):
        raise ValueError("corners must be [[x,y],[x,y],[x,y],[x,y]]")
    if normalized:
        pts[:, 0] *= float(width)
        pts[:, 1] *= float(height)
    return pts


def _quad_size(corners: np.ndarray) -> Tuple[int, int]:
    tl, tr, br, bl = corners
    w_top = np.linalg.norm(tr - tl)
    w_bottom = np.linalg.norm(br - bl)
    h_left = np.linalg.norm(bl - tl)
    h_right = np.linalg.norm(br - tr)
    w = max(1, int(round((w_top + w_bottom) / 2)))
    h = max(1, int(round((h_left + h_right) / 2)))
    return w, h


def _alpha_bbox(rgba: np.ndarray, threshold: int = 8):
    alpha = rgba[:, :, 3]
    ys, xs = np.where(alpha > threshold)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _prepare_design(design: Image.Image, target_w: int, target_h: int, padding: float = 0.06) -> np.ndarray:
    """Crop the real artwork and place it on a transparent canvas matching the print area.

    This avoids huge transparent margins making the artwork tiny while still preserving
    aspect ratio and giving a small safety margin inside the calibrated print area.
    """
    design = design.convert("RGBA")
    arr = np.array(design)
    bbox = _alpha_bbox(arr, threshold=8)
    if bbox:
        x0, y0, x1, y1 = bbox
        design = design.crop((x0, y0, x1, y1))
    # Fit inside target canvas with controlled padding.
    safe_w = max(1, int(round(target_w * (1 - 2 * padding))))
    safe_h = max(1, int(round(target_h * (1 - 2 * padding))))
    dw, dh = design.size
    if dw <= 0 or dh <= 0:
        raise ValueError("design image is empty")
    scale = min(safe_w / dw, safe_h / dh)
    nw, nh = max(1, int(round(dw * scale))), max(1, int(round(dh * scale)))
    design = design.resize((nw, nh), Image.LANCZOS)
    canvas = Image.new("RGBA", (target_w, target_h), (0, 0, 0, 0))
    canvas.alpha_composite(design, ((target_w - nw) // 2, (target_h - nh) // 2))
    return np.array(canvas)


def _warp_design(design_rgba: np.ndarray, base_shape, corners: np.ndarray) -> np.ndarray:
    h, w = design_rgba.shape[:2]
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, corners.astype(np.float32))
    H, W = base_shape[:2]
    warped = cv2.warpPerspective(
        design_rgba,
        M,
        (W, H),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    return warped


def _print_mask(base_shape, corners: np.ndarray) -> np.ndarray:
    H, W = base_shape[:2]
    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillConvexPoly(mask, corners.astype(np.int32), 255)
    return mask


def _apply_displacement(warped_rgba: np.ndarray, base_rgb: np.ndarray, mask: np.ndarray, disp_blur: int, disp_strength: float) -> np.ndarray:
    if disp_strength <= 0:
        return warped_rgba
    blur = max(1, int(disp_blur))
    if blur % 2 == 0:
        blur += 1

    gray = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray = cv2.GaussianBlur(gray, (blur, blur), 0)

    # Gradients from fabric light field create a subtle fold-following shift.
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    H, W = gray.shape
    grid_x, grid_y = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    map_x = grid_x + gx * float(disp_strength)
    map_y = grid_y + gy * float(disp_strength)

    out = cv2.remap(warped_rgba, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
    out[:, :, 3] = np.where(mask > 0, out[:, :, 3], 0).astype(np.uint8)
    return out


def _apply_shading(warped_rgba: np.ndarray, base_rgb: np.ndarray, mask: np.ndarray, light_strength: float, light_floor: float, light_ceil: float) -> np.ndarray:
    if light_strength <= 0:
        return warped_rgba
    out = warped_rgba.astype(np.float32)
    gray = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    region = gray[mask > 0]
    mean = float(region.mean()) if region.size else float(gray.mean())
    mean = max(mean, 1e-3)
    rel = gray / mean
    rel = 1.0 + (rel - 1.0) * float(light_strength)
    rel = np.clip(rel, float(light_floor), float(light_ceil))
    out[:, :, :3] *= rel[:, :, None]
    out[:, :, :3] = np.clip(out[:, :, :3], 0, 255)
    return out.astype(np.uint8)


def render_mockup(base_img: Image.Image, design_img: Image.Image, corners: np.ndarray, *,
                  disp_blur=7, disp_strength=12, light_strength=0.45,
                  light_floor=0.65, light_ceil=1.4, design_opacity=1.0,
                  design_padding=0.06) -> np.ndarray:
    base_rgba = np.array(base_img.convert("RGBA"))
    base_rgb = base_rgba[:, :, :3]
    print_w, print_h = _quad_size(corners)
    design_rgba = _prepare_design(design_img, print_w, print_h, padding=float(design_padding))
    if design_opacity < 1.0:
        design_rgba[:, :, 3] = np.clip(design_rgba[:, :, 3].astype(np.float32) * float(design_opacity), 0, 255).astype(np.uint8)

    warped = _warp_design(design_rgba, base_rgba.shape, corners)
    mask = _print_mask(base_rgba.shape, corners)
    warped = _apply_displacement(warped, base_rgb, mask, int(disp_blur), float(disp_strength))
    warped = _apply_shading(warped, base_rgb, mask, float(light_strength), float(light_floor), float(light_ceil))

    alpha = (warped[:, :, 3].astype(np.float32) / 255.0)[:, :, None]
    out_rgb = base_rgb.astype(np.float32) * (1 - alpha) + warped[:, :, :3].astype(np.float32) * alpha
    out = np.clip(out_rgb, 0, 255).astype(np.uint8)
    return out


def crop_print_area(out, corners, pad=0.35, square=True):
    """Recorta o composto para a zona de impressao, com margem de contexto."""
    H, W = out.shape[:2]
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    bw, bh = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    if square:
        half = max(bw, bh) * (1 + 2 * pad) / 2.0
        hx = hy = half
    else:
        hx = bw * (1 + 2 * pad) / 2.0
        hy = bh * (1 + 2 * pad) / 2.0
    X0, X1 = int(round(cx - hx)), int(round(cx + hx))
    Y0, Y1 = int(round(cy - hy)), int(round(cy + hy))
    if X0 < 0:
        X1 -= X0
        X0 = 0
    if Y0 < 0:
        Y1 -= Y0
        Y0 = 0
    if X1 > W:
        X0 -= (X1 - W)
        X1 = W
    if Y1 > H:
        Y0 -= (Y1 - H)
        Y1 = H
    X0, Y0 = max(0, X0), max(0, Y0)
    return out[Y0:Y1, X0:X1]


def _encode_jpeg(arr: np.ndarray, quality: int = 92) -> io.BytesIO:
    img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality), optimize=True)
    buf.seek(0)
    return buf


def _upload_imgbb(buf: io.BytesIO, key: str) -> str:
    buf.seek(0)
    r = requests.post(
        "https://api.imgbb.com/1/upload",
        data={"key": key},
        files={"image": ("mockup.jpg", buf, "image/jpeg")},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["data"]["url"]


@app.get("/")
def health():
    return jsonify({"status": "ok", "service": SERVICE, "ver": VERSION})


@app.post("/render")
def render_endpoint():
    data = request.get_json(force=True, silent=True) or {}
    try:
        base_url = data.get("base_image_url")
        design_url = data.get("design_url")
        if not base_url or not design_url:
            return jsonify({"error": "faltam base_image_url e/ou design_url"}), 400

        base_img = _download_image(base_url)
        design_img = _download_image(design_url)
        corners = _normalize_corners(data.get("corners"), base_img.width, base_img.height, _as_bool(data.get("normalized"), False))

        out = render_mockup(
            base_img,
            design_img,
            corners,
            disp_blur=int(data.get("disp_blur", 7)),
            disp_strength=float(data.get("disp_strength", 12)),
            light_strength=float(data.get("light_strength", 0.45)),
            light_floor=float(data.get("light_floor", 0.65)),
            light_ceil=float(data.get("light_ceil", 1.4)),
            design_opacity=float(data.get("design_opacity", 1.0)),
            design_padding=float(data.get("design_padding", 0.06)),
        )

        if data.get("crop") == "print_area":
            out = crop_print_area(
                out,
                corners,
                pad=float(data.get("crop_pad", 0.35)),
                square=_as_bool(data.get("crop_square"), True),
            )

        quality = int(data.get("jpeg_quality", 92))
        buf = _encode_jpeg(out, quality=quality)

        if _as_bool(data.get("return_image"), False):
            return send_file(buf, mimetype="image/jpeg", as_attachment=False, download_name="mockup.jpg")

        imgbb_key = data.get("imgbb_key") or os.getenv("IMGBB_KEY")
        if not imgbb_key:
            return jsonify({"error": "return_image=false exige imgbb_key ou env IMGBB_KEY"}), 400
        url = _upload_imgbb(buf, imgbb_key)
        return jsonify({"url": url})

    except requests.HTTPError as e:
        return jsonify({"error": f"download/upload falhou: {e}"}), 502
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        gc.collect()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
