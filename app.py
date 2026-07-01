"""
MidStudio — Mockup Render Service
----------------------------------
Aplica um design numa imagem base (foto de produto) com:
  - perspetiva (4 cantos da zona de impressao)
  - displacement automatico (vincos extraidos da luminancia da base)
  - shading automatico (sombras/luzes dos vincos, relativas a media da zona)

Sem Photoshop, sem PSD, sem SaaS. Deterministico e reutilizavel.
Mesmo padrao do padel-alpha-clean: devolve {"url": "..."} via ImgBB.

Deploy no Render:
  Build:  pip install -r requirements.txt
  Start:  gunicorn app:app --bind 0.0.0.0:$PORT --timeout 120
"""

import os
import base64

import cv2
import numpy as np
import requests
from flask import Flask, request, jsonify

app = Flask(__name__)

# ImgBB (MidStudio). Podes sobrepor via env var IMGBB_KEY no Render.
IMGBB_KEY = os.environ.get("IMGBB_KEY", "d0dc19efdaceb9407d7883ad808009f5")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def fetch_image(url, flags=cv2.IMREAD_UNCHANGED):
    r = requests.get(url, timeout=45)
    r.raise_for_status()
    arr = np.frombuffer(r.content, np.uint8)
    img = cv2.imdecode(arr, flags)
    if img is None:
        raise ValueError(f"Nao consegui descodificar imagem: {url}")
    return img


def ensure_bgra(img):
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    if img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    return img


def upload_imgbb(bgr):
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Falha a codificar PNG")
    b64 = base64.b64encode(buf.tobytes()).decode()
    resp = requests.post(
        "https://api.imgbb.com/1/upload",
        data={"key": IMGBB_KEY, "image": b64},
        timeout=90,
    )
    resp.raise_for_status()
    return resp.json()["data"]["url"]


# --------------------------------------------------------------------------- #
# Core render
# --------------------------------------------------------------------------- #
def render_mockup(base, design, corners, p):
    """
    base    : BGR uint8  (foto do produto)
    design  : BGRA/BGR uint8 (o teu design; alpha respeitado se existir)
    corners : [[x,y] x4]  ordem TL, TR, BR, BL  (pixeis da base)
    p       : dict de parametros
    """
    H, W = base.shape[:2]
    base_bgr = base[:, :, :3].astype(np.float32)

    # 1) Perspetiva: coloca o design no quadrilatero definido pelos cantos
    dh, dw = design.shape[:2]
    src = np.float32([[0, 0], [dw, 0], [dw, dh], [0, dh]])
    dst = np.float32(corners)
    M = cv2.getPerspectiveTransform(src, dst)

    d_rgba = ensure_bgra(design).astype(np.float32)
    warped = cv2.warpPerspective(
        d_rgba, M, (W, H),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )
    design_rgb = warped[:, :, :3]
    design_a = warped[:, :, 3] / 255.0  # mascara 0..1

    # 2) Displacement: mapa derivado da luminancia da base (os vincos)
    gray = cv2.cvtColor(base[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32)
    blur = int(p["disp_blur"])
    gray_b = cv2.GaussianBlur(gray, (blur * 2 + 1, blur * 2 + 1), 0) if blur > 0 else gray

    norm = (gray_b / 255.0) - 0.5          # -0.5..0.5
    shift = (norm * float(p["disp_strength"])).astype(np.float32)

    gx, gy = np.meshgrid(np.arange(W), np.arange(H))
    map_x = (gx + shift).astype(np.float32)
    map_y = (gy + shift).astype(np.float32)

    design_rgb = cv2.remap(design_rgb, map_x, map_y,
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    design_a = cv2.remap(design_a, map_x, map_y,
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    # 3) Shading: luz/sombra dos vincos, RELATIVA a media da zona de impressao
    #    (preserva as cores do design, so aplica variacao dos vincos)
    mask_bool = design_a > 0.01
    mean_lum = (gray[mask_bool].mean() / 255.0) if mask_bool.any() else 0.5
    mean_lum = max(mean_lum, 1e-3)

    rel = (gray / 255.0) / mean_lum
    rel = 1.0 + (rel - 1.0) * float(p["light_strength"])
    rel = np.clip(rel, float(p["light_floor"]), float(p["light_ceil"]))[:, :, None]

    shaded = np.clip((design_rgb / 255.0) * rel, 0, 1) * 255.0

    # 4) Composite sobre a base
    alpha = (design_a * float(p["design_opacity"]))[:, :, None]
    out = base_bgr * (1 - alpha) + shaded * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@app.route("/", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "midstudio-mockup-render"})


@app.route("/render", methods=["POST"])
def render_endpoint():
    try:
        data = request.get_json(force=True)

        base = fetch_image(data["base_image_url"], cv2.IMREAD_COLOR)
        design = fetch_image(data["design_url"], cv2.IMREAD_UNCHANGED)

        H, W = base.shape[:2]
        corners = data["corners"]
        if data.get("normalized"):                       # cantos em 0..1
            corners = [[c[0] * W, c[1] * H] for c in corners]

        p = {
            "disp_strength":  data.get("disp_strength", 12),   # px de deslocamento
            "disp_blur":      data.get("disp_blur", 3),        # suavizacao do mapa
            "light_strength": data.get("light_strength", 0.7), # intensidade do shading
            "light_floor":    data.get("light_floor", 0.5),    # sombra maxima
            "light_ceil":     data.get("light_ceil", 1.6),     # brilho maximo
            "design_opacity": data.get("design_opacity", 1.0),
        }

        out = render_mockup(base, design, corners, p)

        if data.get("return_base64"):
            ok, buf = cv2.imencode(".png", out)
            return jsonify({"image_base64": base64.b64encode(buf.tobytes()).decode()})

        return jsonify({"url": upload_imgbb(out)})

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
