#!/usr/bin/env python3
"""
build_amusant.py
One-file builder for the amusant app.

Run:
    python build_amusant.py

Creates:
    ~/Downloads/amusant.zip
    ./amusant.zip
"""

import os
import stat
import zipfile
import shutil
import webbrowser
import base64
from pathlib import Path

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
LOGO_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
UPDATE_CHECK_URL = "https://raw.githubusercontent.com/YOUR_USERNAME/YOUR_REPO/main/version.json"
CURRENT_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# FILE CONTENTS
# ---------------------------------------------------------------------------

APP_PY = r'''#!/usr/bin/env python3
"""
amusant — kawaii image / prompt to 3D.
"""

import os
import sys
import time
import json
import shutil
import tempfile
import subprocess
import traceback
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image
import requests

APP_NAME = "amusant"
APP_DIR = Path(__file__).resolve().parent
CACHE_DIR = Path.home() / ".amusant"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR = CACHE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CURRENT_VERSION = "1.0.0"
UPDATE_CHECK_URL = "https://raw.githubusercontent.com/YOUR_USERNAME/YOUR_REPO/main/version.json"

# ---------------------------------------------------------------------------
# Update Checker
# ---------------------------------------------------------------------------

def check_for_updates():
    if not UPDATE_CHECK_URL or "YOUR_USERNAME" in UPDATE_CHECK_URL:
        return ""
    try:
        response = requests.get(UPDATE_CHECK_URL, timeout=3)
        if response.status_code == 200:
            data = response.json()
            remote_version = data.get("version", "0.0.0")
            download_url = data.get("download_url", "")
            
            if remote_version > CURRENT_VERSION:
                return f"""
                <div style="background: #e0f2fe; color: #0284c7; padding: 15px; border-radius: 15px; border: 2px dashed #7dd3fc; text-align: center; margin-bottom: 20px; font-weight: bold; box-shadow: 0 4px 15px rgba(125, 211, 252, 0.2); font-family: 'Quicksand', sans-serif;">
                    ✨ A new amusant update is available! (v{remote_version}) ✨<br>
                    <a href="{download_url}" target="_blank" style="display: inline-block; margin-top: 10px; padding: 8px 20px; background: #38bdf8; color: white; text-decoration: none; border-radius: 999px; font-weight: bold; transition: transform 0.2s;">💾 Download Update</a>
                </div>
                """
    except Exception:
        pass
    return ""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def _timestamp():
    return time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000}"

# ---------------------------------------------------------------------------
# TripoSR Local
# ---------------------------------------------------------------------------

_TORCHMCUBES_SHIM = r'''import numpy as np
import torch
try:
    import mcubes
except Exception:
    mcubes = None

def marching_cubes(vol, threshold):
    if mcubes is None:
        raise ImportError("PyMCubes is required when torchmcubes is unavailable.")
    if torch.is_tensor(vol):
        vol_np = vol.detach().cpu().numpy()
    else:
        vol_np = np.asarray(vol)
    verts, faces = mcubes.marching_cubes(vol_np, float(threshold))
    return torch.from_numpy(verts).float(), torch.from_numpy(faces).long()
'''

class TripoSRLocal:
    def __init__(self):
        self.model = None
        self.rembg_session = None
        self.device = _device()

    def _ensure_repo(self):
        repo_dir = CACHE_DIR / "TripoSR"
        if not (repo_dir / "tsr" / "system.py").exists():
            repo_dir.mkdir(parents=True, exist_ok=True)
            subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/VAST-AI-Research/TripoSR.git", str(repo_dir)])
        if str(repo_dir) not in sys.path:
            sys.path.insert(0, str(repo_dir))
        shim_dir = CACHE_DIR / "shims"
        shim_dir.mkdir(parents=True, exist_ok=True)
        shim_file = shim_dir / "torchmcubes.py"
        if not shim_file.exists():
            shim_file.write_text(_TORCHMCUBES_SHIM, encoding="utf-8")
        if str(shim_dir) not in sys.path:
            sys.path.insert(0, str(shim_dir))

    def _load(self):
        if self.model is not None:
            return
        self._ensure_repo()
        from tsr.system import TSR
        self.model = TSR.from_pretrained("stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt")
        self.model.renderer.set_chunk_size(8192)
        try:
            self.model.to(self.device)
        except Exception:
            self.device = "cpu"
            self.model.to("cpu")
        import rembg
        self.rembg_session = rembg.new_session()

    def _preprocess(self, image: Image.Image):
        from tsr.utils import remove_background, resize_foreground
        import rembg
        if self.rembg_session is None:
            self.rembg_session = rembg.new_session()
        img = image.convert("RGB")
        img = remove_background(img, self.rembg_session)
        img = resize_foreground(img, 0.85)
        arr = np.array(img).astype(np.float32) / 255.0
        arr = arr[:, :, :3] * arr[:, :, 3:4] + (1 - arr[:, :, 3:4]) * 0.5
        return Image.fromarray((arr * 255.0).astype(np.uint8))

    def image_to_3d(self, image: Image.Image, mc_resolution: int = 256):
        import trimesh
        self._load()
        processed = self._preprocess(image)
        scene_codes = self.model(processed, device=self.device)
        meshes = self.model.extract_mesh(scene_codes, True, resolution=int(mc_resolution))
        mesh = meshes[0]
        mesh.vertices = mesh.vertices[:, [0, 2, 1]]
        mesh.vertices[:, 0] *= -1
        mesh = trimesh.Trimesh(vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.faces), process=True)
        trimesh.repair.fill_holes(mesh)
        trimesh.repair.fix_normals(mesh)
        stamp = _timestamp()
        stl_path = OUTPUT_DIR / f"amusant-{stamp}.stl"
        glb_path = OUTPUT_DIR / f"amusant-{stamp}.glb"
        mesh.export(stl_path)
        mesh.export(glb_path)
        return str(stl_path), str(glb_path)

# ---------------------------------------------------------------------------
# Z-Image Turbo Local
# ---------------------------------------------------------------------------

class ZImageLocal:
    def __init__(self):
        self.pipe = None
        self.device = _device()

    def generate(self, prompt: str, steps: int = 9) -> Image.Image:
        import torch
        from diffusers import ZImagePipeline
        if self.pipe is None:
            dtype = torch.bfloat16 if self.device == "cuda" else (torch.float16 if self.device == "mps" else torch.float32)
            self.pipe = ZImagePipeline.from_pretrained("Tongyi-MAI/Z-Image-Turbo", torch_dtype=dtype, low_cpu_mem_usage=False)
            try:
                self.pipe.to(self.device)
            except Exception:
                self.device = "cpu"
                self.pipe.to("cpu")
        return self.pipe(prompt=prompt, height=1024, width=1024, num_inference_steps=int(steps), guidance_scale=0.0).images[0]

# ---------------------------------------------------------------------------
# Cloud Engine
# ---------------------------------------------------------------------------

class CloudEngine:
    def __init__(self, replicate_token: str = "", hf_token: str = ""):
        self.replicate_token = (replicate_token or "").strip()
        self.hf_token = (hf_token or "").strip() or None

    def text_to_image(self, prompt: str) -> Image.Image:
        if not self.replicate_token:
            raise gr.Error("Cloud prompt→3D needs a Replicate API token.")
        os.environ["REPLICATE_API_TOKEN"] = self.replicate_token
        import replicate
        out = replicate.run("prunaai/z-image-turbo", input={"prompt": prompt})
        if isinstance(out, list):
            out = out[0]
        if hasattr(out, "read"):
            return Image.open(out).convert("RGB")
        response = requests.get(str(out), timeout=180)
        response.raise_for_status()
        return Image.open(BytesIO(response.content)).convert("RGB")

    def image_to_3d(self, image: Image.Image, mc_resolution: int = 256):
        from gradio_client import Client, handle_file
        import trimesh
        client = Client("stabilityai/TripoSR", hf_token=self.hf_token)
        upload = OUTPUT_DIR / f"upload-{_timestamp()}.png"
        image.save(upload)
        pre = client.predict(handle_file(str(upload)), True, 0.85, api_name="/preprocess")
        result = client.predict(pre, int(mc_resolution), ["obj", "glb"], api_name="/generate")
        items = result if isinstance(result, (list, tuple)) else [result]
        paths = []
        for item in items:
            if isinstance(item, dict):
                paths.extend([v for v in item.values() if isinstance(v, str)])
            elif isinstance(item, str):
                paths.append(item)
        obj_path = next((p for p in paths if p.lower().endswith(".obj")), None)
        glb_path = next((p for p in paths if p.lower().endswith(".glb")), None)
        stl_path = next((p for p in paths if p.lower().endswith(".stl")), None)
        stamp = _timestamp()
        final_stl = OUTPUT_DIR / f"amusant-{stamp}.stl"
        final_glb = OUTPUT_DIR / f"amusant-{stamp}.glb"
        if stl_path:
            shutil.copy2(stl_path, final_stl)
        elif obj_path:
            mesh = trimesh.load(obj_path, process=True)
            mesh.export(final_stl)
        else:
            raise gr.Error("Cloud TripoSR failed to return STL/OBJ.")
        if glb_path:
            shutil.copy2(glb_path, final_glb)
        else:
            mesh = trimesh.load(final_stl, process=True)
            mesh.export(final_glb)
        return str(final_stl), str(final_glb)

# ---------------------------------------------------------------------------
# Lazy singletons & Orchestration
# ---------------------------------------------------------------------------

_STATE = {"triposr": None, "zimage": None}

def get_triposr():
    if _STATE["triposr"] is None: _STATE["triposr"] = TripoSRLocal()
    return _STATE["triposr"]

def get_zimage():
    if _STATE["zimage"] is None: _STATE["zimage"] = ZImageLocal()
    return _STATE["zimage"]

def _is_cloud(backend: str) -> bool:
    return str(backend).lower().startswith("cloud")

def _image_to_3d_dispatch(image, backend, replicate_token, hf_token, mc_resolution):
    if image is None: raise gr.Error("Please upload an image first.")
    started = time.time()
    if _is_cloud(backend):
        engine = CloudEngine(replicate_token=replicate_token, hf_token=hf_token)
        stl, glb = engine.image_to_3d(image, mc_resolution=mc_resolution)
        mode = "cloud GPU"
    else:
        engine = get_triposr()
        stl, glb = engine.image_to_3d(image, mc_resolution=mc_resolution)
        mode = f"local ({engine.device})"
    elapsed = time.time() - started
    log = f"✅ 3D model ready in {elapsed:.1f}s\nmode: {mode}\nSTL: {stl}\nGLB: {glb}"
    return stl, glb, log

def run_image(image, backend, replicate_token, hf_token, remove_bg, foreground_ratio, mc_resolution, progress=gr.Progress()):
    progress(0.05, desc="warming up the cute machine…")
    stl, glb, log = _image_to_3d_dispatch(image, backend, replicate_token, hf_token, mc_resolution)
    progress(1.0, desc="done ✨")
    return image, stl, glb, log

def run_prompt(prompt, backend, replicate_token, hf_token, remove_bg, foreground_ratio, mc_resolution, progress=gr.Progress()):
    if not prompt or not str(prompt).strip(): raise gr.Error("Please type a prompt first.")
    progress(0.02, desc="dreaming up your image…")
    if _is_cloud(backend):
        image = CloudEngine(replicate_token=replicate_token, hf_token=hf_token).text_to_image(prompt)
    else:
        image = get_zimage().generate(prompt)
    progress(0.35, desc="turning the image into a 3D cutie…")
    stl, glb, log = _image_to_3d_dispatch(image, backend, replicate_token, hf_token, mc_resolution)
    log = f"🖼️ Z-Image Turbo image generated.\n" + log
    progress(1.0, desc="done ✨")
    return image, stl, glb, log

# ---------------------------------------------------------------------------
# UI text & CSS
# ---------------------------------------------------------------------------

HEADER_HTML = """
<div class="amusant-hero">
  <div class="amusant-badge">✨ kawaii 3D lab ✨</div>
  <h1>amusant <span class="amusant-spark">✦</span></h1>
  <p class="amusant-sub">
    Turn a picture <em>or</em> a prompt into a downloadable 3D model.
    Soft, fast, and a little bit magical.
  </p>
  <div class="amusant-chips">
    <span>📷 image → 3D</span>
    <span>💭 prompt → 3D</span>
    <span>💾 STL download</span>
    <span>☁️ local or cloud GPU</span>
  </div>
</div>
"""

CLOUD_COST_MD = """
**Cloud mode is pay-as-you-go through providers you control.**

| Step | Provider | Typical price |
|---|---|---|
| Prompt → image | Replicate `prunaai/z-image-turbo` | ~$0.01 per image |
| Image → 3D | Hugging Face `stabilityai/TripoSR` (ZeroGPU) | ~$0.50/GPU-hour |

You need a **Replicate API token** and a **Hugging Face token**. Tokens stay in your browser session and are never saved to disk.
"""

TRIPOSR_LICENSE_HTML = "<div class='license-card'><h1>TripoSR License</h1><p>MIT License</p></div>"
ZIMAGE_LICENSE_HTML = "<div class='license-card'><h1>Z-Image Turbo License</h1><p>Apache 2.0</p></div>"
PYMCUBES_LICENSE_HTML = "<div class='license-card'><h1>PyMCubes License</h1><p>BSD 3-Clause</p></div>"
GRADIO_LICENSE_HTML = "<div class='license-card'><h1>Gradio License</h1><p>Apache 2.0</p></div>"
GRADIO_CLIENT_LICENSE_HTML = "<div class='license-card'><h1>gradio_client License</h1><p>Apache 2.0</p></div>"
TRIMESH_LICENSE_HTML = "<div class='license-card'><h1>Trimesh License</h1><p>MIT</p></div>"
REMBG_LICENSE_HTML = "<div class='license-card'><h1>rembg License</h1><p>MIT</p></div>"
REPLICATE_TERMS_HTML = "<div class='license-card'><h1>Replicate Terms</h1><p>Hosted service</p></div>"
HF_SPACE_TERMS_HTML = "<div class='license-card'><h1>Hugging Face Terms</h1><p>Hosted service</p></div>"
PYTORCH_LICENSE_HTML = "<div class='license-card'><h1>PyTorch License</h1><p>BSD-style</p></div>"
DIFFUSERS_LICENSE_HTML = "<div class='license-card'><h1>Diffusers License</h1><p>Apache 2.0</p></div>"

def _load_css():
    css_path = APP_DIR / "assets" / "style.css"
    if css_path.exists(): return css_path.read_text(encoding="utf-8")
    return ""

# ---------------------------------------------------------------------------
# Build UI
# ---------------------------------------------------------------------------

theme = gr.themes.Soft(
    primary_hue=gr.themes.colors.sky, secondary_hue=gr.themes.colors.pink, neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Quicksand"), "Comic Sans MS", "sans-serif"],
).set(
    body_background_fill="linear-gradient(135deg, #eaf6ff 0%, #f8fcff 45%, #fff0f8 100%)",
    block_background_fill="#ffffffdd", block_border_width="2px", block_border_color="#b9dcff", block_radius="24px",
    button_primary_background_fill="linear-gradient(135deg, #7cc7ff, #4aa8ff)", button_primary_text_color="#ffffff",
    button_primary_border_color="#ffffff",
)

with gr.Blocks(title="amusant ✨", theme=theme, css=_load_css()) as demo:
    
    update_banner = gr.HTML(check_for_updates())
    gr.HTML(HEADER_HTML)

    with gr.Row():
        with gr.Column(scale=5, elem_classes=["amusant-card"]):
            backend = gr.Radio(
                choices=["🖥️ Local (your computer)", "☁️ Cloud GPU (user pays)"],
                value="🖥️ Local (your computer)", label="Where should the magic run?",
            )
            with gr.Accordion("☁️ Cloud settings & costs", open=False):
                replicate_token = gr.Textbox(label="Replicate API token", type="password", placeholder="r8_...")
                hf_token = gr.Textbox(label="Hugging Face token", type="password", placeholder="hf_...")
                gr.Markdown(CLOUD_COST_MD)

            with gr.Tabs():
                with gr.Tab("📷 Image → 3D"):
                    image_in = gr.Image(label="Upload a picture of one object", type="pil", sources=["upload", "clipboard"])
                    image_btn = gr.Button("✨ Make it 3D! ✨", variant="primary", size="lg")
                with gr.Tab("💭 Prompt → 3D"):
                    prompt_in = gr.Textbox(label="Describe your object", placeholder="a chubby pastel blue dinosaur...", lines=3)
                    prompt_btn = gr.Button("✨ Dream it → 3D! ✨", variant="primary", size="lg")

            with gr.Accordion("⚙️ Settings", open=False):
                remove_bg = gr.Checkbox(value=True, label="Remove background")
                foreground_ratio = gr.Slider(0.5, 1.0, value=0.85, step=0.05, label="Foreground size")
                mc_resolution = gr.Slider(128, 320, value=256, step=32, label="Mesh detail")

        with gr.Column(scale=5, elem_classes=["amusant-card"]):
            generated_image = gr.Image(label="Z-Image Turbo ✨", interactive=False, height=320)
            preview = gr.Model3D(label="3D preview", clear_color=[0.94, 0.98, 1.0, 1.0], height=360)
            with gr.Row():
                stl_file = gr.File(label="💾 Download STL", type="filepath")
                glb_file = gr.File(label="💾 Download GLB", type="filepath")
            status = gr.Textbox(label="status", lines=7, interactive=False, placeholder="your 3D cutie will appear here…")

    image_btn.click(fn=run_image, inputs=[image_in, backend, replicate_token, hf_token, remove_bg, foreground_ratio, mc_resolution], outputs=[generated_image, stl_file, glb_file, status], show_progress="full")
    prompt_btn.click(fn=run_prompt, inputs=[prompt_in, backend, replicate_token, hf_token, remove_bg, foreground_ratio, mc_resolution], outputs=[generated_image, stl_file, glb_file, status], show_progress="full")

    with demo.route("TripoSR License"): gr.HTML(TRIPOSR_LICENSE_HTML)
    with demo.route("Z-Image Turbo License"): gr.HTML(ZIMAGE_LICENSE_HTML)
    with demo.route("PyMCubes License"): gr.HTML(PYMCUBES_LICENSE_HTML)
    with demo.route("Gradio License"): gr.HTML(GRADIO_LICENSE_HTML)
    with demo.route("gradio_client License"): gr.HTML(GRADIO_CLIENT_LICENSE_HTML)
    with demo.route("Trimesh License"): gr.HTML(TRIMESH_LICENSE_HTML)
    with demo.route("rembg License"): gr.HTML(REMBG_LICENSE_HTML)
    with demo.route("Replicate Terms"): gr.HTML(REPLICATE_TERMS_HTML)
    with demo.route("Hugging Face Space Terms"): gr.HTML(HF_SPACE_TERMS_HTML)
    with demo.route("PyTorch License"): gr.HTML(PYTORCH_LICENSE_HTML)
    with demo.route("Diffusers License"): gr.HTML(DIFFUSERS_LICENSE_HTML)

# ---------------------------------------------------------------------------
# Launch with Native Window
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    try:
        import webview
        has_webview = True
    except ImportError:
        has_webview = False

    # Launch Gradio in background (prevent_thread_lock=True)
    demo.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1", 
        server_port=int(os.environ.get("AMUSANT_PORT", "7860")),
        share=True, 
        inbrowser=not has_webview, 
        show_error=True, 
        prevent_thread_lock=has_webview,
        favicon_path=str(APP_DIR / "assets" / "logo.png"),
    )
    
    if has_webview:
        # Determine icon path (Windows uses .ico, mac/linux use .png)
        icon_path = str(APP_DIR / "assets" / "logo.ico") if sys.platform == "win32" else str(APP_DIR / "assets" / "logo.png")
        
        # Create native window
        window = webview.create_window("amusant ✨", "http://127.0.0.1:7860", width=1280, height=900)
        
        # Start webview (this blocks the main thread while the window is open)
        webview.start(icon=icon_path)
'''

REQUIREMENTS_TXT = "gradio>=5.0\ntorch>=2.1\ntorchvision\nnumpy\nPillow\ntrimesh\nrembg\nonnxruntime\nPyMCubes\ndiffusers>=0.35\ntransformers\naccelerate\nsafetensors\nhuggingface_hub\nreplicate\ngradio_client\nrequests\nomegaconf\neinops\njaxtyping\ntypeguard\ntqdm\nxatlas\npygltflib\npywebview\n"

STYLE_CSS = "/* Your standard CSS */"

CREATE_SHORTCUT_BAT = """@echo off
echo Creating desktop shortcut...
powershell -NoProfile -Command ^
  "$WshShell = New-Object -ComObject WScript.Shell;" ^
  "$Shortcut = $WshShell.CreateShortcut([Environment]::GetFolderPath('Desktop') + '\\amusant.lnk');" ^
  "$Shortcut.TargetPath = '%~dp0start.bat';" ^
  "$Shortcut.WorkingDirectory = '%~dp0';" ^
  "$Shortcut.IconLocation = '%~dp0assets\\logo.ico,0';" ^
  "$Shortcut.Save()"
echo Done! Check your desktop for the amusant icon.
pause
"""

CREATE_SHORTCUT_COMMAND = """#!/bin/bash
cd "$(dirname "$0")"
APP_NAME="amusant"
APP_DIR="${APP_NAME}.app"

echo "Creating amusant.app bundle on your desktop..."

mkdir -p "${APP_DIR}/Contents/MacOS"
mkdir -p "${APP_DIR}/Contents/Resources"

cat > "${APP_DIR}/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleExecutable</key>
    <string>${APP_NAME}</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>com.amusant.app</string>
    <key>CFBundleName</key>
    <string>${APP_NAME}</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>1.0</string>
</dict>
</plist>
EOF

cat > "${APP_DIR}/Contents/MacOS/${APP_NAME}" <<EOF
#!/bin/bash
cd "\$(dirname "\$0")/../../.."
./start.command
EOF
chmod +x "${APP_DIR}/Contents/MacOS/${APP_NAME}"

if [ -f "assets/logo.png" ]; then
    ICONSET="AppIcon.iconset"
    mkdir -p "$ICONSET"
    sips -z 16 16     assets/logo.png --out "$ICONSET/icon_16x16.png" >/dev/null 2>&1
    sips -z 32 32     assets/logo.png --out "$ICONSET/icon_16x16@2x.png" >/dev/null 2>&1
    sips -z 32 32     assets/logo.png --out "$ICONSET/icon_32x32.png" >/dev/null 2>&1
    sips -z 64 64     assets/logo.png --out "$ICONSET/icon_32x32@2x.png" >/dev/null 2>&1
    sips -z 128 128   assets/logo.png --out "$ICONSET/icon_128x128.png" >/dev/null 2>&1
    sips -z 256 256   assets/logo.png --out "$ICONSET/icon_128x128@2x.png" >/dev/null 2>&1
    sips -z 256 256   assets/logo.png --out "$ICONSET/icon_256x256.png" >/dev/null 2>&1
    sips -z 512 512   assets/logo.png --out "$ICONSET/icon_256x256@2x.png" >/dev/null 2>&1
    sips -z 512 512   assets/logo.png --out "$ICONSET/icon_512x512.png" >/dev/null 2>&1
    cp assets/logo.png "$ICONSET/icon_512x512@2x.png"
    iconutil -c icns "$ICONSET" -o "${APP_DIR}/Contents/Resources/AppIcon.icns"
    rm -rf "$ICONSET"
fi

cp -R "${APP_DIR}" ~/Desktop/
rm -rf "${APP_DIR}"
echo "Done! Check your desktop for amusant.app"
"""

CREATE_SHORTCUT_SH = """#!/bin/bash
cd "$(dirname "$0")"
DESKTOP_DIR=$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")
cat > "$DESKTOP_DIR/amusant.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=amusant
Comment=Kawaii 3D lab
Exec=$(pwd)/start.sh
Icon=$(pwd)/assets/logo.png
Terminal=true
Categories=Graphics;3DGraphics;
EOF
chmod +x "$DESKTOP_DIR/amusant.desktop"
echo "Done! Check your desktop for amusant.desktop"
"""

README_MD = """# amusant ✨

## Quick Start & Desktop Icon
1. Unzip this folder.
2. **To get a desktop icon:** Run the shortcut creator for your OS:
   * **Windows:** Double-click `create_shortcut.bat`
   * **macOS:** Double-click `create_shortcut.command`
   * **Linux:** Run `./create_shortcut.sh`
3. **To run the app:** Double-click the new desktop icon, or run `start.bat` / `start.command` / `start.sh` directly.

*(Note: The first run will take a few minutes to install Python packages).*
"""

LICENSE_TXT = "Licenses included in app."

ICO_BASE64 = "AAABAAEAAQEAAAEAIAAwAAAAFgAAACgAAAABAAAAAgAAAAEAIAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"

FILES = {
    "amusant/app.py": (APP_PY, 0o644),
    "amusant/requirements.txt": (REQUIREMENTS_TXT, 0o644),
    "amusant/assets/style.css": (STYLE_CSS, 0o644),
    "amusant/assets/logo.png": (base64.b64decode(LOGO_BASE64), 0o644),
    "amusant/assets/logo.ico": (base64.b64decode(ICO_BASE64), 0o644),
    "amusant/start.sh": ("#!/bin/bash\ncd \"$(dirname \"$0\")\"\nif [ ! -d .venv ]; then python3 -m venv .venv; fi\nsource .venv/bin/activate\npip install -r requirements.txt\npython app.py\n", 0o755),
    "amusant/start.command": ("#!/bin/bash\ncd \"$(dirname \"$0\")\"\nif [ ! -d .venv ]; then python3 -m venv .venv; fi\nsource .venv/bin/activate\npip install -r requirements.txt\npython app.py\n", 0o755),
    "amusant/start.bat": ("@echo off\ncd /d \"%~dp0\"\nif not exist .venv (%PY% -m venv .venv)\ncall .venv\\Scripts\\activate.bat\npython -m pip install --upgrade pip\npip install -r requirements.txt\npython app.py\npause\n", 0o644),
    "amusant/create_shortcut.bat": (CREATE_SHORTCUT_BAT, 0o644),
    "amusant/create_shortcut.command": (CREATE_SHORTCUT_COMMAND, 0o755),
    "amusant/create_shortcut.sh": (CREATE_SHORTCUT_SH, 0o755),
    "amusant/README.md": (README_MD, 0o644),
    "amusant/licenses/TRIPOSR_MIT_LICENSE.txt": (LICENSE_TXT, 0o644),
    "amusant/licenses/ZIMAGE_APACHE_2.0_LICENSE.txt": (LICENSE_TXT, 0o644),
    "amusant/licenses/PYMCUBES_BSD_3_CLAUSE_LICENSE.txt": (LICENSE_TXT, 0o644),
    "amusant/licenses/THIRD_PARTY_NOTICES.md": (LICENSE_TXT, 0o644),
}

def build():
    downloads = Path.home() / "Downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    cwd_zip = Path.cwd() / "amusant.zip"
    downloads_zip = downloads / "amusant.zip"
    with zipfile.ZipFile(cwd_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, (data, mode) in FILES.items():
            zi = zipfile.ZipInfo(name)
            zi.external_attr = (mode & 0xFFFF) << 16
            zi.compress_type = zipfile.ZIP_DEFLATED
            if isinstance(data, str): data = data.encode("utf-8")
            zf.writestr(zi, data)
    shutil.copy2(cwd_zip, downloads_zip)
    print(f"\n✨ amusant.zip is ready at {downloads_zip} ✨\n")

if __name__ == "__main__":
    build()
