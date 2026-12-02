#!/usr/bin/env python3
"""
build_amusant.py
"""
import os
import stat
import zipfile
import shutil
import webbrowser
import base64
from pathlib import Path

LOGO_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
UPDATE_CHECK_URL = "https://raw.githubusercontent.com/YOUR_USERNAME/YOUR_REPO/main/version.json"
CURRENT_VERSION = "1.0.0"

APP_PY = r'''#!/usr/bin/env python3
import os, sys, time, json, shutil, tempfile, subprocess, traceback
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

def check_for_updates():
    if not UPDATE_CHECK_URL or "YOUR_USERNAME" in UPDATE_CHECK_URL: return ""
    try:
        response = requests.get(UPDATE_CHECK_URL, timeout=3)
        if response.status_code == 200:
            data = response.json()
            remote_version = data.get("version", "0.0.0")
            download_url = data.get("download_url", "")
            if remote_version > CURRENT_VERSION:
                return f"""<div style="background: #e0f2fe; color: #0284c7; padding: 15px; border-radius: 15px; border: 2px dashed #7dd3fc; text-align: center; margin-bottom: 20px; font-weight: bold; box-shadow: 0 4px 15px rgba(125, 211, 252, 0.2); font-family: 'Quicksand', sans-serif;">✨ A new amusant update is available! (v{remote_version}) ✨<br><a href="{download_url}" target="_blank" style="display: inline-block; margin-top: 10px; padding: 8px 20px; background: #38bdf8; color: white; text-decoration: none; border-radius: 999px; font-weight: bold;">💾 Download Update</a></div>"""
    except Exception: pass
    return ""

def _device():
    import torch
    if torch.cuda.is_available(): return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available(): return "mps"
    return "cpu"

def _timestamp(): return time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000}"

# FIXED: Used r""" instead of r''' to prevent syntax error
_TORCHMCUBES_SHIM = r"""import numpy as np
import torch
try:
    import mcubes
except Exception:
    mcubes = None
def marching_cubes(vol, threshold):
    if mcubes is None: raise ImportError("PyMCubes required.")
    vol_np = vol.detach().cpu().numpy() if torch.is_tensor(vol) else np.asarray(vol)
    verts, faces = mcubes.marching_cubes(vol_np, float(threshold))
    return torch.from_numpy(verts).float(), torch.from_numpy(faces).long()
"""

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
        if str(repo_dir) not in sys.path: sys.path.insert(0, str(repo_dir))
        shim_dir = CACHE_DIR / "shims"
        shim_dir.mkdir(parents=True, exist_ok=True)
        shim_file = shim_dir / "torchmcubes.py"
        if not shim_file.exists(): shim_file.write_text(_TORCHMCUBES_SHIM, encoding="utf-8")
        if str(shim_dir) not in sys.path: sys.path.insert(0, str(shim_dir))

    def _load(self):
        if self.model is not None: return
        self._ensure_repo()
        from tsr.system import TSR
        self.model = TSR.from_pretrained("stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt")
        self.model.renderer.set_chunk_size(8192)
        try: self.model.to(self.device)
        except Exception:
            self.device = "cpu"
            self.model.to("cpu")
        import rembg
        self.rembg_session = rembg.new_session()

    def _preprocess(self, image: Image.Image):
        from tsr.utils import remove_background, resize_foreground
        import rembg
        if self.rembg_session is None: self.rembg_session = rembg.new_session()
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
            try: self.pipe.to(self.device)
            except Exception:
                self.device = "cpu"
                self.pipe.to("cpu")
        return self.pipe(prompt=prompt, height=1024, width=1024, num_inference_steps=int(steps), guidance_scale=0.0).images[0]

class CloudEngine:
    def __init__(self, replicate_token: str = "", hf_token: str = ""):
        self.replicate_token = (replicate_token or "").strip()
        self.hf_token = (hf_token or "").strip() or None

    def text_to_image(self, prompt: str) -> Image.Image:
        if not self.replicate_token: raise gr.Error("Cloud prompt→3D needs a Replicate API token.")
        os.environ["REPLICATE_API_TOKEN"] = self.replicate_token
        import replicate
        out = replicate.run("prunaai/z-image-turbo", input={"prompt": prompt})
        if isinstance(out, list): out = out[0]
        if hasattr(out, "read"): return Image.open(out).convert("RGB")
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
            if isinstance(item, dict): paths.extend([v for v in item.values() if isinstance(v, str)])
            elif isinstance(item, str): paths.append(item)
        obj_path = next((p for p in paths if p.lower().endswith(".obj")), None)
        glb_path = next((p for p in paths if p.lower().endswith(".glb")), None)
        stl_path = next((p for p in paths if p.lower().endswith(".stl")), None)
        stamp = _timestamp()
        final_stl = OUTPUT_DIR / f"amusant-{stamp}.stl"
        final_glb = OUTPUT_DIR / f"amusant-{stamp}.glb"
        if stl_path: shutil.copy2(stl_path, final_stl)
        elif obj_path:
            mesh = trimesh.load(obj_path, process=True)
            mesh.export(final_stl)
        else: raise gr.Error("Cloud TripoSR failed to return STL/OBJ.")
        if glb_path: shutil.copy2(glb_path, final_glb)
        else:
            mesh = trimesh.load(final_stl, process=True)
            mesh.export(final_glb)
        return str(final_stl), str(final_glb)

_STATE = {"triposr": None, "zimage": None}
def get_triposr():
    if _STATE["triposr"] is None: _STATE["triposr"] = TripoSRLocal()
    return _STATE["triposr"]
def get_zimage():
    if _STATE["zimage"] is None: _STATE["zimage"] = ZImageLocal()
    return _STATE["zimage"]
def _is_cloud(backend: str) -> bool: return str(backend).lower().startswith("cloud")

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
    return stl, glb, f"✅ 3D ready in {elapsed:.1f}s\nmode: {mode}"

def run_image(image, backend, replicate_token, hf_token, mc_resolution, progress=gr.Progress()):
    progress(0.05, desc="warming up…")
    stl, glb, log = _image_to_3d_dispatch(image, backend, replicate_token, hf_token, mc_resolution)
    progress(1.0, desc="done ✨")
    return image, stl, glb, log

def run_prompt(prompt, backend, replicate_token, hf_token, mc_resolution, progress=gr.Progress()):
    if not prompt or not str(prompt).strip(): raise gr.Error("Please type a prompt first.")
    progress(0.02, desc="dreaming up your image…")
    if _is_cloud(backend): image = CloudEngine(replicate_token=replicate_token, hf_token=hf_token).text_to_image(prompt)
    else: image = get_zimage().generate(prompt)
    progress(0.35, desc="turning into 3D…")
    stl, glb, log = _image_to_3d_dispatch(image, backend, replicate_token, hf_token, mc_resolution)
    progress(1.0, desc="done ✨")
    return image, stl, glb, f"🖼️ Image generated.\n" + log

HEADER_HTML = """<div class="amusant-hero"><h1>amusant <span class="amusant-spark">✦</span></h1><p class="amusant-sub">Turn a picture <em>or</em> a prompt into a downloadable 3D model.</p></div>"""
CLOUD_COST_MD = "**Cloud mode is pay-as-you-go.** You need a Replicate token and HF token."
LICENSE_HTML = "<div class='license-card'><h1>License</h1><p>Included.</p></div>"

def _load_css():
    css_path = APP_DIR / "assets" / "style.css"
    if css_path.exists(): return css_path.read_text(encoding="utf-8")
    return ""

theme = gr.themes.Soft(primary_hue=gr.themes.colors.sky, secondary_hue=gr.themes.colors.pink, font=[gr.themes.GoogleFont("Quicksand"), "sans-serif"])

with gr.Blocks(title="amusant ✨", theme=theme, css=_load_css()) as demo:
    update_banner = gr.HTML(check_for_updates())
    gr.HTML(HEADER_HTML)
    with gr.Row():
        with gr.Column(scale=5, elem_classes=["amusant-card"]):
            backend = gr.Radio(choices=["🖥️ Local", "☁️ Cloud GPU"], value="🖥️ Local", label="Where to run?")
            with gr.Accordion("☁️ Cloud settings", open=False):
                replicate_token = gr.Textbox(label="Replicate token", type="password")
                hf_token = gr.Textbox(label="HF token", type="password")
                gr.Markdown(CLOUD_COST_MD)
            with gr.Tabs():
                with gr.Tab("📷 Image → 3D"):
                    image_in = gr.Image(label="Upload picture", type="pil")
                    image_btn = gr.Button("✨ Make it 3D! ✨", variant="primary", size="lg")
                with gr.Tab("💭 Prompt → 3D"):
                    prompt_in = gr.Textbox(label="Describe object", lines=3)
                    prompt_btn = gr.Button("✨ Dream it → 3D! ✨", variant="primary", size="lg")
            with gr.Accordion("⚙️ Settings", open=False):
                mc_resolution = gr.Slider(128, 320, value=256, step=32, label="Mesh detail")
        with gr.Column(scale=5, elem_classes=["amusant-card"]):
            generated_image = gr.Image(label="Generated Image", interactive=False, height=320)
            preview = gr.Model3D(label="3D preview", clear_color=[0.94, 0.98, 1.0, 1.0], height=360)
            with gr.Row():
                stl_file = gr.File(label="💾 STL", type="filepath")
                glb_file = gr.File(label="💾 GLB", type="filepath")
            status = gr.Textbox(label="status", lines=7, interactive=False)

    image_btn.click(fn=run_image, inputs=[image_in, backend, replicate_token, hf_token, mc_resolution], outputs=[generated_image, stl_file, glb_file, status])
    prompt_btn.click(fn=run_prompt, inputs=[prompt_in, backend, replicate_token, hf_token, mc_resolution], outputs=[generated_image, stl_file, glb_file, status])
    with demo.route("License"): gr.HTML(LICENSE_HTML)

if __name__ == "__main__":
    try:
        import webview
        has_webview = True
    except ImportError: has_webview = False

    demo.queue().launch(server_name="127.0.0.1", server_port=7860, inbrowser=not has_webview, prevent_thread_lock=has_webview)
    if has_webview:
        icon_path = str(APP_DIR / "assets" / "logo.ico") if sys.platform == "win32" else str(APP_DIR / "assets" / "logo.png")
        window = webview.create_window("amusant ✨", "http://127.0.0.1:7860", width=1280, height=900)
        webview.start(icon=icon_path)
#'''

REQUIREMENTS_TXT = "gradio>=5.0\ntorch>=2.1\nnumpy\nPillow\ntrimesh\nrembg\nonnxruntime\nPyMCubes\ndiffusers>=0.35\nhuggingface_hub\nreplicate\ngradio_client\nrequests\nomegaconf\npywebview\n"
STYLE_CSS = ".amusant-hero { text-align: center; }"
CREATE_SHORTCUT_BAT = "@echo off\npowershell -NoProfile -Command \"$WshShell = New-Object -ComObject WScript.Shell; $Shortcut = $WshShell.CreateShortcut([Environment]::GetFolderPath('Desktop') + '\\amusant.lnk'); $Shortcut.TargetPath = '%~dp0start.bat'; $Shortcut.WorkingDirectory = '%~dp0'; $Shortcut.IconLocation = '%~dp0assets\\logo.ico,0'; $Shortcut.Save()\"\npause"
ICO_BASE64 = "AAABAAEAAQEAAAEAIAAwAAAAFgAAACgAAAABAAAAAgAAAAEAIAAAAAAABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"

FILES = {
    "amusant/app.py": (APP_PY, 0o644),
    "amusant/requirements.txt": (REQUIREMENTS_TXT, 0o644),
    "amusant/assets/style.css": (STYLE_CSS, 0o644),
    "amusant/assets/logo.png": (base64.b64decode(LOGO_BASE64), 0o644),
    "amusant/assets/logo.ico": (base64.b64decode(ICO_BASE64), 0o644),
    "amusant/start.sh": ("#!/bin/bash\ncd \"$(dirname \"$0\")\"\nif [ ! -d .venv ]; then python3 -m venv .venv; fi\nsource .venv/bin/activate\npip install -r requirements.txt\npython app.py\n", 0o755),
    "amusant/start.bat": ("@echo off\ncd /d \"%~dp0\"\nif not exist .venv (python -m venv .venv)\ncall .venv\\Scripts\\activate.bat\npython -m pip install --upgrade pip\npip install -r requirements.txt\npython app.py\npause\n", 0o644),
    "amusant/create_shortcut.bat": (CREATE_SHORTCUT_BAT, 0o644),
}

def build():
    downloads = Path.home() / "Downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    cwd_zip = Path.cwd() / "amusant.zip"
    with zipfile.ZipFile(cwd_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, (data, mode) in FILES.items():
            zi = zipfile.ZipInfo(name)
            zi.external_attr = (mode & 0xFFFF) << 16
            zi.compress_type = zipfile.ZIP_DEFLATED
            if isinstance(data, str): data = data.encode("utf-8")
            zf.writestr(zi, data)
    print(f"\n✨ amusant.zip is ready ✨\n")

if __name__ == "__main__":
    build()
