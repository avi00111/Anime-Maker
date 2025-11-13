# PyTorch 2.8 (temporary HF Spaces hack)
import os
os.system('pip install --upgrade --pre --extra-index-url https://download.pytorch.org/whl/nightly/cu126 "torch<2.9" spaces')

import base64
import io
import random
import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI
from fastapi.responses import JSONResponse, HTMLResponse
import spaces
import requests

from diffusers import FlowMatchEulerDiscreteScheduler
from optimization import optimize_pipeline_
from qwenimage.pipeline_qwenimage_edit_plus import QwenImageEditPlusPipeline
from qwenimage.transformer_qwenimage import QwenImageTransformer2DModel
from qwenimage.qwen_fa3_processor import QwenDoubleStreamAttnProcessorFA3

from pydantic import BaseModel
import uvicorn

# ---------------------------------------------------
# App Setup
# ---------------------------------------------------
app = FastAPI()

MAX_SEED = np.iinfo(np.int32).max
dtype = torch.bfloat16
device = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------
# Load Model + LoRA (same as HF Space)
# ---------------------------------------------------
pipe = QwenImageEditPlusPipeline.from_pretrained(
    "Qwen/Qwen-Image-Edit-2509",
    transformer=QwenImageTransformer2DModel.from_pretrained(
        "linoyts/Qwen-Image-Edit-Rapid-AIO",
        subfolder="transformer",
        torch_dtype=dtype,
        device_map="cuda"
    ),
    torch_dtype=dtype
).to(device)

pipe.load_lora_weights(
    "autoweeb/Qwen-Image-Edit-2509-Photo-to-Anime",
    weight_name="Qwen-Image-Edit-2509-Photo-to-Anime_000001000.safetensors",
    adapter_name="anime"
)

pipe.set_adapters(["anime"], adapter_weights=[1.])
pipe.fuse_lora(adapter_names=["anime"], lora_scale=1.0)
pipe.unload_lora_weights()

pipe.transformer.__class__ = QwenImageTransformer2DModel
pipe.transformer.set_attn_processor(QwenDoubleStreamAttnProcessorFA3())

optimize_pipeline_(
    pipe,
    image=[Image.new("RGB", (1024, 1024)), Image.new("RGB", (1024, 1024))],
    prompt="prompt"
)


# ---------------------------------------------------
# UTIL: Resize image to correct dims
# ---------------------------------------------------
def auto_resize(im: Image.Image):
    w, h = im.size

    if w > h:
        new_w = 1024
        new_h = int(h * (1024 / w))
    else:
        new_h = 1024
        new_w = int(w * (1024 / h))

    new_w = (new_w // 8) * 8
    new_h = (new_h // 8) * 8

    return im.resize((new_w, new_h), Image.LANCZOS), new_w, new_h


# ---------------------------------------------------
# API Request Model
# ---------------------------------------------------
class AnimeRequest(BaseModel):
    image_base64: str
    seed: int = 0
    randomize_seed: bool = True
    guidance_scale: float = 1.0
    steps: int = 4


# ---------------------------------------------------
# GPU Worker
# ---------------------------------------------------
@spaces.GPU
def generate_anime(im, params):
    prompt = "Convert this photo to anime style"

    seed = params["seed"]
    if params["randomize_seed"]:
        seed = random.randint(0, MAX_SEED)

    generator = torch.Generator(device=device).manual_seed(seed)

    result = pipe(
        image=[im],
        prompt=prompt,
        height=None,
        width=None,
        num_inference_steps=params["steps"],
        generator=generator,
        true_cfg_scale=params["guidance_scale"],
        num_images_per_prompt=1,
    ).images[0]

    return result, seed


# ---------------------------------------------------
# POST API: /photo_to_anime
# ---------------------------------------------------
@app.post("/photo_to_anime")
async def photo_to_anime(payload: AnimeRequest):
    try:
        raw = base64.b64decode(payload.image_base64)
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except:
        return {"error": "Invalid base64 image"}

    # Resize
    img, _, _ = auto_resize(img)

    # Run model
    out, seed = generate_anime(img, payload.model_dump())

    buf = io.BytesIO()
    out.save(buf, "PNG")
    encoded = base64.b64encode(buf.getvalue()).decode()

    return {"image_base64": encoded, "seed": seed}


# ---------------------------------------------------
# SIMPLE UI to Test API
# ---------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def ui():
    return """
    <html>
    <head>
        <title>Photo ➜ Anime</title>
        <style>
            body { font-family: Arial; padding: 25px; background: #f5f5f5; }
            .box { background: white; padding: 20px; border-radius: 12px; max-width: 600px; margin:auto; }
            input, textarea, button { width:100%; padding:12px; margin-top:10px; }
            button { background:#0077ee; color:white; border:none; border-radius:8px; }
            img { max-width:100%; margin-top:20px; border-radius:10px; }
        </style>
    </head>
    <body>
        <div class="box">
            <h2>Photo → Anime Generator</h2>

            <input type="file" id="imgInput" accept="image/*">

            <button onclick="runAnime()">Convert to Anime</button>

            <img id="output" />

        </div>

        <script>
            function toBase64(file){
                return new Promise((resolve)=>{
                    let r = new FileReader();
                    r.onload = ()=>resolve(r.result.split(',')[1]);
                    r.readAsDataURL(file);
                });
            }

            async function runAnime(){
                const file = document.getElementById("imgInput").files[0];
                if(!file){ alert("Upload an image first"); return }

                const b64 = await toBase64(file);

                const res = await fetch("/photo_to_anime", {
                    method:"POST",
                    headers:{ "Content-Type":"application/json" },
                    body:JSON.stringify({
                        image_base64:b64
                    })
                });

                const data = await res.json();
                document.getElementById("output").src = "data:image/png;base64," + data.image_base64;
            }
        </script>

    </body>
    </html>
    """


# ---------------------------------------------------
# Local Run
# ---------------------------------------------------
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
