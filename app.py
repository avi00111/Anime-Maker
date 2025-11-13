# app.py — Gradio Photo → Anime (Qwen Image Edit + LoRA)
# Drop this into your Hugging Face Space. It exposes a UI and a REST API automatically.

import os
os.system('pip install --upgrade --pre --extra-index-url https://download.pytorch.org/whl/nightly/cu126 "torch<2.9" spaces')

import random
import numpy as np
import torch
from PIL import Image
import gradio as gr
import spaces

from optimization import optimize_pipeline_
from qwenimage.pipeline_qwenimage_edit_plus import QwenImageEditPlusPipeline
from qwenimage.transformer_qwenimage import QwenImageTransformer2DModel
from qwenimage.qwen_fa3_processor import QwenDoubleStreamAttnProcessorFA3

# ---- Config ----
MAX_SEED = np.iinfo(np.int32).max
dtype = torch.bfloat16
device = "cuda" if torch.cuda.is_available() else "cpu"

# ---- Model load ----
# This follows the same pattern as the original Space: base pipeline + transformer + LoRA adapter
pipe = QwenImageEditPlusPipeline.from_pretrained(
    "Qwen/Qwen-Image-Edit-2509",
    transformer=QwenImageTransformer2DModel.from_pretrained(
        "linoyts/Qwen-Image-Edit-Rapid-AIO",
        subfolder="transformer",
        torch_dtype=dtype,
        device_map="cuda" if device == "cuda" else None
    ),
    torch_dtype=dtype
).to(device)

# Load LoRA adapter for Photo → Anime (this must match the repo + weight name present on HF)
pipe.load_lora_weights(
    "autoweeb/Qwen-Image-Edit-2509-Photo-to-Anime",
    weight_name="Qwen-Image-Edit-2509-Photo-to-Anime_000001000.safetensors",
    adapter_name="anime"
)

pipe.set_adapters(["anime"], adapter_weights=[1.0])
# Fuse weights for faster inference, then unload to reduce memory pressure if needed
pipe.fuse_lora(adapter_names=["anime"], lora_scale=1.0)
pipe.unload_lora_weights()

# Ensure transformer class and attention processor are set
pipe.transformer.__class__ = QwenImageTransformer2DModel
pipe.transformer.set_attn_processor(QwenDoubleStreamAttnProcessorFA3())

# Warmup / optimize the pipeline (keeps runtime snappy in Spaces)
optimize_pipeline_(pipe, image=[Image.new("RGB", (1024, 1024)), Image.new("RGB", (1024, 1024))], prompt="prompt")

# ---- Utilities ----
def auto_resize_for_model(im: Image.Image, target=1024):
    """Resize preserving aspect ratio but ensuring multiples of 8."""
    w, h = im.size
    if w >= h:
        new_w = target
        new_h = int(h * (target / w))
    else:
        new_h = target
        new_w = int(w * (target / h))

    # force multiples of 8
    new_w = max(64, (new_w // 8) * 8)
    new_h = max(64, (new_h // 8) * 8)
    return im.resize((new_w, new_h), Image.LANCZOS), new_w, new_h

# ---- Inference function ----
@spaces.GPU
def convert_to_anime(
    image: Image.Image,
    seed: int,
    randomize_seed: bool,
    true_guidance_scale: float,
    num_inference_steps: int,
    height: int,
    width: int,
    progress=gr.Progress(track_tqdm=True)
):
    """
    Main conversion function.
    - image: PIL image or file object
    - seed / randomize_seed: seed handling
    - true_guidance_scale: guidance / cfg scale for this pipeline (name kept from original)
    - num_inference_steps: inference steps
    - height / width: target dims (if zero or None, we auto-resize preserving ratio)
    Returns: (PIL image result, used_seed)
    """

    prompt = "Convert this photo to anime style"

    # Seed logic
    if randomize_seed:
        seed = random.randint(0, MAX_SEED)
    generator = torch.Generator(device=device).manual_seed(seed)

    # Prepare input image(s)
    pil_images = []
    if image is not None:
        if isinstance(image, Image.Image):
            pil = image.convert("RGB")
        elif hasattr(image, "name"):
            pil = Image.open(image.name).convert("RGB")
        else:
            raise gr.Error("Unsupported image input type.")
        # Resize if requested values are zero (auto) or to given dims
        if (height is None or height == 0) or (width is None or width == 0):
            pil, new_w, new_h = auto_resize_for_model(pil, target=1024)
        else:
            # ensure multiples of 8
            new_w = (width // 8) * 8
            new_h = (height // 8) * 8
            pil = pil.resize((new_w, new_h), Image.LANCZOS)
        pil_images.append(pil)

    if len(pil_images) == 0:
        raise gr.Error("Please upload an image first.")

    # Run pipeline (mirror original HF Space args)
    result = pipe(
        image=pil_images,
        prompt=prompt,
        height=None,  # None lets the pipeline use provided image size
        width=None,
        num_inference_steps=num_inference_steps,
        generator=generator,
        true_cfg_scale=true_guidance_scale,
        num_images_per_prompt=1,
    ).images[0]

    return result, seed

# ---- Gradio UI ----
css = '''
#col-container { max-width: 900px; margin: 0 auto; padding: 2rem; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
#title { text-align: center; font-size: 2.4rem; font-weight: 600; margin-bottom: 0.25rem; }
#description { text-align: center; color: #6e6e73; margin-bottom: 1.25rem; }
.image-container { border-radius: 12px; overflow: hidden; }
#convert-btn { background: linear-gradient(180deg, #0071e3 0%, #0077ed 100%); border: none; border-radius: 12px; color: white; font-size: 1.05rem; padding: 0.7rem 1.25rem; }
'''

def update_dimensions_on_upload(image):
    if image is None:
        return 1024, 1024
    original_width, original_height = image.size
    if original_width > original_height:
        new_width = 1024
        aspect_ratio = original_height / original_width
        new_height = int(new_width * aspect_ratio)
    else:
        new_height = 1024
        aspect_ratio = original_width / original_height
        new_width = int(new_height * aspect_ratio)
    # ensure multiples of 8
    new_width = max(64, (new_width // 8) * 8)
    new_height = max(64, (new_height // 8) * 8)
    return new_width, new_height

with gr.Blocks(css=css, title="Photo to Anime (Qwen)") as demo:
    with gr.Column(elem_id="col-container"):
        gr.Markdown("# 🎨 Photo to Anime")
        gr.Markdown("Transform photos into anime-style images using QwenImageEdit + Photo-to-Anime LoRA (API-ready).", elem_id="description")

        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(label="Upload Photo", type="pil", elem_classes="image-container")
                with gr.Accordion("⚙️ Advanced Settings", open=False):
                    seed = gr.Slider(label="Seed", minimum=0, maximum=MAX_SEED, step=1, value=0)
                    randomize_seed = gr.Checkbox(label="Randomize Seed", value=True)
                    true_guidance_scale = gr.Slider(label="Guidance Scale", minimum=0.5, maximum=4.0, step=0.1, value=1.0)
                    num_inference_steps = gr.Slider(label="Inference Steps", minimum=1, maximum=40, step=1, value=4)
                    height = gr.Slider(label="Height (px)", minimum=256, maximum=2048, step=8, value=1024, visible=False)
                    width = gr.Slider(label="Width (px)", minimum=256, maximum=2048, step=8, value=1024, visible=False)
                convert_btn = gr.Button("Convert to Anime", variant="primary", elem_id="convert-btn", size="lg")
            with gr.Column(scale=1):
                result = gr.Image(label="Anime Result", interactive=False, elem_classes="image-container")

    inputs = [image, seed, randomize_seed, true_guidance_scale, num_inference_steps, height, width]
    outputs = [result, seed]

    convert_btn.click(fn=convert_to_anime, inputs=inputs, outputs=outputs)
    image.upload(fn=update_dimensions_on_upload, inputs=[image], outputs=[width, height])

# Expose Gradio app (this also creates the /run/predict API automatically)
if __name__ == "__main__":
    demo.launch()
