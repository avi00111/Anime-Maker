import gradio as gr
import numpy as np
import random
import torch
import spaces

from PIL import Image
from diffusers import FlowMatchEulerDiscreteScheduler
from optimization import optimize_pipeline_
from qwenimage.pipeline_qwenimage_edit_plus import QwenImageEditPlusPipeline
from qwenimage.transformer_qwenimage import QwenImageTransformer2DModel
from qwenimage.qwen_fa3_processor import QwenDoubleStreamAttnProcessorFA3

import os

# ---------------------------
# Load Model
# ---------------------------
dtype = torch.bfloat16
device = "cuda" if torch.cuda.is_available() else "cpu"

pipe = QwenImageEditPlusPipeline.from_pretrained(
    "Qwen/Qwen-Image-Edit-2509",
    transformer=QwenImageTransformer2DModel.from_pretrained(
        "linoyts/Qwen-Image-Edit-Rapid-AIO",
        subfolder='transformer',
        torch_dtype=dtype,
        device_map='cuda'),
    torch_dtype=dtype
).to(device)

# Load base anime LoRA as default
pipe.load_lora_weights(
    "autoweeb/Qwen-Image-Edit-2509-Photo-to-Anime",
    weight_name="Qwen-Image-Edit-2509-Photo-to-Anime_000001000.safetensors",
    adapter_name="anime"
)

pipe.set_adapters(["anime"], adapter_weights=[1.0])
pipe.fuse_lora(adapter_names=["anime"], lora_scale=1.0)
pipe.unload_lora_weights()

pipe.transformer.__class__ = QwenImageTransformer2DModel
pipe.transformer.set_attn_processor(QwenDoubleStreamAttnProcessorFA3())

optimize_pipeline_(pipe,
                   image=[Image.new("RGB",(1024,1024)),
                          Image.new("RGB",(1024,1024))],
                   prompt="prompt")

MAX_SEED = np.iinfo(np.int32).max


# ---------------------------
# Style presets
# ---------------------------
STYLE_PROMPTS = {
    "anime": "convert this photo into anime style, clean lines, colorful",
    "soft_anime": "soft anime pastel illustration, gentle colors, smooth shading",
    "ghibli": "Ghibli style illustration, warm tones, soft watercolor look",
    "cartoon": "cartoon style, bold lines, simplified shapes",
    "comic": "comic book illustration, strong outlines, dramatic shading"
}


# ---------------------------
# MAIN FUNCTION (UI + API)
# ---------------------------
@spaces.GPU
def convert_to_anime(
    image,
    style,
    seed,
    randomize_seed,
    true_guidance_scale,
    num_inference_steps,
    height,
    width,
    progress=gr.Progress(track_tqdm=True)
):

    if randomize_seed:
        seed = random.randint(0, MAX_SEED)
    generator = torch.Generator(device=device).manual_seed(seed)

    if image is None:
        raise gr.Error("Upload an image.")

    if isinstance(image, Image.Image):
        pil_img = image.convert("RGB")
    else:
        pil_img = Image.open(image.name).convert("RGB")

    # Choose style prompt
    prompt = STYLE_PROMPTS.get(style, STYLE_PROMPTS["anime"])

    result = pipe(
        image=[pil_img],
        prompt=prompt,
        height=height,
        width=width,
        num_inference_steps=num_inference_steps,
        generator=generator,
        true_cfg_scale=true_guidance_scale,
        num_images_per_prompt=1,
    ).images[0]

    return result, seed


# ---------------------------
# UI
# ---------------------------
with gr.Blocks() as demo:

    gr.Markdown("# 🎨 Photo → Anime — Multi Style")

    with gr.Row():

        with gr.Column(scale=1):
            image = gr.Image(label="Upload Image")

            style = gr.Dropdown(
                label="Style",
                value="anime",
                choices=["anime","soft_anime","ghibli","cartoon","comic"]
            )

            seed = gr.Slider(0, MAX_SEED, value=0, label="Seed")
            randomize_seed = gr.Checkbox(value=True, label="Randomize seed")
            true_guidance_scale = gr.Slider(1.0,10.0,1.0,label="Guidance")
            num_inference_steps = gr.Slider(1,40,4,label="Steps")
            height = gr.Slider(256,2048,1024,step=8,label="Height")
            width = gr.Slider(256,2048,1024,step=8,label="Width")

            convert_btn = gr.Button("Generate", variant="primary")

        with gr.Column(scale=1):
            result = gr.Image(label="Output", interactive=False)
            seed_out = gr.Number(label="Final Seed", interactive=False)

    convert_btn.click(
        fn=convert_to_anime,
        inputs=[image, style, seed, randomize_seed, true_guidance_scale,
                num_inference_steps, height, width],
        outputs=[result, seed_out]
    )

demo.launch()
