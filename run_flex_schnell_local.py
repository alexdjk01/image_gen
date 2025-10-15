import torch
from diffusers import FluxPipeline

# Load from your local folder prepared above
pipe = FluxPipeline.from_pretrained("models/flux_schnell",
                                    torch_dtype=torch.float16,
                                    use_safetensors=True)

pipe.enable_model_cpu_offload()

prompt = "a a diagram that contains one main entity called Boss and it is linked" \
    " to other three employees: Andrei, Cosmin, Mihnea. The text on the diagram should be readble" \
    " and gramatically correct. Keep it simple. Respect the prompt."
image = pipe(
    prompt,
    width=768,
    height=768,
    guidance_scale=0.0,
    num_inference_steps=4,
    max_sequence_length=256,
    generator=torch.Generator("cpu").manual_seed(0)
).images[0]

image.save("flux_local_1024x1024.png")
print("Saved: flux_local_1024x1024.png")
