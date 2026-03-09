import gradio as gr
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
import torch

processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

def ocr_image(image):
    if image is None:
        return "Please upload an image."

    image = image.convert("RGB")
    pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(device)

    generated_ids = model.generate(pixel_values)
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

    return text

css = """
footer {display:none !important;}
a[href*="gradio"] {display:none !important;}
"""

with gr.Blocks() as demo:
    gr.Markdown("# Handwritten OCR")
    gr.Markdown("Upload an image with handwritten text.")

    with gr.Row():
        image_input = gr.Image(type="pil")
        text_output = gr.Textbox(label="Recognized Text")

    btn = gr.Button("Run OCR")

    btn.click(ocr_image, inputs=image_input, outputs=text_output)

demo.launch(show_api=False)
