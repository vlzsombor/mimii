import numpy as np
import gradio as gr
import torch
from onnx_model_load import OnnxModel

onnx_model = OnnxModel("threshold_0.2365_0.008493_fan_normal_id_02.onnx")

path = "data/fan/id_02/gradio_files/"


def predict(value: str | tuple[int, np.ndarray] | None, sensitivity):
    # process value from the Audio component
    if value is None or isinstance(value, str):
        return "prediction"
    _, value_data = value
    t = torch.from_numpy(value_data)
    res = onnx_model.get_loss(t)
    print(sensitivity)

    threshold = 0.2365 + sensitivity * 0.008493
    return f"Normal data: {res < (threshold)} loss: {res}"


with gr.Blocks() as demo:
    audio = gr.Audio()
    slider = gr.Slider(label="sensitivity", value=1, minimum=0.0, maximum=5.0)
    out = gr.Textbox()

    gr.Markdown("### Normale")
    gr.Examples(examples=[f"{path}normal/00000000.wav"], inputs=audio)

    gr.Markdown("### Abnormale")

    gr.Examples(examples=[f"{path}abnormal/00000000.wav"], inputs=audio)

    btn = gr.Button("Auswerten")
    btn.click(predict, [audio, slider], out)

demo.launch()
