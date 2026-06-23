import numpy as np
import gradio as gr
import torch
from onnx_model_load import OnnxModel

onnx_model = OnnxModel("threshold_0.2365_0.008493_fan_normal_id_02.onnx")


def predict(value: str | tuple[int, np.ndarray] | None, sensitivity):
    # process value from the Audio component
    if value is None or isinstance(value, str):
        return "prediction"
    _, value_data = value
    t = torch.from_numpy(value_data)
    res = onnx_model.get_loss(t)
    print(sensitivity)

    threshold = 0.2365 + sensitivity * 0.008493
    return f"Normal data: {res < (threshold)}"


interface = gr.Interface(
    predict,
    [
        gr.Audio(),
        gr.Slider(label="sensitivity", value=1.25, minimum=0.0, maximum=5),
    ],
    gr.Textbox(),
    examples=[
        ["beispiel1.wav"],
        ["beispiel2.wav"],
    ],
)
interface.launch()
