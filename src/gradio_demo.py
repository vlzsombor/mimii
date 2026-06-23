import numpy as np
import gradio as gr
import torch
import onnx
import onnxruntime as ort
from dataset import DataTransform


ort_sess = ort.InferenceSession("image_classifier_model.onnx")
data_transform = DataTransform()


def predict(value: str | tuple[int, np.ndarray] | None):
    # process value from the Audio component
    if value is None or isinstance(value, str):
        return "prediction"
    sample_rate, value2 = value
    t = torch.from_numpy(value2)
    input = data_transform.transofrm(t).unsqueeze(0).detach().numpy()
    input_name = ort_sess.get_inputs()[0].name
    output_name = ort_sess.get_outputs()[0].name
    ort_outputs = ort_sess.run([output_name], {input_name: input})
    loss = np.mean((input - ort_outputs) ** 2)  # MSE
    print(loss)
    return "prediction"


interface = gr.Interface(predict, gr.Audio(), gr.Textbox())
interface.launch()
