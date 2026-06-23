import onnx
import onnxruntime as ort
from dataset import DataTransform, MIMIIDataset
import numpy as np
from model import SpectrogramAutoencoder

class OnnxModel:
    def __init__(self, path) -> None:
        self.ort_sess = ort.InferenceSession(path)
        self.data_transform = DataTransform()
        pass

    def get_loss(self, input):
        input = self.data_transform.transforms(input).unsqueeze(0).detach().numpy()
        input_name = self.ort_sess.get_inputs()[0].name
        output_name = self.ort_sess.get_outputs()[0].name
        ort_outputs = self.ort_sess.run([output_name], {input_name: input})
        loss = np.mean((input - ort_outputs) ** 2)  # MSE
        return loss
