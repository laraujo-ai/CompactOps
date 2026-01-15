import onnx
from typing import List
from onnxruntime.quantization import quantize_static, QuantFormat, QuantType, CalibrationDataReader
import cv2
import numpy as np
import glob

def load_data(images_folder:str, preprocessing_func) -> List[np.ndarray]:
    image_paths = glob.glob(images_folder)
    output = []
    for image_path in image_paths:
        img = cv2.imread(image_path)
        preprocessed_img = preprocessing_func(img)
        output.append(preprocessed_img) 

    return output

class CalibrationReader(CalibrationDataReader):
    def __init__(self, image_folder, preprocessing_func):
        self.image_folder = image_folder
        self.enum_data = None

        self.data_list = load_data(image_folder, preprocessing_func) 
        self.enum_data = iter(self.data_list)

    def get_next(self):
        return next(self.enum_data, None)
