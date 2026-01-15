import onnx
from onnx import shape_inference
from onnxruntime.quantization import CalibrationDataReader
import glob, os, cv2, numpy as np
from loguru import logger

def get_runtime_input_name(model_path: str) -> str:
    m = onnx.load(model_path)
    try:
        m = shape_inference.infer_shapes(m)
    except Exception:
        pass
    initializer_names = {init.name for init in m.graph.initializer}
    inputs = [vi for vi in m.graph.input if vi.name not in initializer_names]
    if not inputs:
        raise ValueError("No runtime inputs found in the model")
    return inputs[0].name

class CalibrationReader(CalibrationDataReader):
    def __init__(self, image_folder, preprocessing_func, input_model_path: str):
        self.image_folder = image_folder
        self.preprocessing_func = preprocessing_func
        self.input_name = get_runtime_input_name(input_model_path)

        extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        self.image_paths = []
        for ext in extensions:
            self.image_paths.extend(glob.glob(os.path.join(image_folder, ext)))

        if not self.image_paths:
            raise ValueError(f"No images found in {image_folder}")

        self.enum_data = iter(self.image_paths)

    def get_next(self):
        image_path = next(self.enum_data, None)
        if image_path is None:
            return None

        try:
            img = cv2.imread(image_path)
            if img is None:
                logger.warning(f"Skipping corrupt image: {image_path}")
                return self.get_next()

            preprocessed_img = self.preprocessing_func(img)

            if preprocessed_img.dtype != np.float32:
                preprocessed_img = preprocessed_img.astype(np.float32)

            if preprocessed_img.ndim == 3:
                preprocessed_img = np.expand_dims(preprocessed_img, axis=0)

            return {self.input_name: preprocessed_img}

        except Exception as e:
            logger.error(f"Error processing {image_path}: {e}")
            return self.get_next()
