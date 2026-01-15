import numpy as np
import cv2
from typing import Tuple

def preprocessing(ori_frame: np.ndarray) -> Tuple[np.ndarray, float]:
    input_shape = (1024,1024)
    target_h, target_w = input_shape

    padded_img = np.ones((target_h, target_w, 3), dtype=np.uint8) * 114
    r = min(target_h / ori_frame.shape[0], target_w / ori_frame.shape[1])
    
    new_unpad = (int(ori_frame.shape[1] * r), int(ori_frame.shape[0] * r))
    if new_unpad != (ori_frame.shape[1], ori_frame.shape[0]):
            resized_img = cv2.resize(ori_frame, new_unpad, interpolation=cv2.INTER_LINEAR).astype(np.uint8)
    else:
            resized_img = ori_frame

    padded_img[: new_unpad[1], : new_unpad[0]] = resized_img
    padded_img = padded_img.transpose((2, 0, 1))
    padded_img = np.ascontiguousarray(padded_img, dtype=np.float32)
    
    return padded_img
