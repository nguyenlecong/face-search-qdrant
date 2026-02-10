import cv2
import numpy as np
from insightface.app import FaceAnalysis

app = FaceAnalysis(name="buffalo_l", providers=['CUDAExecutionProvider'])
app.prepare(ctx_id=0, det_thresh=0.5, det_size=(512, 512))

def get_embedding(img_path):
    img = cv2.imread(img_path)
    faces = app.get(img)

    if len(faces) == 0:
        return None
    
    emb = faces[0].embedding
    return emb / np.linalg.norm(emb)

