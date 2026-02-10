import os
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from face import get_embedding

COLLECTION = "faces"
DATASET_DIR = "dataset"

client = QdrantClient("http://localhost:6333")

if client.collection_exists(COLLECTION):
    client.delete_collection(COLLECTION)

client.create_collection(
    collection_name=COLLECTION,
    vectors_config=VectorParams(
        size=512,
        distance=Distance.COSINE
    )
)

points = []
idx = 0

for person_id in os.listdir(DATASET_DIR):
    person_dir = os.path.join(DATASET_DIR, person_id)
    for img_name in os.listdir(person_dir):
        if img_name.endswith('txt'):
            continue
        img_path = os.path.join(person_dir, img_name)
        emb = get_embedding(img_path)
        if emb is None:
            continue

        points.append(
            PointStruct(
                id=idx,
                vector=emb.tolist(),
                payload={
                    "person_id": person_id,
                    "img_path": img_path
                }
            )
        )
        idx += 1

client.upsert(collection_name=COLLECTION, points=points)
print("✅ Index xong dữ liệu face")
