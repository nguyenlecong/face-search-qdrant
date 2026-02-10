import streamlit as st
from PIL import Image
from qdrant_client import QdrantClient
from face import get_embedding

COLLECTION = "faces"
client = QdrantClient("http://localhost:6333")

st.title("🔍 Face Matching 1-N (Qdrant Demo)")

uploaded = st.file_uploader("Chọn ảnh khuôn mặt", type=["jpg", "png"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Query image", width=250)

    img.save("query.jpg")
    query_emb = get_embedding("query.jpg")

    if query_emb is None:
        st.error("❌ Không phát hiện khuôn mặt")
    else:
        results = client.query_points(
            collection_name=COLLECTION,
            query=query_emb.tolist(),
            limit=5
        )

        st.subheader("Top-5 ảnh giống nhất")
        cols = st.columns(5)

        results = results.points
        for col, r in zip(cols, results):
            img_path = r.payload["img_path"]
            score = round(r.score, 3)
            col.image(img_path, caption=f"Score: {score}", width="stretch")
