import os
import numpy as np
from openai import OpenAI

api_key = os.environ.get("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("OPENAI_API_KEY not set")
client = OpenAI(api_key=api_key)

EMB_MODEL = "text-embedding-3-small"

anchors = {
    1: "I would definitely not buy this product.",
    2: "I am unlikely to buy this product.",
    3: "I am unsure whether I would buy this product.",
    4: "I would likely buy this product.",
    5: "I would definitely buy this product."
}

def embed(text: str):
    e = client.embeddings.create(model=EMB_MODEL, input=text)
    return np.array(e.data[0].embedding, dtype=np.float32)

def ssr_score(response_text: str, anchors_dict: dict[int, str]) -> dict[int, float]:
    v_resp = embed(response_text)
    sim = {}
    for k, a in anchors_dict.items():
        v_a = embed(a)
        num = float(np.dot(v_resp, v_a))
        den = float(np.linalg.norm(v_resp) * np.linalg.norm(v_a))
        sim[k] = num / den
    min_sim = min(sim.values())
    adj = {k: max(s - min_sim, 0.0) for k, s in sim.items()}
    s = sum(adj.values())
    if s == 0:
        return {k: 1/len(adj) for k in adj}
    return {k: v / s for k, v in adj.items()}

if __name__ == "__main__":
    response = "I'm somewhat interested. If the price is reasonable and reviews are good, I might try it."
    pmf = ssr_score(response, anchors)
    expected = sum(k * p for k, p in pmf.items())
    print("PMF (Likert 1..5):", pmf)
    print("Expected Likert:", round(expected, 3))



