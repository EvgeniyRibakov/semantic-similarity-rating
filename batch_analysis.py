"""
Батч-анализ: оценка нескольких продуктов из файла
Для быстрой демонстрации на звонке

Запуск: .venv\Scripts\python.exe batch_analysis.py products.json
"""

import os
import sys
import json
from typing import List, Dict
from datetime import datetime
import numpy as np
from openai import OpenAI

# ============= НАСТРОЙКИ =============
api_key = os.environ.get("OPENAI_API_KEY")
if not api_key:
    print("⚠️  Установите OPENAI_API_KEY")
    exit(1)

client = OpenAI(api_key=api_key)
EMB_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"

ANCHORS_RU = {
    1: "Я точно не буду покупать этот продукт.",
    2: "Я вряд ли куплю этот продукт.",
    3: "Я не уверен, буду ли покупать этот продукт.",
    4: "Я скорее всего куплю этот продукт.",
    5: "Я определенно куплю этот продукт."
}

# Базовые персоны
PERSONAS = [
    {"age": 25, "gender": "female", "income": "средний", "city": "Москва"},
    {"age": 35, "gender": "male", "income": "высокий", "city": "Санкт-Петербург"},
    {"age": 45, "gender": "female", "income": "средний", "city": "Екатеринбург"},
    {"age": 28, "gender": "male", "income": "низкий", "city": "Казань"},
    {"age": 55, "gender": "female", "income": "высокий", "city": "Новосибирск"},
    {"age": 32, "gender": "male", "income": "средний", "city": "Ростов-на-Дону"},
    {"age": 41, "gender": "female", "income": "низкий", "city": "Нижний Новгород"},
    {"age": 29, "gender": "male", "income": "высокий", "city": "Краснодар"},
]

# ============= ФУНКЦИИ =============

def embed(text: str) -> np.ndarray:
    e = client.embeddings.create(model=EMB_MODEL, input=text)
    return np.array(e.data[0].embedding, dtype=np.float32)

def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    num = float(np.dot(v1, v2))
    den = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    return num / den if den > 0 else 0.0

def ssr_score(response_text: str, anchors_dict: dict) -> dict:
    v_resp = embed(response_text)
    similarities = {}
    
    for rating, anchor_text in anchors_dict.items():
        v_anchor = embed(anchor_text)
        similarities[rating] = cosine_similarity(v_resp, v_anchor)
    
    min_sim = min(similarities.values())
    adjusted = {k: max(s - min_sim, 0.0) for k, s in similarities.items()}
    total = sum(adjusted.values())
    
    if total == 0:
        return {k: 1.0 / len(adjusted) for k in adjusted}
    
    return {k: v / total for k, v in adjusted.items()}

def generate_response(product_desc: str, persona: dict) -> str:
    prompt = f"""Ты — потенциальный покупатель: {persona['gender']}, {persona['age']} лет, доход {persona['income']}, город {persona['city']}.

Продукт: {product_desc}

Насколько вероятно, что ты купишь этот продукт? Ответь естественно, 1-2 предложения."""
    
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.8,
        max_tokens=150
    )
    
    return response.choices[0].message.content.strip()

def analyze_product(product: Dict, n_personas: int = 5) -> Dict:
    """Анализ одного продукта"""
    name = product.get("name", "Без названия")
    desc = product.get("description", "")
    
    print(f"\n📦 {name}")
    print(f"   Генерация {n_personas} оценок...")
    
    ratings = []
    responses = []
    
    for i in range(n_personas):
        persona = PERSONAS[i % len(PERSONAS)]
        response_text = generate_response(desc, persona)
        pmf = ssr_score(response_text, ANCHORS_RU)
        expected = sum(r * p for r, p in pmf.items())
        
        ratings.append(expected)
        responses.append({
            "persona": f"{persona['gender']}, {persona['age']} лет",
            "response": response_text,
            "rating": round(expected, 2)
        })
    
    avg_rating = float(np.mean(ratings))
    std_rating = float(np.std(ratings))
    
    print(f"   ✅ Средняя оценка: {avg_rating:.2f}/5.0 (σ={std_rating:.2f})")
    
    return {
        "name": name,
        "description": desc,
        "average_rating": round(avg_rating, 2),
        "std_rating": round(std_rating, 2),
        "n_responses": n_personas,
        "responses": responses
    }

def batch_analyze(products: List[Dict], n_personas: int = 5) -> Dict:
    """Батч-анализ списка продуктов"""
    print(f"\n{'='*70}")
    print(f"🔬 БАТЧ-АНАЛИЗ: {len(products)} продуктов")
    print(f"{'='*70}")
    
    results = []
    
    for i, product in enumerate(products, 1):
        print(f"\n[{i}/{len(products)}]", end=" ")
        result = analyze_product(product, n_personas)
        results.append(result)
    
    # Ранжирование
    results_sorted = sorted(results, key=lambda x: x['average_rating'], reverse=True)
    
    print(f"\n\n{'='*70}")
    print("🏆 РЕЙТИНГ ПРОДУКТОВ:")
    print(f"{'='*70}")
    
    for i, r in enumerate(results_sorted, 1):
        print(f"{i}. {r['name']:<40} {r['average_rating']:.2f}/5.0")
    
    # Сохранение результатов
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"batch_results_{timestamp}.json"
    
    output = {
        "timestamp": timestamp,
        "n_products": len(products),
        "n_personas_per_product": n_personas,
        "results": results_sorted
    }
    
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    
    print(f"\n💾 Результаты сохранены в {output_file}\n")
    
    return output

# ============= MAIN =============

def main():
    print("""
╔═══════════════════════════════════════════════════════════════════╗
║                    БАТЧ-АНАЛИЗ ПРОДУКТОВ                          ║
╚═══════════════════════════════════════════════════════════════════╝
""")
    
    if len(sys.argv) < 2:
        print("Использование: python batch_analysis.py <products.json>")
        print("\nФормат products.json:")
        print("""[
  {
    "name": "Название продукта",
    "description": "Описание продукта с ценой"
  },
  ...
]""")
        
        # Создать пример файла
        example = [
            {"name": "Продукт A", "description": "Описание продукта A, цена 1000 руб"},
            {"name": "Продукт B", "description": "Описание продукта B, цена 2000 руб"}
        ]
        
        with open("products_example.json", "w", encoding="utf-8") as f:
            json.dump(example, f, ensure_ascii=False, indent=2)
        
        print("\n📝 Создан пример: products_example.json")
        print("Отредактируйте его и запустите: python batch_analysis.py products_example.json\n")
        return
    
    input_file = sys.argv[1]
    
    if not os.path.exists(input_file):
        print(f"❌ Файл не найден: {input_file}")
        return
    
    with open(input_file, "r", encoding="utf-8") as f:
        products = json.load(f)
    
    if not isinstance(products, list):
        print("❌ Ошибка: файл должен содержать массив продуктов")
        return
    
    n_personas = 5
    if len(sys.argv) > 2:
        try:
            n_personas = int(sys.argv[2])
        except ValueError:
            pass
    
    batch_analyze(products, n_personas)

if __name__ == "__main__":
    main()

