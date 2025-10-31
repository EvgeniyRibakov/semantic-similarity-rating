"""
Интерактивная демонстрация SSR для заказчика
Запуск: .venv\Scripts\python.exe demo_interactive.py
"""

import os
import json
from datetime import datetime
from openai import OpenAI
import numpy as np

# ============= НАСТРОЙКИ =============
api_key = os.environ.get("OPENAI_API_KEY")
if not api_key:
    print("⚠️  ОШИБКА: Не установлена переменная OPENAI_API_KEY")
    print("Установите: set OPENAI_API_KEY=your-key-here")
    exit(1)

client = OpenAI(api_key=api_key)
EMB_MODEL = "text-embedding-3-small"
LLM_MODEL = "gpt-4o-mini"  # Быстрая и дешевая модель

# ============= ЯКОРНЫЕ ФРАЗЫ =============
ANCHORS_RU = {
    1: "Я точно не буду покупать этот продукт.",
    2: "Я вряд ли куплю этот продукт.",
    3: "Я не уверен, буду ли покупать этот продукт.",
    4: "Я скорее всего куплю этот продукт.",
    5: "Я определенно куплю этот продукт."
}

ANCHORS_EN = {
    1: "I would definitely not buy this product.",
    2: "I am unlikely to buy this product.",
    3: "I am unsure whether I would buy this product.",
    4: "I would likely buy this product.",
    5: "I would definitely buy this product."
}

# ============= ГОТОВЫЕ ТЕСТОВЫЕ ПРОДУКТЫ =============
TEST_PRODUCTS = {
    "smartphone": {
        "name": "Смартфон премиум-класса",
        "description": "Новый смартфон с камерой 108MP, 5G, батарея 5000mAh, цена 89 990 руб."
    },
    "coffee_subscription": {
        "name": "Подписка на кофе",
        "description": "Ежемесячная доставка свежеобжаренного кофе из разных стран, 4 пачки по 250г, 2 500 руб/мес"
    },
    "fitness_app": {
        "name": "Фитнес-приложение",
        "description": "Персональные тренировки с AI-тренером, планы питания, трекинг прогресса. 990 руб/мес"
    },
    "eco_bag": {
        "name": "Эко-сумка многоразовая",
        "description": "Складная сумка из переработанного пластика, выдерживает 20 кг, дизайнерский принт. 1 200 руб"
    }
}

# ============= ДЕМОГРАФИЧЕСКИЕ ПЕРСОНЫ =============
PERSONAS = [
    {"age": 25, "gender": "female", "income": "средний", "city": "Москва", "interests": "технологии, путешествия"},
    {"age": 35, "gender": "male", "income": "высокий", "city": "Санкт-Петербург", "interests": "бизнес, спорт"},
    {"age": 45, "gender": "female", "income": "средний", "city": "Екатеринбург", "interests": "семья, здоровье"},
    {"age": 28, "gender": "male", "income": "низкий", "city": "Казань", "interests": "игры, музыка"},
    {"age": 55, "gender": "female", "income": "высокий", "city": "Новосибирск", "interests": "искусство, образование"},
]

# ============= ФУНКЦИИ SSR =============

def embed(text: str) -> np.ndarray:
    """Получить эмбеддинг текста"""
    e = client.embeddings.create(model=EMB_MODEL, input=text)
    return np.array(e.data[0].embedding, dtype=np.float32)

def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """Косинусное сходство между векторами"""
    num = float(np.dot(v1, v2))
    den = float(np.linalg.norm(v1) * np.linalg.norm(v2))
    return num / den if den > 0 else 0.0

def ssr_score(response_text: str, anchors_dict: dict) -> dict:
    """
    Преобразовать текстовый ответ в распределение вероятностей по шкале Лайкерта
    Возвращает: {1: 0.1, 2: 0.15, 3: 0.25, 4: 0.3, 5: 0.2}
    """
    v_resp = embed(response_text)
    similarities = {}
    
    for rating, anchor_text in anchors_dict.items():
        v_anchor = embed(anchor_text)
        similarities[rating] = cosine_similarity(v_resp, v_anchor)
    
    # Нормализация: вычитаем минимум и делим на сумму
    min_sim = min(similarities.values())
    adjusted = {k: max(s - min_sim, 0.0) for k, s in similarities.items()}
    total = sum(adjusted.values())
    
    if total == 0:
        return {k: 1.0 / len(adjusted) for k in adjusted}
    
    return {k: v / total for k, v in adjusted.items()}

def generate_llm_response(product_desc: str, persona: dict, language: str = "ru") -> str:
    """
    Генерировать текстовый ответ от LLM, симулирующей персону
    """
    if language == "ru":
        prompt = f"""Ты — потенциальный покупатель со следующими характеристиками:
- Возраст: {persona['age']} лет
- Пол: {persona['gender']}
- Уровень дохода: {persona['income']}
- Город: {persona['city']}
- Интересы: {persona['interests']}

Тебе предлагают следующий продукт:
{product_desc}

Вопрос: Насколько вероятно, что ты купишь этот продукт?

Ответь естественно, как реальный человек, 1-2 предложениями. Не используй формулировки типа "я оцениваю на X баллов" — просто вырази свое мнение."""
    else:
        prompt = f"""You are a potential buyer with the following characteristics:
- Age: {persona['age']} years
- Gender: {persona['gender']}
- Income level: {persona['income']}
- City: {persona['city']}
- Interests: {persona['interests']}

You are offered the following product:
{product_desc}

Question: How likely are you to buy this product?

Answer naturally, as a real person would, in 1-2 sentences. Don't use phrases like "I rate it X points" — just express your opinion."""
    
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.8,
        max_tokens=150
    )
    
    return response.choices[0].message.content.strip()

def calculate_statistics(pmf: dict) -> dict:
    """Вычислить статистики из PMF"""
    ratings = sorted(pmf.keys())
    probs = [pmf[r] for r in ratings]
    
    expected = sum(r * p for r, p in pmf.items())
    variance = sum((r - expected)**2 * p for r, p in pmf.items())
    std = variance ** 0.5
    
    # Мода (наиболее вероятная оценка)
    mode = max(pmf.items(), key=lambda x: x[1])[0]
    
    return {
        "expected": round(expected, 2),
        "std": round(std, 2),
        "mode": mode,
        "distribution": pmf
    }

# ============= ДЕМОНСТРАЦИОННЫЕ ФУНКЦИИ =============

def demo_single_product(product_key: str, n_personas: int = 5, language: str = "ru"):
    """
    Демо: оценка одного продукта несколькими персонами
    """
    product = TEST_PRODUCTS[product_key]
    anchors = ANCHORS_RU if language == "ru" else ANCHORS_EN
    
    print(f"\n{'='*70}")
    print(f"📦 ПРОДУКТ: {product['name']}")
    print(f"📝 Описание: {product['description']}")
    print(f"{'='*70}\n")
    
    all_pmfs = []
    all_responses = []
    
    personas_to_use = PERSONAS[:n_personas]
    
    for i, persona in enumerate(personas_to_use, 1):
        print(f"👤 Персона {i}/{n_personas}: {persona['gender']}, {persona['age']} лет, {persona['city']}")
        
        # Генерация ответа от LLM
        response_text = generate_llm_response(product['description'], persona, language)
        print(f"   💬 Ответ: \"{response_text}\"")
        
        # SSR: преобразование в оценку
        pmf = ssr_score(response_text, anchors)
        stats = calculate_statistics(pmf)
        
        print(f"   📊 Ожидаемая оценка: {stats['expected']}/5.0")
        print(f"   📈 Распределение: {format_pmf(pmf)}")
        print()
        
        all_pmfs.append(pmf)
        all_responses.append({
            "persona": persona,
            "response": response_text,
            "stats": stats
        })
    
    # Агрегированная статистика
    print(f"\n{'='*70}")
    print("📊 ИТОГОВАЯ СТАТИСТИКА:")
    print(f"{'='*70}")
    
    avg_expected = np.mean([calculate_statistics(pmf)['expected'] for pmf in all_pmfs])
    print(f"Средняя ожидаемая оценка: {avg_expected:.2f}/5.0")
    
    # Агрегированное распределение
    agg_pmf = {r: np.mean([pmf[r] for pmf in all_pmfs]) for r in range(1, 6)}
    print(f"Усредненное распределение: {format_pmf(agg_pmf)}")
    
    return {
        "product": product,
        "responses": all_responses,
        "aggregate_rating": avg_expected,
        "aggregate_pmf": agg_pmf
    }

def format_pmf(pmf: dict) -> str:
    """Красиво отформатировать PMF"""
    return " | ".join([f"{r}★: {p:.1%}" for r, p in sorted(pmf.items())])

def demo_compare_products(language: str = "ru"):
    """
    Демо: сравнение всех тестовых продуктов
    """
    print(f"\n{'='*70}")
    print("🔬 СРАВНИТЕЛЬНЫЙ АНАЛИЗ ВСЕХ ПРОДУКТОВ")
    print(f"{'='*70}\n")
    
    results = {}
    
    for product_key in TEST_PRODUCTS.keys():
        result = demo_single_product(product_key, n_personas=3, language=language)
        results[product_key] = result
    
    # Ранжирование продуктов
    print(f"\n{'='*70}")
    print("🏆 РЕЙТИНГ ПРОДУКТОВ:")
    print(f"{'='*70}")
    
    ranked = sorted(results.items(), key=lambda x: x[1]['aggregate_rating'], reverse=True)
    
    for i, (product_key, result) in enumerate(ranked, 1):
        print(f"{i}. {result['product']['name']}: {result['aggregate_rating']:.2f}/5.0")
    
    return results

def demo_custom_product(language: str = "ru"):
    """
    Демо: оценка пользовательского продукта
    """
    print(f"\n{'='*70}")
    print("✏️  ОЦЕНКА ВАШЕГО ПРОДУКТА")
    print(f"{'='*70}\n")
    
    product_name = input("Название продукта: ").strip()
    product_desc = input("Описание продукта (включая цену): ").strip()
    
    if not product_name or not product_desc:
        print("❌ Пустое описание, отмена.")
        return
    
    n_personas = int(input("Количество синтетических респондентов (рекомендуется 5-10): ").strip() or "5")
    
    anchors = ANCHORS_RU if language == "ru" else ANCHORS_EN
    
    print(f"\n{'='*70}")
    print(f"📦 Анализ продукта: {product_name}")
    print(f"{'='*70}\n")
    
    all_pmfs = []
    
    for i in range(n_personas):
        persona = PERSONAS[i % len(PERSONAS)]
        print(f"👤 Респондент {i+1}/{n_personas}...")
        
        response_text = generate_llm_response(product_desc, persona, language)
        pmf = ssr_score(response_text, anchors)
        stats = calculate_statistics(pmf)
        
        print(f"   💬 \"{response_text}\"")
        print(f"   📊 Оценка: {stats['expected']}/5.0\n")
        
        all_pmfs.append(pmf)
    
    avg_expected = np.mean([calculate_statistics(pmf)['expected'] for pmf in all_pmfs])
    
    print(f"\n{'='*70}")
    print(f"✅ ИТОГОВАЯ ОЦЕНКА: {avg_expected:.2f}/5.0")
    print(f"{'='*70}\n")
    
    # Сохранение результатов
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"result_{timestamp}.json"
    
    result = {
        "product_name": product_name,
        "product_description": product_desc,
        "n_personas": n_personas,
        "average_rating": float(avg_expected),
        "timestamp": timestamp
    }
    
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    
    print(f"💾 Результаты сохранены в {filename}\n")

# ============= ГЛАВНОЕ МЕНЮ =============

def main():
    print("""
╔═══════════════════════════════════════════════════════════════════╗
║                                                                   ║
║          🎯 SEMANTIC SIMILARITY RATING (SSR) DEMO                ║
║                                                                   ║
║  Интерактивная демонстрация метода оценки намерения покупки      ║
║  через семантическое сходство                                     ║
║                                                                   ║
╚═══════════════════════════════════════════════════════════════════╝

Модель эмбеддингов: {EMB_MODEL}
Языковая модель: {LLM_MODEL}
""")
    
    while True:
        print("\n" + "="*70)
        print("ВЫБЕРИТЕ РЕЖИМ ДЕМОНСТРАЦИИ:")
        print("="*70)
        print("1. Оценка одного готового продукта (5 персон)")
        print("2. Сравнение всех готовых продуктов (ранжирование)")
        print("3. Оценка вашего продукта (кастомный ввод)")
        print("4. Выход")
        print("="*70)
        
        choice = input("\nВаш выбор (1-4): ").strip()
        
        if choice == "1":
            print("\nДоступные продукты:")
            for i, (key, prod) in enumerate(TEST_PRODUCTS.items(), 1):
                print(f"{i}. {prod['name']}")
            
            prod_choice = input("\nВыберите номер продукта: ").strip()
            try:
                prod_idx = int(prod_choice) - 1
                prod_key = list(TEST_PRODUCTS.keys())[prod_idx]
                demo_single_product(prod_key, n_personas=5)
            except (ValueError, IndexError):
                print("❌ Неверный выбор")
        
        elif choice == "2":
            demo_compare_products()
        
        elif choice == "3":
            demo_custom_product()
        
        elif choice == "4":
            print("\n✅ До свидания!\n")
            break
        
        else:
            print("❌ Неверный выбор, попробуйте снова")

if __name__ == "__main__":
    main()

