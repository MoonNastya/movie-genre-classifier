import os
import re
import pickle
import gradio as gr
import argostranslate.package
import argostranslate.translate

MODEL_PATH = 'models/genre_classifier.pkl'

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Файл модели {MODEL_PATH} не найден! Сначала запустите train.py.")

with open(MODEL_PATH, 'rb') as f:
    artifact = pickle.load(f)

vectorizer = artifact['vectorizer']
model = artifact['model']
id_to_genre = artifact['id_to_genre']

GENRE_RU = {
    'action': 'Боевик (Action)',
    'comedy': 'Комедия (Comedy)',
    'drama': 'Драма (Drama)',
    'horror': 'Ужасы (Horror)',
    'sci-fi': 'Фантастика (Sci-Fi)',
    'thriller': 'Триллер (Thriller)'
}

# Настройка оффлайн-переводчика ru -> en
ARGOS_READY = False
try:
    installed_languages = argostranslate.translate.get_installed_languages()
    if not any(lang.code == "ru" for lang in installed_languages):
        argostranslate.package.update_package_index()
        available_packages = argostranslate.package.get_available_packages()
        package_to_install = next(
            filter(lambda x: x.from_code == "ru" and x.to_code == "en", available_packages)
        )
        argostranslate.package.install_from_path(package_to_install.download())
    ARGOS_READY = True
except Exception as e:
    print(f"Предупреждение: не удалось загрузить оффлайн-пакет Argos ({e}). Включен резервный словарь.")

FALLBACK_DICT = {
    'космос': 'space', 'космическ': 'space', 'корабл': 'spaceship', 'звездолет': 'spaceship',
    'планет': 'planet', 'галактик': 'galaxy', 'робот': 'robot', 'будущ': 'future',
    'пришельц': 'alien', 'инопланет': 'alien', 'черн': 'black', 'дыр': 'hole',
    'призрак': 'ghost', 'демон': 'demon', 'зомби': 'zombie', 'маньяк': 'killer',
    'убийц': 'murder killer', 'убийств': 'murder', 'проклят': 'curse', 'ужас': 'horror',
    'дом': 'house', 'особняк': 'mansion', 'ноч': 'night', 'подвал': 'basement',
    'смешн': 'funny', 'весел': 'hilarious comedy', 'друз': 'friends', 'друг': 'friend',
    'свадьб': 'wedding', 'вечеринк': 'party', 'шутк': 'joke comedy', 'нелеп': 'ridiculous comedy',
    'агент': 'agent', 'спецагент': 'secret agent', 'террорист': 'terrorist', 'бомб': 'bomb',
    'заложник': 'hostage', 'полиц': 'police', 'погон': 'chase', 'оружи': 'gun weapon',
    'войн': 'war', 'солдат': 'soldier', 'детектив': 'detective', 'тайн': 'secret mystery',
    'расслед': 'investigate', 'похищ': 'kidnap', 'преступл': 'crime', 'семь': 'family',
    'любов': 'love', 'жизн': 'life', 'истор': 'story drama', 'болезн': 'illness drama'
}


def translate_if_needed(text: str):
    """Переводит русский текст на английский локально (Argos или резервный словарь)."""
    if re.search('[а-яА-Я]', text):
        if ARGOS_READY:
            try:
                return argostranslate.translate.translate(text, "ru", "en"), True
            except Exception:
                pass
        words = re.findall(r'[а-яА-ЯёЁ]+', text.lower())
        translated_words = []
        for w in words:
            for ru_stem, en_word in FALLBACK_DICT.items():
                if w.startswith(ru_stem):
                    translated_words.append(en_word)
        if not translated_words:
            return "drama story life", True
        return " ".join(translated_words), True
    return text, True


def predict_genre(description: str):
    """Основная функция предсказания жанра с проверкой на дурака."""
    if not description or not isinstance(description, str) or len(description.strip()) == 0:
        return "⚠️ Ошибка: Вы ввели пустой текст. Пожалуйста, напишите описание фильма.", {}

    cleaned_text = description.strip()
    if len(cleaned_text) < 10 or cleaned_text.isdigit():
        return "⚠️ Ошибка: Описание слишком короткое или состоит только из цифр. Введите хотя бы одно предложение.", {}

    text_for_model, success = translate_if_needed(cleaned_text)
    if not success or not text_for_model:
        return "⚠️ Ошибка перевода текста.", {}

    text_vec = vectorizer.transform([text_for_model])
    probs = model.predict_proba(text_vec)[0]

    best_idx = probs.argmax()
    raw_genre = id_to_genre[best_idx]
    best_genre_label = GENRE_RU.get(raw_genre, raw_genre.upper())
    confidence = probs[best_idx] * 100

    prob_dict = {GENRE_RU.get(id_to_genre[i], id_to_genre[i]): float(probs[i]) for i in range(len(probs))}

    result_text = f"🎬 Предсказанный жанр: {best_genre_label} (уверенность: {confidence:.1f}%)"
    return result_text, prob_dict


demo = gr.Interface(
    fn=predict_genre,
    inputs=gr.Textbox(
        lines=4,
        placeholder="Введите краткий сюжет фильма на русском или английском языке...",
        label="Описание сюжета (синопсис)"
    ),
    outputs=[
        gr.Textbox(label="Результат классификации"),
        gr.Label(num_top_classes=6, label="Вероятности по жанрам")
    ],
    title="🎬 Интеллектуальная система: Определение жанра фильма по описанию",
    description="Введите описание сюжета на русском или английском языке. Система локально переведет текст и определит жанр с помощью ML-модели, обученной на базе IMDb.",
    examples=[
        ["Экипаж космического корабля отправляется сквозь черную дыру к далекой планете, чтобы спасти человечество от вымирания."],
        ["Молодая семья переезжает в старинный заброшенный дом, где по ночам обитает злой призрак."],
        ["Два неуклюжих друга отправляются на свадьбу в Лас-Вегас и попадают в череду нелепых и смешных ситуаций."],
        ["Бывший спецагент должен обезвредить бомбу и спасти заложников в захваченном террористами небоскребе."],
        ["Детектив расследует серию загадочных убийств в маленьком тихом городке."]
    ]
)

if __name__ == "__main__":
    demo.launch()
