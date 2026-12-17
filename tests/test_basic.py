import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app import predict_genre, demo


def test_prediction_works_on_valid_input():
    """Тест 1: Проверяет, что функция предсказания загружается и не падает на корректном английском примере."""
    sample_text = "A spaceship travels to a distant galaxy to save humanity from evil robots and aliens."
    result_text, probs = predict_genre(sample_text)
    assert "Sci-Fi" in result_text
    assert len(probs) == 6


def test_prediction_return_format_and_foolproof():
    """Тест 2: Проверяет формат ответа (строка и словарь) и защиту от пустого/цифрового ввода."""
    result_text, probs = predict_genre("A hilarious comedy about two friends at a crazy wedding party.")
    assert isinstance(result_text, str)
    assert isinstance(probs, dict)

    # Проверка защиты от дурака (пустой ввод и цифры)
    err_empty, probs_empty = predict_genre("")
    assert "Ошибка" in err_empty
    assert probs_empty == {}

    err_digits, probs_digits = predict_genre("1234567890123")
    assert "Ошибка" in err_digits
    assert probs_digits == {}


def test_gradio_interface_initialization():
    """Тест 3: Проверяет, что веб-приложение Gradio инициализируется без ошибок."""
    assert demo is not None
    assert hasattr(demo, "launch")
