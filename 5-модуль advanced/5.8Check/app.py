"""
app.py — веб-приложение (Gradio) для замены фона фотографии.

Запуск:
    python app.py
затем открыть в браузере http://127.0.0.1:7860

Функциональность:
    * загрузка фото объекта/человека крупным планом;
    * удаление существующего фона (rembg / RMBG-1.4 / BiRefNet);
    * новый фон одним из трёх способов:
        - сгенерированный по текстовому описанию (Stable Diffusion);
        - загруженное изображение-фон;
        - однотонная заливка выбранным цветом;
    * сглаживание края (feather) и просмотр маски объекта.
"""

import gradio as gr
from PIL import ImageColor

from background_replacer import (
    BackgroundGenerator,
    BackgroundRemover,
    GenConfig,
    compose,
)

# Модели создаём один раз и кэшируем по бэкенду — иначе веса грузились бы
# на каждый клик. Ленивая инициализация внутри самих классов.
_removers: dict[str, BackgroundRemover] = {}


def _get_remover(backend: str) -> BackgroundRemover:
    if backend not in _removers:
        _removers[backend] = BackgroundRemover(backend=backend)
    return _removers[backend]


def run(image, backend, bg_mode, prompt, bg_image, color_hex, feather, seed):
    if image is None:
        raise gr.Error("Загрузите изображение объекта.")

    # 1) Удаляем фон -> RGBA с альфа-каналом.
    cutout = _get_remover(backend).remove(image)
    size = cutout.size
    mask = cutout.getchannel("A")

    # 2) Готовим новый фон в зависимости от выбранного режима.
    if bg_mode == "Текстовое описание (генерация)":
        if not prompt.strip():
            raise gr.Error("Введите текстовое описание фона.")
        gen = BackgroundGenerator(GenConfig(seed=int(seed) if seed else None))
        background = gen.generate(prompt, size=size)
    elif bg_mode == "Изображение-фон":
        if bg_image is None:
            raise gr.Error("Загрузите изображение для фона.")
        background = bg_image
    else:  # Однотонный цвет
        background = BackgroundGenerator.solid(ImageColor.getrgb(color_hex), size=size)

    # 3) Композитинг.
    result = compose(cutout, background, feather=int(feather))
    return result, mask


with gr.Blocks(title="Замена фона фотографии") as demo:
    gr.Markdown(
        "# 🪄 Замена фона фотографии\n"
        "Загрузите фото объекта или человека крупным планом — сервис удалит "
        "старый фон и наложит новый: сгенерированный по описанию, загруженный "
        "или однотонный."
    )

    with gr.Row():
        with gr.Column():
            inp = gr.Image(label="Входное фото", type="pil")
            backend = gr.Dropdown(
                ["rembg", "rmbg14", "birefnet"],
                value="rembg",
                label="Модель удаления фона",
                info="rembg — лёгкая (CPU); rmbg14 / birefnet — точнее, но тяжелее.",
            )
            bg_mode = gr.Radio(
                ["Текстовое описание (генерация)", "Изображение-фон", "Однотонный цвет"],
                value="Текстовое описание (генерация)",
                label="Тип нового фона",
            )
            prompt = gr.Textbox(
                label="Описание фона (для генерации)",
                value="a cozy modern living room, soft daylight, blurred, photorealistic",
                lines=2,
            )
            bg_image = gr.Image(label="Изображение-фон", type="pil", visible=False)
            color_hex = gr.ColorPicker(label="Цвет фона", value="#ffffff", visible=False)
            with gr.Row():
                feather = gr.Slider(0, 10, value=2, step=1, label="Сглаживание края")
                seed = gr.Number(label="Seed (опц.)", value=None, precision=0)
            btn = gr.Button("Заменить фон", variant="primary")

        with gr.Column():
            out = gr.Image(label="Результат")
            out_mask = gr.Image(label="Маска объекта")

    # Показываем только релевантные поля под выбранный режим фона.
    def _toggle(mode):
        return (
            gr.update(visible=mode == "Текстовое описание (генерация)"),
            gr.update(visible=mode == "Изображение-фон"),
            gr.update(visible=mode == "Однотонный цвет"),
        )

    bg_mode.change(_toggle, bg_mode, [prompt, bg_image, color_hex])
    btn.click(
        run,
        [inp, backend, bg_mode, prompt, bg_image, color_hex, feather, seed],
        [out, out_mask],
    )

    gr.Markdown(
        "**Подсказки по prompt:** добавляйте слова `blurred`, `bokeh`, "
        "`soft light`, `photorealistic` — фон не должен перетягивать внимание "
        "с объекта. Для одинакового результата задайте seed."
    )


if __name__ == "__main__":
    demo.launch()
