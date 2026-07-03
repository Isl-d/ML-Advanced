"""
background_replacer.py
======================

Ядро сервиса замены фона. Содержит три независимых блока:

1. BackgroundRemover  — удаление фона (image matting / сегментация).
                        Поддерживает несколько готовых моделей с открытыми весами
                        (rembg/U^2-Net, BRIA RMBG-1.4, BiRefNet) и graceful-fallback.
2. BackgroundGenerator — генерация нового фона по текстовому описанию
                        (Stable Diffusion через diffusers) + не-нейросетевые
                        запасные варианты (однотонный фон, градиент).
3. compose()          — аккуратное наложение объекта на новый фон
                        (alpha-композитинг с опциональным «размытием» края).

Все тяжёлые зависимости импортируются лениво, поэтому модуль можно
импортировать и частично использовать даже без установленных torch/diffusers.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter


# --------------------------------------------------------------------------- #
#  Вспомогательные функции
# --------------------------------------------------------------------------- #
def pick_device() -> str:
    """Выбираем лучшее доступное устройство: cuda > mps (Apple Silicon) > cpu."""
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _to_pil(image) -> Image.Image:
    """Приводим вход (PIL/np.ndarray/bytes/path) к RGB PIL.Image."""
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        return Image.fromarray(image).convert("RGB")
    if isinstance(image, (bytes, bytearray)):
        return Image.open(io.BytesIO(image)).convert("RGB")
    if isinstance(image, str):
        return Image.open(image).convert("RGB")
    raise TypeError(f"Не умею работать с типом {type(image)}")


# --------------------------------------------------------------------------- #
#  1. Удаление фона
# --------------------------------------------------------------------------- #
RemoverBackend = Literal["rembg", "rmbg14", "birefnet"]


class BackgroundRemover:
    """
    Обёртка над несколькими готовыми решениями для удаления фона.

    backend:
      * "rembg"     — библиотека rembg (U^2-Net / IS-Net), самая лёгкая в установке,
                      работает на CPU. По умолчанию.
      * "rmbg14"    — модель BRIA RMBG-1.4 (transformers), state-of-the-art качество.
      * "birefnet"  — BiRefNet (dichotomous image segmentation), очень точные края.

    Возвращает RGBA-изображение, где альфа-канал — маска объекта.
    """

    def __init__(self, backend: RemoverBackend = "rembg", model_name: Optional[str] = None):
        self.backend = backend
        self.model_name = model_name
        self._session = None  # ленивая инициализация модели

    # -- публичный API ----------------------------------------------------- #
    def remove(self, image) -> Image.Image:
        img = _to_pil(image)
        if self.backend == "rembg":
            return self._remove_rembg(img)
        if self.backend == "rmbg14":
            return self._remove_transformers(img, "briaai/RMBG-1.4")
        if self.backend == "birefnet":
            return self._remove_transformers(img, "ZhengPeng7/BiRefNet")
        raise ValueError(f"Неизвестный backend: {self.backend}")

    def alpha_mask(self, image) -> Image.Image:
        """Только маска (L-режим), удобно для отладки/визуализации."""
        return self.remove(image).getchannel("A")

    # -- бэкенд rembg ------------------------------------------------------ #
    def _remove_rembg(self, img: Image.Image) -> Image.Image:
        from rembg import new_session, remove

        if self._session is None:
            # u2net — универсальная; для людей лучше "u2net_human_seg",
            # для сложных краёв — "isnet-general-use".
            self._session = new_session(self.model_name or "u2net")
        return remove(img, session=self._session).convert("RGBA")

    # -- бэкенды на transformers (RMBG-1.4 / BiRefNet) --------------------- #
    def _remove_transformers(self, img: Image.Image, repo: str) -> Image.Image:
        import torch
        from transformers import AutoModelForImageSegmentation
        from torchvision import transforms

        device = pick_device()
        if self._session is None:
            self._session = AutoModelForImageSegmentation.from_pretrained(
                repo, trust_remote_code=True
            ).to(device).eval()

        size = (1024, 1024)
        tfm = transforms.Compose([
            transforms.Resize(size),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [1.0, 1.0, 1.0]),
        ])
        x = tfm(img).unsqueeze(0).to(device)
        with torch.no_grad():
            preds = self._session(x)
            pred = preds[-1] if isinstance(preds, (list, tuple)) else preds
            pred = pred.sigmoid().cpu()[0].squeeze()
        mask = transforms.ToPILImage()(pred).resize(img.size)

        out = img.convert("RGBA")
        out.putalpha(mask)
        return out


# --------------------------------------------------------------------------- #
#  2. Генерация фона
# --------------------------------------------------------------------------- #
@dataclass
class GenConfig:
    model_id: str = "stabilityai/sd-turbo"   # быстрая модель (1-4 шага)
    steps: int = 2
    guidance: float = 0.0                      # sd-turbo работает с CFG=0
    seed: Optional[int] = None


class BackgroundGenerator:
    """
    Генерация фона по текстовому описанию через Stable Diffusion (diffusers).
    Если torch/diffusers недоступны или нет весов — используются
    не-нейросетевые запасные варианты (solid / gradient).
    """

    def __init__(self, config: Optional[GenConfig] = None):
        self.config = config or GenConfig()
        self._pipe = None

    # -- текст -> картинка ------------------------------------------------- #
    def generate(self, prompt: str, size: Tuple[int, int] = (768, 768)) -> Image.Image:
        try:
            return self._generate_sd(prompt, size)
        except Exception as exc:  # noqa: BLE001 — осознанный fallback
            print(f"[BackgroundGenerator] SD недоступна ({exc}); рисую градиент.")
            return self.gradient_from_text(prompt, size)

    def _generate_sd(self, prompt: str, size: Tuple[int, int]) -> Image.Image:
        import torch
        from diffusers import AutoPipelineForText2Image

        device = pick_device()
        if self._pipe is None:
            dtype = torch.float16 if device == "cuda" else torch.float32
            self._pipe = AutoPipelineForText2Image.from_pretrained(
                self.config.model_id, torch_dtype=dtype
            ).to(device)
            self._pipe.set_progress_bar_config(disable=True)

        generator = None
        if self.config.seed is not None:
            generator = torch.Generator(device=device).manual_seed(self.config.seed)

        # SD-Turbo лучше работает с размерами, кратными 64.
        w, h = (s - s % 64 for s in size)
        image = self._pipe(
            prompt=prompt,
            num_inference_steps=self.config.steps,
            guidance_scale=self.config.guidance,
            width=w,
            height=h,
            generator=generator,
        ).images[0]
        return image.resize(size)

    # -- запасные (без нейросети) варианты --------------------------------- #
    @staticmethod
    def solid(color, size: Tuple[int, int] = (768, 768)) -> Image.Image:
        return Image.new("RGB", size, color)

    @staticmethod
    def gradient_from_text(text: str, size: Tuple[int, int] = (768, 768)) -> Image.Image:
        """Детерминированный градиент: цвета выводятся из хеша текста.
        Используется, когда нет возможности запустить диффузию,
        но хочется «осмысленный» цветной фон вместо однотонного."""
        h = abs(hash(text))
        c1 = ((h >> 0) & 255, (h >> 8) & 255, (h >> 16) & 255)
        c2 = ((h >> 4) & 255, (h >> 12) & 255, (h >> 20) & 255)
        w, ht = size
        top = np.array(c1, dtype=np.float32)
        bottom = np.array(c2, dtype=np.float32)
        ramp = np.linspace(0, 1, ht)[:, None, None]
        arr = (top[None, None, :] * (1 - ramp) + bottom[None, None, :] * ramp)
        arr = np.repeat(arr, w, axis=1).astype(np.uint8)
        return Image.fromarray(arr, "RGB")


# --------------------------------------------------------------------------- #
#  3. Композитинг
# --------------------------------------------------------------------------- #
def compose(
    foreground_rgba: Image.Image,
    background_rgb: Image.Image,
    feather: int = 2,
    fit: Literal["cover", "stretch"] = "cover",
) -> Image.Image:
    """
    Накладываем вырезанный объект (RGBA) на новый фон (RGB).

    feather — радиус размытия маски в пикселях, сглаживает резкий контур
              (0 — отключить). Заметно улучшает реалистичность.
    fit     — как подгонять фон под размер объекта:
              "cover" — масштабировать с обрезкой по центру (без искажений),
              "stretch" — растянуть на весь размер.
    """
    fg = foreground_rgba.convert("RGBA")
    bg = _fit_background(background_rgb.convert("RGB"), fg.size, fit)

    if feather > 0:
        alpha = fg.getchannel("A").filter(ImageFilter.GaussianBlur(feather))
        fg.putalpha(alpha)

    out = bg.convert("RGBA")
    out.alpha_composite(fg)
    return out.convert("RGB")


def _fit_background(bg: Image.Image, size: Tuple[int, int], fit: str) -> Image.Image:
    if fit == "stretch":
        return bg.resize(size)
    # cover: масштабируем так, чтобы покрыть кадр, затем обрезаем по центру.
    tw, th = size
    bw, bh = bg.size
    scale = max(tw / bw, th / bh)
    nw, nh = int(bw * scale), int(bh * scale)
    bg = bg.resize((nw, nh))
    left, top = (nw - tw) // 2, (nh - th) // 2
    return bg.crop((left, top, left + tw, top + th))


# --------------------------------------------------------------------------- #
#  Высокоуровневый пайплайн «всё в одном»
# --------------------------------------------------------------------------- #
def replace_background(
    image,
    *,
    mode: Literal["prompt", "image", "color"] = "prompt",
    prompt: str = "",
    background_image=None,
    color=(255, 255, 255),
    remover_backend: RemoverBackend = "rembg",
    feather: int = 2,
    seed: Optional[int] = None,
) -> Tuple[Image.Image, Image.Image]:
    """
    Полный сценарий: вход -> вырезанный объект -> новый фон -> композит.

    Возвращает (итоговое_изображение, маска_объекта).
    """
    remover = BackgroundRemover(backend=remover_backend)
    cutout = remover.remove(image)
    size = cutout.size

    if mode == "prompt":
        gen = BackgroundGenerator(GenConfig(seed=seed))
        background = gen.generate(prompt, size=size)
    elif mode == "image":
        background = _to_pil(background_image)
    elif mode == "color":
        background = BackgroundGenerator.solid(color, size=size)
    else:
        raise ValueError(f"Неизвестный режим: {mode}")

    result = compose(cutout, background, feather=feather)
    return result, cutout.getchannel("A")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Замена фона из командной строки")
    parser.add_argument("input", help="путь к входному изображению")
    parser.add_argument("output", help="куда сохранить результат")
    parser.add_argument("--mode", default="prompt", choices=["prompt", "image", "color"])
    parser.add_argument("--prompt", default="a sunny beach, golden hour, bokeh")
    parser.add_argument("--bg", help="путь к фоновому изображению (mode=image)")
    parser.add_argument("--color", default="255,255,255", help="R,G,B (mode=color)")
    parser.add_argument("--backend", default="rembg",
                        choices=["rembg", "rmbg14", "birefnet"])
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    color = tuple(int(c) for c in args.color.split(","))
    result, _ = replace_background(
        args.input,
        mode=args.mode,
        prompt=args.prompt,
        background_image=args.bg,
        color=color,
        remover_backend=args.backend,
        seed=args.seed,
    )
    result.save(args.output)
    print(f"Готово: {args.output}")
