"""Arma los conjuntos de VALIDACION y TEST para calibrar y evaluar el umbral.

Por que existe este script (feedback del profesor + U1/8 y U1/9):
- El umbral sirve para decidir si la imagen es una carta CONOCIDA (esta en la
  galeria) o NO (no es una carta, o es una carta que no esta en la galeria).
- El umbral es un HIPERPARAMETRO de decision, asi que se elige con un conjunto
  de VALIDACION y se evalua una sola vez en un conjunto de TEST independiente
  (``U1/9 Seleccion de Modelos.ipynb``: nunca elegir hiperparametros con test;
  ``U1/8 Evaluacion de los Modelos.ipynb``: el error de generalizacion se estima
  con datos que el modelo NO vio).
- ``artifacts/model.pt`` se entreno con TODAS las cartas de ``data/cards.json``.
  Por eso aca se descargan cartas NUEVAS de YGOPRODeck (ids y nombres que no
  estan en el entrenamiento ni en la galeria) => no hay data leakage.

Particion POR IDENTIDAD (cada carta cae en un solo grupo), semilla fija 42:
- val/in   : cartas no vistas que se AGREGAN a la galeria de calibracion
             (positivos: deben ser ACEPTADAS).
- val/out  : cartas no vistas que NO estan en la galeria
             (negativos dificiles: deben ser RECHAZADAS como "desconocida").
- test/in, test/out : lo mismo, con otras cartas, solo para evaluar.
- noncards/val, noncards/test : imagenes que NO son cartas (recortes de mesa y
  tapete reales + imagenes sinteticas). Val usa la mitad IZQUIERDA de cada fondo
  y test la mitad DERECHA, para que tampoco compartan pixeles.

Salida (no toca data/cards.json ni data/yugioh_card_images/):
    data/eval_sets/eval_cards.json
    data/eval_sets/cards/{image_id}.jpg
    data/eval_sets/noncards/{val,test}/*.jpg

Uso:
    python dev/build_eval_sets.py            # 60 cartas por grupo (240 en total)
    python dev/build_eval_sets.py --per-group 40
"""

import argparse
import json
import random
import time
from pathlib import Path

import requests
import torch
from PIL import Image, ImageDraw

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
EVAL_DIR = DATA_DIR / "eval_sets"
CARDS_DIR = EVAL_DIR / "cards"
NONCARDS_DIR = EVAL_DIR / "noncards"
EVAL_JSON = EVAL_DIR / "eval_cards.json"
API_URL = "https://db.ygoprodeck.com/api/v7/cardinfo.php"
SEED = 42
CARD_SIZE = (268, 391)  # (ancho, alto) de una carta "small" de YGOPRODeck
GROUPS = [("val", "in"), ("val", "out"), ("test", "in"), ("test", "out")]


def excluded_names_and_ids():
    """Ids y nombres que el modelo YA VIO (cards.json) o que ya estan en la galeria."""
    ids, names = set(), set()
    with open(DATA_DIR / "cards.json", encoding="utf-8") as f:
        for card in json.load(f):
            ids.add(str(card["id"]))
            names.add(card["name"].strip().lower())
            for img in card.get("card_images", []):
                ids.add(str(img["id"]))
    gallery_path = PROJECT_DIR / "artifacts" / "gallery.pt"
    if gallery_path.exists():
        g = torch.load(gallery_path, map_location="cpu", weights_only=False)
        ids.update(str(i) for i in g["ids"])
        names.update(n.strip().lower() for n in g["names"])
    return ids, names


def download(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        return True
    for _ in range(3):
        try:
            r = requests.get(url, timeout=20)
            r.raise_for_status()
            dest.write_bytes(r.content)
            time.sleep(0.06)  # rate limiting basico (la API pide < 20 req/s)
            return True
        except requests.RequestException:
            time.sleep(1.0)
    return False


def build_card_sets(per_group):
    excl_ids, excl_names = excluded_names_and_ids()
    print("Consultando la API de YGOPRODeck...")
    cards = requests.get(API_URL, timeout=60).json()["data"]
    candidates = [
        c for c in cards
        if str(c["id"]) not in excl_ids
        and c["name"].strip().lower() not in excl_names
        and c.get("card_images")
    ]
    print(f"API: {len(cards)} cartas | candidatas no vistas: {len(candidates)}")
    rng = random.Random(SEED)
    rng.shuffle(candidates)

    CARDS_DIR.mkdir(parents=True, exist_ok=True)
    entries, used_names = [], set()
    it = iter(candidates)
    for split, role in GROUPS:
        count = 0
        while count < per_group:
            card = next(it)
            name = card["name"].strip()
            if name.lower() in used_names:
                continue
            img = card["card_images"][0]  # 1 imagen por identidad
            dest = CARDS_DIR / f"{img['id']}.jpg"
            if not download(img["image_url_small"], dest):
                continue
            used_names.add(name.lower())
            entries.append({"id": str(card["id"]), "image_id": str(img["id"]),
                            "name": name, "type": card.get("type", ""),
                            "split": split, "role": role})
            count += 1
        print(f"  {split}/{role}: {count} cartas")
    EVAL_JSON.write_text(json.dumps(entries, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Guardado {EVAL_JSON} ({len(entries)} cartas)")


def random_crop_of(bg, rng, left_half):
    """Recorte con proporcion de carta tomado de una mitad del fondo."""
    w, h = bg.size
    x_lo, x_hi = (0, w // 2) if left_half else (w // 2, w)
    half_w = x_hi - x_lo
    ch = int(rng.uniform(0.3, 0.9) * min(h, half_w / (CARD_SIZE[0] / CARD_SIZE[1])))
    cw = int(ch * CARD_SIZE[0] / CARD_SIZE[1])
    x = rng.randint(x_lo, max(x_lo, x_hi - cw))
    y = rng.randint(0, max(0, h - ch))
    return bg.crop((x, y, x + cw, y + ch)).resize(CARD_SIZE)


def synthetic_noncard(kind, rng):
    w, h = CARD_SIZE
    color = lambda: tuple(rng.randint(0, 255) for _ in range(3))  # noqa: E731
    if kind == 0:  # color plano (pared / mesa lisa)
        return Image.new("RGB", CARD_SIZE, color())
    if kind == 1:  # ruido
        noise = Image.effect_noise(CARD_SIZE, rng.uniform(20, 90)).convert("L")
        return Image.merge("RGB", (noise, noise, noise))
    img = Image.new("RGB", CARD_SIZE, color())
    draw = ImageDraw.Draw(img)
    if kind == 2:  # gradiente
        a, b = color(), color()
        for yy in range(h):
            t = yy / (h - 1)
            draw.line([(0, yy), (w, yy)], fill=tuple(int(a[i] * (1 - t) + b[i] * t) for i in range(3)))
    elif kind == 3:  # rectangulos / formas (objetos, credenciales)
        for _ in range(rng.randint(4, 12)):
            x0, y0, x1, y1 = (rng.randint(0, w) for _ in range(4))
            draw.rectangle([min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], fill=color())
    else:  # bloques tipo texto (documento / papel)
        for yy in range(10, h - 10, rng.randint(12, 22)):
            draw.rectangle([10, yy, rng.randint(60, w - 10), yy + 6], fill=color())
    return img


def build_noncards(per_split):
    backgrounds = [Image.open(DATA_DIR / n).convert("RGB")
                   for n in ("wood_table_bg.jpg", "playmat_bg.jpg") if (DATA_DIR / n).exists()]
    for split, seed, left in (("val", 101, True), ("test", 202, False)):
        out = NONCARDS_DIR / split
        out.mkdir(parents=True, exist_ok=True)
        rng = random.Random(seed)
        n_bg = per_split // 2 if backgrounds else 0
        for i in range(per_split):
            if i < n_bg:
                img = random_crop_of(backgrounds[i % len(backgrounds)], rng, left)
            else:
                img = synthetic_noncard(i % 5, rng)
            img.save(out / f"nc_{i:03d}.jpg", quality=92)
        print(f"  noncards/{split}: {per_split} imagenes ({n_bg} recortes de mesa/tapete reales)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-group", type=int, default=60,
                        help="Cartas por grupo (val/in, val/out, test/in, test/out)")
    parser.add_argument("--noncards", type=int, default=60, help="No-cartas por split")
    args = parser.parse_args()
    build_card_sets(args.per_group)
    build_noncards(args.noncards)


if __name__ == "__main__":
    main()
