"""Carga de los conjuntos de validacion/test (dev/build_eval_sets.py) y embeddings.

Diseno experimental sin Data Leakage (U1/8 Evaluacion y U1/9 Seleccion de Modelos):
- Todas las cartas de ``data/eval_sets/`` son identidades NO vistas durante el
  entrenamiento de ``artifacts/model.pt``.
- Referencias agregadas a la galeria (``in``): usan ``inference_transform``
  (determinista, igual que ``build_gallery.py``).
- Consultas positivas (``in``): ``N_AUG`` vistas con ``train_transform`` (mesa,
  perspectiva, luz, blur) con semilla fija -> simulan fotos reales de cartas
  dadas de alta como embeddings sin reentrenar.
- Consultas negativas dificiles (``out``, cartas Yu-Gi-Oh! AUSENTES de la galeria):
  incluyen TANTO el scan limpio (``inference_transform``, caso subir JPG de una
  carta desconocida) COMO una foto simulada (``train_transform``, caso apuntar
  la camara a una carta fisica desconocida).
- Consultas negativas no-carta (``noncards``): recortes reales de mesa/tapete y
  patrones sinteticos procesados con ``inference_transform`` (igual que la API).
"""

import json
import random
from pathlib import Path

import torch
from PIL import Image

from transforms import inference_transform, train_transform

PROJECT_DIR = Path(__file__).resolve().parents[1]
EVAL_DIR = PROJECT_DIR / "data" / "eval_sets"
N_AUG_POS = 2  # fotos simuladas por carta positiva


def eval_sets_available() -> bool:
    return (EVAL_DIR / "eval_cards.json").exists()


def load_cards(split: str, role: str):
    """Lista de (path, nombre) de las cartas del grupo split/role."""
    entries = json.loads((EVAL_DIR / "eval_cards.json").read_text(encoding="utf-8"))
    return [(EVAL_DIR / "cards" / f"{e['image_id']}.jpg", e["name"]) for e in entries
            if e["split"] == split and e["role"] == role]


def load_noncards(split: str):
    return sorted((EVAL_DIR / "noncards" / split).glob("*.jpg"))


@torch.no_grad()
def embed(model, images, transform, device, batch=32):
    """Embeddings L2-normalizados [N, 128] de una lista de PIL.Image."""
    model.eval()
    out = []
    for i in range(0, len(images), batch):
        x = torch.stack([transform(im.convert("RGB")) for im in images[i:i + batch]]).to(device)
        out.append(model(x).cpu())
    return torch.cat(out) if out else torch.empty(0, 128)


def augmented_queries(model, items, device, seed, n_aug=1):
    """n_aug fotos simuladas por carta con semilla fija. Devuelve (embeddings, nombres)."""
    random.seed(seed)
    torch.manual_seed(seed)
    pils = [Image.open(p).convert("RGB") for p, _ in items]
    imgs, names = [], []
    for _ in range(n_aug):
        imgs += pils
        names += [n for _, n in items]
    tensors = [train_transform(im) for im in imgs]
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(tensors), 32):
            out.append(model(torch.stack(tensors[i:i + 32]).to(device)).cpu())
    return torch.cat(out), names


def build_split(model, split: str, device, seed: int) -> dict:
    """Extrae todos los embeddings de un split ('val' o 'test')."""
    cards_in = load_cards(split, "in")
    cards_out = load_cards(split, "out")
    noncards = load_noncards(split)

    # 1. Positivos: referencias limpias en galeria + consultas tipo foto real
    pos_ref = embed(model, [Image.open(p) for p, _ in cards_in], inference_transform, device)
    pos_query, pos_names = augmented_queries(model, cards_in, device, seed, n_aug=N_AUG_POS)

    # 2. Negativos dificiles (cartas Yu-Gi-Oh! fuera de galeria): scan limpio + foto real
    out_clean = embed(model, [Image.open(p) for p, _ in cards_out], inference_transform, device)
    out_photo, _ = augmented_queries(model, cards_out, device, seed + 1, n_aug=1)

    # 3. Negativos no-carta (mesas, tapetes, objetos, ruido, texto)
    nc_query = embed(model, [Image.open(p) for p in noncards], inference_transform, device)

    neg_query = torch.cat([out_clean, out_photo, nc_query], dim=0)
    neg_kind = (
        ["card_out_clean"] * len(out_clean)
        + ["card_out_photo"] * len(out_photo)
        + ["noncard"] * len(nc_query)
    )

    return {
        "pos_ref": pos_ref,
        "pos_ref_names": [n for _, n in cards_in],
        "pos_query": pos_query,
        "pos_query_names": pos_names,
        "neg_query": neg_query,
        "neg_kind": neg_kind,
        "split": split,
        "seed": seed,
        "n_aug_pos": N_AUG_POS,
    }
