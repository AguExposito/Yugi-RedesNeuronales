"""Construye la galeria de embeddings y calibra DINAMICAMENTE el umbral tau.

Enfoque corregido (feedback del profesor + U1/8, U1/9 y FCC 02 Sec. 9):
- La galeria es la base de referencia [N, 128] de embeddings L2-normalizados
  calculados con ``inference_transform`` (determinista).
- El umbral ``distance_threshold`` sirve para decidir si una imagen consultada
  PERTENECE a la galeria (es una carta conocida, ``d_min <= tau``) o NO (no es
  una carta o es una carta desconocida fuera de la galeria, ``d_min > tau``).
- Se calibra EXCLUSIVAMENTE sobre el conjunto de VALIDACION de
  ``data/eval_sets/`` (generado por ``dev/build_eval_sets.py``), compuesto por
  identidades que NO estuvieron en el entrenamiento de ``model.pt``:
    * Positivos (y=1): fotos simuladas (``train_transform``) de cartas nuevas
      incorporadas como embeddings en la galeria de validacion.
    * Negativos (y=0): cartas de Yu-Gi-Oh! fuera de la galeria (scan limpio +
      foto simulada) e imagenes no-carta (recortes reales de mesa/tapete +
      patrones sinteticos).
- Para cada consulta se mide UNICAMENTE ``d_min`` contra la galeria (sin usar la
  etiqueta verdadera ni comparar Top-1 vs Top-2), y se elige dinamicamente el
  ``tau*`` que maximiza el F1-score binario en validacion.
- Ademas guarda ``artifacts/val_calibration_cache.pt`` para que el backend pueda
  recalibrar ``tau*`` en milisegundos cuando se agregan o promedian cartas.

Uso:
    python dev/build_gallery.py
"""

from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import CardImageDataset
from eval_data import build_split, eval_sets_available
from model import EmbeddingNet
from threshold import calibrate_from_cache
from transforms import inference_transform

PROJECT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"
VAL_SEED = 100


def main():
    if not eval_sets_available():
        raise FileNotFoundError(
            "No se encontro data/eval_sets/eval_cards.json. "
            "Ejecutar primero: python dev/build_eval_sets.py"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Cargar modelo entrenado en modo evaluacion (U1/8, BatchNorm fijo U2/2).
    checkpoint = torch.load(ARTIFACTS_DIR / "model.pt", map_location=device,
                            weights_only=False)
    model = EmbeddingNet(embedding_dim=checkpoint["embedding_dim"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()

    # 2. Calcular embeddings L2-normalizados de las cartas de la galeria base.
    dataset = CardImageDataset(transform=inference_transform)
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=0)
    print(f"Calculando embeddings de {len(dataset)} cartas en {device}...")

    embeddings, ids, names = [], [], []
    with torch.no_grad():
        for batch_imgs, batch_ids, batch_names in loader:
            emb = model(batch_imgs.to(device))
            embeddings.append(emb.cpu())
            ids.extend(batch_ids)
            names.extend(batch_names)

    gallery = torch.cat(embeddings, dim=0)

    # 3. Extraer embeddings de VALIDACION (cartas fuera del entrenamiento + no-cartas).
    print("Extrayendo embeddings del conjunto de VALIDACION (fuera de train)...")
    val_cache = build_split(model, split="val", device=device, seed=VAL_SEED)

    # 4. Calibracion dinamica de tau* maximizando F1 sobre d_min en validacion.
    threshold, calib_info, _ = calibrate_from_cache(gallery, val_cache)
    m = calib_info["validation_metrics"]
    print(
        f"Calibracion dinamica en VALIDACION -> tau* = {threshold:.4f} | "
        f"F1={100*m['f1']:.2f}% | Precision={100*m['precision']:.2f}% | "
        f"Recall={100*m['recall']:.2f}% | FAR={100*m['fpr_far']:.2f}% | "
        f"FRR={100*m['fnr_frr']:.2f}% (TP={m['TP']}, FP={m['FP']}, TN={m['TN']}, FN={m['FN']})"
    )
    for kind, stats in calib_info["rejection_by_negative_type"].items():
        print(
            f"  Rechazo val [{kind}]: {100*stats['rejection_rate']:.1f}% "
            f"({stats['rejected']}/{stats['total']}) | d_min media={stats['mean_d_min']:.4f}"
        )

    # 5. Guardar cache de validacion (para recalibracion en vivo) y galeria final.
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    cache_path = ARTIFACTS_DIR / "val_calibration_cache.pt"
    torch.save(val_cache, cache_path)

    out_path = ARTIFACTS_DIR / "gallery.pt"
    torch.save({
        "embeddings": gallery,
        "ids": ids,
        "names": names,
        "distance_threshold": threshold,
        "threshold_calibration": calib_info,
    }, out_path)
    print(f"Cache de calibracion guardado en {cache_path}")
    print(f"Galeria guardada en {out_path} ({gallery.shape[0]} cartas, "
          f"dim {gallery.shape[1]}, threshold={threshold:.4f})")


if __name__ == "__main__":
    main()
