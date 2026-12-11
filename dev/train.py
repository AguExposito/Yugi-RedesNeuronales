"""Entrenamiento de la red siamesa con Triplet Loss + validacion por epoca.

Implementa el ciclo de entrenamiento y validacion visto en la materia:
- Loop ``model.train()`` -> forward -> loss -> ``zero_grad`` -> ``backward`` ->
  ``step`` (``U1/1 Regresion_Lineal_1.ipynb``, ``U1/3 Regresion_Softmax_1.ipynb``,
  ``FCC 01``).
- Evaluacion al final de cada epoca con ``model.eval()`` + ``torch.no_grad()``
  sobre el conjunto de VALIDACION de identidades no vistas en entrenamiento
  (``U1/8 Evaluacion de los Modelos.ipynb`` y ``U1/9 Seleccion de Modelos.ipynb``),
  monitoreando ``Val Loss`` y ``Val Top-1 / Top-5`` para detectar overfitting o
  underfitting con metricas estandar del curso.
- Batch-hard mining: dentro de cada mini-lote elige para cada ancla la carta
  distinta mas cercana en el espacio de embeddings (``GuiaEstudio/06_YuGiOh_Triplet.md``).

Uso:
    python dev/train.py --epochs 12 --batch-size 32 --workers 0
"""

import argparse
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader

from dataset import TripletYugiDataset
from eval_data import eval_sets_available, load_cards
from model import EmbeddingNet
from threshold import l2_distances
from transforms import inference_transform, train_transform

PROJECT_DIR = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_DIR / "artifacts"


def batch_hard_triplet_loss(emb_a: torch.Tensor, emb_p: torch.Tensor,
                            labels: torch.Tensor, margin: float) -> torch.Tensor:
    """Triplet Margin Loss con la negativa mas dificil del lote (batch-hard).

    emb_a / emb_p: embeddings L2-normalizados de dos vistas [B, D].
    labels: etiqueta entera de cada carta [B].

    Para cada ancla i:
      - positiva = emb_p[i] (otra vista augmentada de la misma carta),
      - negativa = la emb_p[j] de OTRA carta (labels[j] != labels[i]) con menor
        distancia Euclidiana L2 a emb_a[i].

    Formula (GuiaEstudio/06_YuGiOh_Triplet.md):
        L = promedio( max(0, d(A, P) - d(A, N) + margin) )
    """
    dist_ap_matrix = l2_distances(emb_a, emb_p)  # [B, B]
    dist_ap = dist_ap_matrix.diag()

    neg_mask = labels.unsqueeze(0) != labels.unsqueeze(1)  # [B, B]
    dist_an_candidates = dist_ap_matrix.clone()
    dist_an_candidates[~neg_mask] = float("inf")
    dist_an, _ = dist_an_candidates.min(dim=1)

    valid = torch.isfinite(dist_an)
    if not valid.any():
        return emb_a.new_tensor(0.0)

    per_sample = torch.clamp(dist_ap[valid] - dist_an[valid] + margin, min=0.0)
    return per_sample.mean()


@torch.no_grad()
def evaluate_validation(model: EmbeddingNet, device: torch.device,
                        margin: float) -> dict | None:
    """Evalua Val Loss y Top-1/Top-5 sobre identidades de validacion no vistas.

    Sigue el patron model.eval() + torch.no_grad() de U1/Copia de L1.ipynb y
    FCC 01 para medir generalizacion sin actualizar pesos ni BatchNorm.
    """
    if not eval_sets_available():
        return None

    val_cards = load_cards("val", "in")
    if len(val_cards) < 2:
        return None

    model.eval()
    pils = [Image.open(p).convert("RGB") for p, _ in val_cards]
    labels = torch.arange(len(pils), device=device)

    # Referencias limpias (galeria de validacion) y vistas tipo foto real
    ref_tensors = torch.stack([inference_transform(im) for im in pils]).to(device)
    q1_tensors = torch.stack([train_transform(im) for im in pils]).to(device)
    q2_tensors = torch.stack([train_transform(im) for im in pils]).to(device)

    emb_ref = model(ref_tensors)
    emb_q1 = model(q1_tensors)
    emb_q2 = model(q2_tensors)

    val_loss = float(batch_hard_triplet_loss(emb_q1, emb_q2, labels, margin).item())

    # Retrieval Top-1 y Top-5 de las consultas augmentadas contra referencias limpias
    dists = l2_distances(emb_q1, emb_ref)
    k = min(5, len(pils))
    topk_idx = dists.topk(k=k, largest=False, dim=1).indices
    top1 = float((topk_idx[:, 0] == labels).float().mean().item())
    top5 = float((topk_idx == labels.unsqueeze(1)).any(dim=1).float().mean().item())

    return {"val_loss": val_loss, "val_top1": top1, "val_top5": top5}


def train(model, loader, optimizer, device, epochs, margin) -> list[dict]:
    """Ciclo de entrenamiento con monitoreo de validacion por epoca."""
    history = []

    for epoch in range(1, epochs + 1):
        # model.train(): BatchNorm usa estadisticas del lote (U2/2) y Dropout activo (U1/10).
        model.train()
        running_loss = 0.0
        n_batches = 0

        for batch_idx, (view1, view2, labels) in enumerate(loader):
            view1 = view1.to(device)
            view2 = view2.to(device)
            labels = labels.to(device)

            # Red siamesa: misma red y mismos pesos aplicados a ambas vistas.
            emb_a = model(view1)
            emb_p = model(view2)

            loss = batch_hard_triplet_loss(emb_a, emb_p, labels, margin)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            n_batches += 1
            if (batch_idx + 1) % 20 == 0:
                print(f"  epoca {epoch} | lote {batch_idx + 1}/{len(loader)} "
                      f"| train_loss {loss.item():.4f}", flush=True)

        train_loss = running_loss / max(n_batches, 1)
        val_stats = evaluate_validation(model, device, margin)

        row = {"epoch": epoch, "train_loss": round(train_loss, 4)}
        if val_stats is not None:
            row.update({
                "val_loss": round(val_stats["val_loss"], 4),
                "val_top1": round(val_stats["val_top1"], 4),
                "val_top5": round(val_stats["val_top5"], 4),
            })
            print(
                f"Epoca {epoch}/{epochs} | train_loss: {train_loss:.4f} | "
                f"val_loss: {val_stats['val_loss']:.4f} | "
                f"val_top1: {100*val_stats['val_top1']:.1f}% | "
                f"val_top5: {100*val_stats['val_top5']:.1f}%",
                flush=True,
            )
        else:
            print(f"Epoca {epoch}/{epochs} | train_loss: {train_loss:.4f}", flush=True)

        history.append(row)

    return history


def main():
    parser = argparse.ArgumentParser(description="Entrena la red siamesa Yu-Gi-Oh!")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--margin", type=float, default=0.3,
                        help="Margen de Triplet Loss sobre embeddings L2-normalizados")
    parser.add_argument("--freeze-backbone", action="store_true",
                        help="Congela la ResNet-18 entrenando solo la capa lineal final")
    parser.add_argument("--workers", type=int, default=2,
                        help="Procesos paralelos del DataLoader")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Entrenando en: {device}", flush=True)

    dataset = TripletYugiDataset(transform=train_transform)
    print(f"Dataset de entrenamiento: {len(dataset)} imagenes", flush=True)

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.workers, drop_last=True,
                        pin_memory=(device.type == "cuda"))

    model = EmbeddingNet(embedding_dim=args.embedding_dim, pretrained=True,
                         freeze_backbone=args.freeze_backbone).to(device)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=1e-5,
    )

    history = train(model, loader, optimizer, device, args.epochs, args.margin)

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    checkpoint_path = ARTIFACTS_DIR / "model.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "embedding_dim": args.embedding_dim,
        "freeze_backbone": args.freeze_backbone,
        "margin": args.margin,
        "history": history,
    }, checkpoint_path)
    print(f"Modelo guardado en {checkpoint_path}")


if __name__ == "__main__":
    main()
