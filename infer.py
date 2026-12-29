"""Apply a frozen research ensemble to a supported 2D image; never a clinical diagnosis."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from brain_mri import LABELS, load_model, sha256, transform, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image")
    parser.add_argument("--selection", required=True)
    parser.add_argument("--checkpoint-root", help="Override base directory when moving Kaggle artifacts")
    parser.add_argument("--out", default="research_prediction.json")
    args = parser.parse_args()
    plan = json.loads(Path(args.selection).read_text())
    if plan["labels"] != LABELS:
        raise ValueError("Wrong label order")
    with Image.open(args.image) as source:
        if min(source.size) < 32 or source.width * source.height > 25_000_000:
            raise ValueError("Unsupported image dimensions")
        image = ImageOps.exif_transpose(source).convert("RGB")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    combined = np.zeros(4)
    for spec in plan["members"]:
        path = Path(spec["checkpoint"])
        if args.checkpoint_root:
            # Standard exported layout: <root>/runs/<model>/best.pt
            path = Path(args.checkpoint_root) / "runs" / path.parent.name / path.name
        if sha256(path) != spec["sha256"]:
            raise ValueError("Checkpoint hash mismatch")
        model, ck = load_model(path, device)
        cfg = ck["config"]
        tf = transform(cfg["size"], cfg["mean"], cfg["std"], robust=cfg.get("robust", False))
        x = tf(image).unsqueeze(0).to(device)
        with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
            p = model(x).float().softmax(1)
            if spec["flip"]:
                p = (p + model(x.flip(-1)).float().softmax(1)) / 2
        combined += spec["weight"] * p[0].cpu().numpy()
        del model
    if not np.isfinite(combined).all() or not np.isclose(combined.sum(), 1., atol=1e-5):
        raise ValueError("Invalid ensemble scores")
    result = dict(status="expert_review_required",
                  research_label=LABELS[int(combined.argmax())],
                  scores={label: float(combined[i]) for i, label in enumerate(LABELS)},
                  image_sha256=sha256(args.image),
                  requires_expert_review=True,
                  warning="Research classifier for four labels on 2D MRI benchmark images. Scores are not calibrated clinical probabilities. High confidence does not establish that the image is supported or that disease is absent. No validated out-of-distribution detector, DICOM support, patient diagnosis, or universal brain-disease coverage.")
    if result["research_label"] == "notumor":
        result["research_label"] = None
        result["warning"] = "Tumor cannot be ruled out. " + result["warning"]
    write_json(args.out, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
