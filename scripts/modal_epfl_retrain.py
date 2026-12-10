"""Modal job: extended-epoch YOLO fine-tune for EPFL terrace1, run on a Modal GPU.

Mirrors scripts/finetune_yolo.py's plain (non-QAT) training path with a longer
epoch budget, as a parallel test to the local WILDTRACK longrun retrain while
moro232's single GPU is occupied. QAT/TensorRT export is intentionally skipped
here: the only question this run answers is whether more epochs improve EPFL
recall at all, not whether the QAT-exported engine matches.

Usage (from francesco-integration/, with the Modal profile already authenticated):
    modal run scripts/modal_epfl_retrain.py
"""

import modal

app = modal.App("epfl-yolo-retrain")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "libxcb1", "libxext6", "libsm6")
    .pip_install("opencv-python-headless", "ultralytics")
    .add_local_dir("data/epfl25_YOLO_aligned", remote_path="/data/epfl25_YOLO_aligned")
    .add_local_file("models/yolo26n.pt", remote_path="/data/yolo26n.pt")
)


@app.function(image=image, gpu="A10G", timeout=4 * 3600)
def train():
    from ultralytics import YOLO

    # The uploaded data.yaml has moro232's absolute path baked in; rewrite it
    # for this container's filesystem before training.
    data_yaml = "/data/epfl25_YOLO_aligned/data.yaml"
    with open(data_yaml, "w") as f:
        f.write(
            "path: /data/epfl25_YOLO_aligned\n"
            "train: images/train\n"
            "val: images/val\n"
            "test: images/test\n"
            "names:\n"
            "  0: person\n"
        )

    model = YOLO("/data/yolo26n.pt")
    model.train(
        name="yolo_ft_epfl_modal_longrun",
        project="/tmp/training",
        data=data_yaml,
        epochs=300,
        patience=40,
        imgsz=640,
        batch=16,
        single_cls=True,
        seed=0,
    )
    with open(model.trainer.best, "rb") as f:
        return f.read()


@app.local_entrypoint()
def main():
    data = train.remote()
    out = "models/yolo_ft_epfl_modal_longrun.pt"
    with open(out, "wb") as f:
        f.write(data)
    print(f"Saved to {out}")
