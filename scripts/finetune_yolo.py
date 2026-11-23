"""Fine-tune YOLO on a given dataset, optionally with QAT.

Fine-tune a COCO pretrained YOLO26 on a given dataset.
With --qat, INT8 fake-quantization is inserted and the model is fine-tuned through it.
The best checkpoint is then exported to an INT8 TensorRT engine, which is evaluated too.
The QAT model is saved with the suffix _qat.
"""

import warnings
warnings.filterwarnings("ignore", message="Cannot find transformers package")

import logging
from pathlib import Path
from argparse import ArgumentParser
from ultralytics import YOLO
import shutil

log = logging.getLogger(__name__)

def parse_args():
    parser = ArgumentParser(description='Finetune YOLO on pedestrian dataset')
    parser.add_argument('--dataset', type=str, default='data/wildtrack_YOLO/data.yaml')
    parser.add_argument('--yolo-model', type=str, default='models/yolo26n.pt')
    parser.add_argument('--model-name', type=str, default='yolo_ft_wildtrack')
    parser.add_argument('--qat', action='store_true', help='fine-tune through INT8 fake-quantization')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=8)
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    logging.basicConfig(level=logging.WARNING, format='%(asctime)s %(levelname)s %(message)s')
    log.setLevel(logging.INFO)
    project = str(Path('output/training').resolve())
    model_name = args.model_name + ('_qat' if args.qat else '')

    model = YOLO(args.yolo_model)
    model.train(
        name=model_name,
        project=project,
        data=args.dataset,
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        single_cls=True,
        seed=0,
        quantize=8 if args.qat else None,
    )

    # Copy best checkpoint to models folder
    best_path = Path('models') / (model_name + '.pt')
    shutil.copy(
        Path(model.trainer.best),
        best_path
    )
    log.info('Best weights copied to %s', best_path)

    # Evaluate best checkpoint
    best = YOLO(best_path)
    best.val(
        data=args.dataset,
        split='test',
        name=f'{model_name}_test',
        project=project,
    )

    if args.qat:
        # Export best checkpoint into quantized model
        log.info('Exporting model')
        quantized_path = best.export(
            format='engine',
            quantize=8,
            imgsz=args.imgsz,
        )
        log.info('Quantized model exported at %s', quantized_path)

        # Evaluate quantized model
        quantized_model = YOLO(quantized_path)
        quantized_model.val(
            data=args.dataset,
            split='test',
            name=f'{model_name}_test_quantized',
            project=project,
            batch=1,
        )
