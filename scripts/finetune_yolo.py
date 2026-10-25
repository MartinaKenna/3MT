"""Fine-tune YOLO on a given dataset.

Fine-tune a COCO pretrained YOLO26 on a given dataset in full precision.
"""

from pathlib import Path
from argparse import ArgumentParser
from ultralytics import YOLO
import shutil

def parse_args():
    parser = ArgumentParser(description='Finetune YOLO on pedestrian dataset')
    parser.add_argument('--dataset', type=str, default='data/wildtrack_YOLO/data.yaml')
    parser.add_argument('--yolo-model', type=str, default='models/yolo26n.pt')
    parser.add_argument('--model-name', type=str, default='yolo_ft_wildtrack')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=8)
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args() 
    project = str(Path('output/training').resolve())
    
    model = YOLO(args.yolo_model)
    model.train(
        name=args.model_name,
        project=project,
        data=args.dataset,
        epochs=args.epochs,
        patience=args.patience,
        imgsz=args.imgsz,
        batch=args.batch,
        single_cls=True,
        seed=0,
    )

    best = YOLO(model.trainer.best)
    best.val(
        data=args.dataset, 
        split='test',
        name=f'{args.model_name}_test',
        project=project,
    )

    # Copy best weights to models folder
    best_path = Path('models') / (args.model_name + '.pt')
    shutil.copy(
        Path(model.trainer.best),
        best_path
    )
    print(f'Best weights copied to {best_path}.') 
