"""Fine-tune YOLO on a given dataset with QAT at given precision."""

import warnings
warnings.filterwarnings("ignore", message="Cannot find transformers package")

from pathlib import Path
from argparse import ArgumentParser
from ultralytics import YOLO
import shutil

def parse_args():
    parser = ArgumentParser(description='Finetune YOLO on pedestrian dataset')
    parser.add_argument('--dataset', type=str, default='data/wildtrack_YOLO/data.yaml')
    parser.add_argument('--yolo-model', type=str, default='models/yolo26n.pt')
    parser.add_argument('--model-name', type=str, default='yolo_ft_wildtrack_qat')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--quantize', type=int, default=8)
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args() 
    project = str(Path('output/training').resolve())
    
    # Train QAT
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
        quantize=args.quantize,
    )

    # Copy best checkpoint to models folder
    best_path = Path('models') / (args.model_name + '.pt')
    shutil.copy(
        Path(model.trainer.best),
        best_path
    )
    print(f'Best QAT weights copied to {best_path}.') 

    # Evaluate best checkpoint
    best = YOLO(best_path)
    best.val(
        data=args.dataset, 
        split='test',
        name=f'{args.model_name}_test',
        project=project,
    )

    # Export best checkpoint into quantized model
    print('Exporting model...')
    quantized_path = best.export(
        format='engine',
        quantize=args.quantize,
        imgsz=args.imgsz,
    )
    print(f'Quantized model exported at: {quantized_path}')

    # Evaluate quantized model
    quantized_model = YOLO(quantized_path)
    quantized_model.val(
        data=args.dataset, 
        split='test',
        name=f'{args.model_name}_test_quantized',
        project=project,
        batch=1,
    )
