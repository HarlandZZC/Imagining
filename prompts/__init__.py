from pathlib import Path

HERE = Path(__file__).parent
TRAINING = (HERE / 'training.txt').read_text(encoding='utf-8').rstrip('\n')
INFERENCE = (HERE / 'inference.txt').read_text(encoding='utf-8').rstrip('\n')
