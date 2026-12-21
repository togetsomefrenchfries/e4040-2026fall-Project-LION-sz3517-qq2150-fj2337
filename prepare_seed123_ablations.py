# Project contributor: Fangzhuo Jin <fj2337@columbia.edu>
# Contribution: Preparation of the two seed-123 ablation training scripts.
# Share of total project work: 33.3% (Team LION, report contribution table).

"""Create seed-123 ablation scripts without modifying existing experiments."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
JOBS = [
    ('train_ablation_no_1x1_seed42.py', 'train_ablation_no_1x1_seed123.py', 'ablation_no_1x1_seed42', 'ablation_no_1x1_seed123'),
    ('train_no_identity.py', 'train_ablation_no_identity_seed123.py', 'ablation_no_identity_seed42', 'ablation_no_identity_seed123'),
]

outputs = []
for source, target, old_result, new_result in JOBS:
    text = (ROOT / 'src' / source).read_text(encoding='utf-8-sig')
    old_output = f'results/{old_result}'
    if text.count('SEED = 42') != 1 or text.count(old_output) != 1:
        raise RuntimeError(f'Unexpected source format: {source}')
    target_path = ROOT / 'src' / target
    result_path = ROOT / 'results' / new_result
    if target_path.exists() or result_path.exists():
        raise FileExistsError(f'Refusing to overwrite {target_path} or {result_path}')
    text = text.replace('SEED = 42', 'SEED = 123', 1).replace(old_output, f'results/{new_result}', 1)
    compile(text, str(target_path), 'exec')
    outputs.append((target_path, text))

for path, text in outputs:
    path.write_text(text, encoding='utf-8')
    print(f'Created: {path.relative_to(ROOT)}')
