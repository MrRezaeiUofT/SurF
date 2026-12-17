import json
import math
import os
import shlex

dataset = "stackoverflow"  # "amazon", "taobao", "bms", "yoochoose", "dianping", "meituan"
hp_dir = f"/project/6101781/tejasb/foundation_modeling/amortized_hp_opt_glq_finetune_v2/{dataset}"
# hp_dir = f"/project/6101781/tejasb/foundation_modeling/amortized_hp_opt_glq_v2"
eval_metric = "objective_one_step_test_rmse"

all_trials_path = os.path.join(hp_dir, 'all_trials.json')

if not os.path.exists(all_trials_path):
    raise FileNotFoundError(
        f'all_trials.json not found at {all_trials_path}. '
        'Run pretrain HP tuning first or set PRETRAIN_HP_DIR correctly.'
    )

with open(all_trials_path, 'r') as f:
    trials = json.load(f)

if not trials:
    raise RuntimeError('No trials found in pretrain all_trials.json')

finite_trials = [
    t for t in trials
    if isinstance(t.get(eval_metric), (int, float)) and math.isfinite(t[eval_metric])
]
if not finite_trials:
    raise RuntimeError(f'No finite {eval_metric} found in pretrain trials')

best = min(finite_trials, key=lambda t: t[eval_metric])
trial_num = int(best['trial_number'])
trial_dir = os.path.join(hp_dir, f'trial_{trial_num}')
best_ckpt = os.path.join(trial_dir, f'finetuned_{dataset}.pth')
# best_ckpt = os.path.join(trial_dir, f'best_model.pth')
trial_result = os.path.join(trial_dir, 'trial_result.json')

if not os.path.exists(best_ckpt):
    raise FileNotFoundError(f'Best pretrained checkpoint missing: {best_ckpt}')
if not os.path.exists(trial_result):
    raise FileNotFoundError(f'Best trial result missing: {trial_result}')

print(f'BEST_TRIAL={trial_num}')
print(f'BEST_PRETRAIN_CKPT={shlex.quote(best_ckpt)}')
print(f'BEST_PRETRAIN_TRIAL_RESULT={shlex.quote(trial_result)}')

