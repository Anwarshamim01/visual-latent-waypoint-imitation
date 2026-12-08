# Visual Latent Forecasting for Language-Conditioned Aerial Waypoint Imitation

Anwar Shamim and Jeffrin Sam

Does predicting a future visual embedding improve short-horizon waypoint imitation? We study this question on UAV-Flow with a policy that takes four onboard RGB frames, a natural-language instruction, and recent motion. It predicts five waypoints over a nominal one-second horizon. Each waypoint specifies position and yaw relative to the current heading frame.

## Method

~~~mermaid
flowchart TD
    V["Four RGB frames"] --> E["Frozen V-JEPA 2.1"]
    E --> C["Qwen2.5-0.5B with LoRA"]
    L["Instruction"] --> C
    S["Observed motion"] --> C
    C --> A["Coarse waypoints"]
    C --> F["Terminal visual latent forecast"]
    A --> F
    F --> R["Waypoint refinement"]
    C --> R
    A --> R
    R --> Y["Five position-and-yaw waypoints"]
~~~

Training supervises the latent predictor with the demonstrated waypoints and the frozen embedding at the last future frame. The policy forecasts from its own coarse waypoints when it refines its prediction. The study varies access to the forecast and latent supervision separately.

## Matched evaluation on UAV-Flow

Evaluation uses 43,784 prediction windows from 3,448 held-out episodes. Splits are grouped by recording day. The learned-policy entries give the mean and standard deviation across three matched runs.

| Method | Translation ADE (m) ↓ | Yaw MAE (°) ↓ |
| --- | ---: | ---: |
| Constant-rate extrapolation, logged timing | 0.1424 | 0.5284 |
| Validation-tuned extrapolation | 0.1426 | **0.4717** |
| Current-feature control | 0.1145 ± 0.0005 | 0.5262 ± 0.0209 |
| Full model | 0.1144 ± 0.0011 | 0.5292 ± 0.0170 |

The full model lowers translation ADE by 19.6% relative to constant-rate extrapolation with logged timing. The 95% recording-day bootstrap interval for its translation ADE difference from the current-feature control is [−0.0003, +0.0003] m. With demonstrated waypoints as input, latent prediction lowers terminal embedding MSE by 1.33% to 4.57% relative to feature persistence. All results measure offline prediction from recorded observations.

Across the six variants trained with seed 42, direct imitation yields 0.1131 m ADE. The full model yields 0.1158 m in that comparison.

## Reproduce the study

### Kaggle

1. Upload [Waypoint_Imitation_Kaggle.ipynb](Waypoint_Imitation_Kaggle.ipynb) and enable a GPU and Internet. Run with `STAGE = "prepare"` to construct the frozen feature cache. The notebook uses `/kaggle/temp` for raw data and model downloads.
2. Save the preparation output and attach it to the study session. Set `STAGE = "study"`. Set `SMOKE = True` for a one-epoch check on ten episodes.
3. If a session pauses, save its working output and attach it to the next session. Keep the feature cache attached. Use `FEATURES` and `PREVIOUS` to select inputs when multiple snapshots are available.

### Command line

Use Python 3.11 or later with CUDA PyTorch, TorchVision, and Git installed.

~~~bash
python -m pip install -r requirements.txt
python run_waypoint_study.py prepare --output outputs/features --scratch scratch
python run_waypoint_study.py study --features outputs/features --output outputs/study --scratch scratch
~~~

The study trains six variants at seed 42. It repeats the full model and current-feature control at seeds 43 and 44. Each run uses 20 epochs and 512 windows per full optimizer update. Use `--seed 42 --variants full` to run one configuration. Use `--previous` to restore a saved output with the same environment and study settings.

Regenerate the figures and LaTeX tables from the completed report archives. Pass the archives together if the study ran in separate jobs.

~~~bash
python reproduce_results.py outputs/study/ablation_reports.zip --paper outputs/paper
~~~

[Policy and loss](waypoint_imitation/model.py) · [Data preparation](waypoint_imitation/data.py) · [Study runner](waypoint_imitation/closeout.py)

## Citation

~~~bibtex
@unpublished{shamim2026visual,
  title  = {Visual Latent Forecasting for Language-Conditioned Aerial Waypoint Imitation},
  author = {Shamim, Anwar and Sam, Jeffrin},
  year   = {2026},
  note   = {Preprint}
}
~~~

[UAV-Flow data](https://huggingface.co/datasets/wangxiangyu0814/UAV-Flow) · [V-JEPA 2.1](https://github.com/facebookresearch/vjepa2) · [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B)
