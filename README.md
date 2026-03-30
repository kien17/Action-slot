# Action-slot (TACO 20-class Action Setup)

This README is a minimal working guide for the modified Action-slot code in this workspace. The target is TACO dataset with action-centric labels only (20 classes) and allocated slot mode.

## 1. Environment

1. Activate conda env:
   ```bash
   conda activate quankien
   ```
2. Install dependencies:
   ```bash
   cd /network-volume/quankien/Action-slot
   pip install -r requirements.txt
   ```

## 2. Data

TACO dataset path in this setup:
- `/home/jovyan/data/taco_dataset`

Put all extracted data there. In queries below, use `--root /home/jovyan/data/taco_dataset`.

## 3. Model config

- `--model_name action_slot`
- `--backbone x3d`
- `--allocated_slot` (important for 20-action mode)
- `--num_slots 20` (or set in code to 20 via `TACO` and `ACTION_SLOT` changes)
- `--seq_len 16` is default input length
- `--channel 256` recommended

## 4. Training command

```bash
cd /network-volume/quankien/Action-slot/scripts
python train_taco.py \
  --dataset taco \
  --model_name action_slot \
  --backbone x3d \
  --allocated_slot \
  --root /home/jovyan/data/taco_dataset \
  --num_slots 20 \
  --batch_size 12 \
  --epochs 100 \
  --seq_len 16 \
  --channel 256 \
  --bg_slot \
  --bg_mask \
  --action_attn_weight 1 \
  --bg_attn_weight 0.5
```

## 5. Evaluation (TACO)

```bash
cd /network-volume/quankien/Action-slot/scripts
python eval_taco.py \
  --dataset taco \
  --model_name action_slot \
  --root /home/jovyan/data/taco_dataset \
  --cp [path_to_checkpoint] \
  --num_slots 20 \
  --allocated_slot \
  --bg_slot
```

## 6. Behavior changes applied (from your request)

- `TACO.get_labels` modified to output label vector size 20 (action channel only) in allocated/non-allocated paths.
- `ACTION_SLOT` now sets `self.num_slots=20` under TACO dataset.
- `train_taco.py` metrics (mAP) now use `safe_average_precision` and only 20-class downstream metrics.

## 7. What to check if things go wrong

1. Python module search: in `scripts/train_taco.py`, ensure:
   ```python
   sys.path.append('..')
   sys.path.append('.')
   ```
2. `i3d_kinetics` import: install `pytorchvideo`.
3. If mAP is NaN, ensure labels in the TACO split actually includes those 20 classes (not all zeros in a category).
4. If you see shape mismatch from BCE, verify `TACO.get_labels` outputs `agent_label` with length 20.

## 8. Logging files

- `mAP.txt` includes epoch + scalar values.
- `mAP_report.txt` includes detailed per-class 20-class reports and safe mapping.

## 9. Helpful commands

- Reset code to repo state (safe to run when you want clean start):
  ```bash
  cd /network-volume/quankien/Action-slot
  git checkout -- scripts/train_taco.py datasets/taco.py models/action_slot.py README.md
  ```

- Run quick small test:
  ```bash
  python scripts/train_taco.py --dataset taco --root /home/jovyan/data/taco_dataset --model_name action_slot --backbone x3d --allocated_slot --num_slots 20 --batch_size 1 --epochs 1 --seq_len 16 --channel 256
  ```

## 10. Citation / original code credit

This repo is adapted from the original Action-slot paper implementation. Keep upstream citation if you use this model for publication.

<sup>1</sup>National Yang Ming Chiao Tung University,  <sup>2</sup>Google

[[CVPR](https://openaccess.thecvf.com/content/CVPR2024/papers/Kung_Action-slot_Visual_Action-centric_Representations_for_Multi-label_Atomic_Activity_Recognition_in_CVPR_2024_paper.pdf)] [[arxiv](https://arxiv.org/abs/2311.17948)] [[Project Page](https://hcis-lab.github.io/Action-slot/)] [[Challenge ECCV'24](https://sites.google.com/view/road-eccv2024/challenge?authuser=0)]

This repository contains the official code for training and evaluating baselines presented in the paper.

## :fire: News
- **`2024/06/03`**: **Challenge** for the **Atomic Activity Recognition Challenge** is launched, [come win the prize](https://eval.ai/web/challenges/challenge-page/2301/overview)!
- **`2024/05/26`**: **Code** for the **Atomic Activity Recognition Challenge** is released!
- **`2024/04/12`**: **Challenge for Atomic Activity Recognition**  got accepted by **ECCV 2024**! Check more details [here](https://sites.google.com/view/road-eccv2024/home?authuser=0).
- **`2024/02/27`**: Action-slot got accepted by **CVPR 2024**!

## 🚀 Installation
Create and activate the conda environment:
   ```
   conda create --name action_slot python=3.7
   pip install -r requirements.txt
   ```

## 📦 Datasets Download

**TACO**: [[One-drive](https://nycu1-my.sharepoint.com/:f:/g/personal/ychen_m365_nycu_edu_tw/EnRg1zT7CeZGg3Ju2TIP1j8B0NB0fCpYsjGQBc0Tcf2H6w?e=FGJvTc)]

The TACO dataset consists of 13 folders of videos (scenarios), which are separated based on different maps (e.g., Town01, Town02...) in the CARLA simulator and different collecting methods (i.e., autopilot (AP), scenario runner (runner), and manual collecting [1] (i.e., interactive & non-interactive)). We use data collected in Town03 as val set and Town10HD as the test set. Please refer to the supplementary material for more dataset details.
Note that we use both train and val splits for training in our benchmark. Please also note that there's an updated number of videos in each split, train: 2753, val: 977, test: 1446.

The test set used in the paper is currently on hold. Please contact the author via hank910140@gmail dot com if the test set is needed.

**OATS** [2] [[Website](https://usa.honda-ri.com/oats)]

[1] Kung et al. "RiskBench: A Scenario-based Benchmark for Risk Identification". ICRA 2024.

[2] Agarwal and Chen "Ordered Atomic Activity for Fine-grained Interactive Traffic Scenario Understanding". ICCV 2023


## :fire::fire::fire: 3rd ROAD Challenge for Atomic Activity Recognition
We provide the script to generate .pkl prediction file on the test set for the challenge on TACO. 
Please note that 
- we use **both train_split and val_split for training**, and report the baseline performance on the val and test set.
- The dataset is sampled for 16 frames as input.
  
The script takes Action-slot as an example:
```
cd scripts/
python generate_test_results.py --split [val/test] --cp path_checkpoint --model_name action_slot --backbone x3d --bg_slot --bg_mask --allocated_slot  --root path_taco 
```
To participate in the challenge, you only need to compress the generated .pkl file with .zip format and upload it to [eval.ai platform](https://eval.ai/web/challenges/challenge-page/2301/submission).

## 🌐 Train & Evaluation on TACO

### 20-class Action-only Setting (Refined for TACO)
This configuration simplifies the original model by focusing exclusively on **action labels (20 classes)** and removing the **object label mixture (64 classes)**.

- **To activate:** Use the `--allocated_slot` flag.
- **Requirement:** Ensure `num_slots=20` is set in the command-line arguments or experiment setup to match the reduced label set.

Training
```
# Action-slot 20-class
python train_taco.py --dataset taco --root [path_to_TACO] --model_name action_slot --num_slots 20 --allocated_slot --backbone x3d --bg_slot --bg_mask --action_attn_weight 1 --bg_attn_weight 0.5

# X3D (multi-label TACO, vẫn dùng 20 class actor)
python train_taco.py --dataset taco --root [path_to_TACO] --model_name x3d --num_slots 20 --allocated_slot
```

Evaluation
```
# Action-slot
python eval_taco.py --cp [path_to_checkpoint] --root [path_to_TACO] --dataset taco --model_name action_slot --num_slots 64 --bg_slot --allocated_slot

# X3D
python eval_taco.py --root [path_to_TACO] --cp [path_to_checkpoint] --dataset taco --model_name x3d 
```

## 🌐 Train & Evaluation on OATS
```
# Action-slot
python train_oats.py --dataset oats --oats_test_split s1 --model_name action_slot --epochs 50 --num_slots 35 --bg_slot --bg_mask --action_attn_weight 0.1 --allocated_slot --bg_attn_weight 0.1 --ego_loss_weight 0

python eval_oats.py --cp [path_to_checkpoint] --dataset oats --oats_test_split s3  --root [path_to_dataset] --model_name action_slot --allocated_slot --backbone x3d --num_slots 35 --bg_slot 
```

## 🌐 Train & Evaluation on nuScenes
```
# train from scratch
python train_nuscenes.py --dataset nuscenes --root [path]/nuscenes/trainval/samples --model_name action_slot --num_slots 64 --bg_slot --bg_mask --action_attn_weight 1 --allocated_slot --bg_attn_weight 0.5 --bce_pos_weight 7

# transfer learning: TACO -> nuScenes
python train_nuscenes.py --pretrain taco --root [path]/nuscenes/trainval/samples --cp [path_to_checkpoint] --dataset nuscenes --model_name action_slot --num_slots 64 --bg_slot --bg_mask --action_attn_weight 1 --allocated_slot --bg_attn_weight 0.5 --bce_pos_weight 20 --root /media/hcis-s20/SRL/nuscenes/trainval/samples

# transfer learning: OATS -> nuScenes
python train_nuscenes.py --pretrain oats --root [path]/nuscenes/trainval/samples --cp [path_to_checkpoint] --dataset nuscenes --model_name action_slot--num_slots 64 --bg_slot --bg_mask --action_attn_weight 1 --allocated_slot --bg_attn_weight 0.5 --bce_pos_weight 15  
```

## 📊 Attention Visualization
![image](https://github.com/HCIS-Lab/Action-slot/blob/main/img/taco_attn.gif)
```
python eval_taco.py --cp [path_to_checkpoint] --plot --dataset taco --root [path_to_TACO] --model_name action_slot --num_slots 64 --bg_slot --allocated_slot --plot_threshold 0.2
```

## Citation
```
@inproceedings{kung2023action,
  title={Action-slot: Visual Action-centric Representations for Multi-label Atomic Activity Recognition in Traffic Scenes},
  author={Kung, Chi-Hsi and Lu, Shu-Wei and Tsai, Yi-Hsuan and Chen, Yi-Ting},
  journal={IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2024}
}
```

### Contact
Chi-Hsi Kung - hank910140@gmail dot com


### Acknowledgement
* Slot attention is adapted from [Discovering Object that Can Move](https://github.com/zpbao/Discovery_Obj_Move)
* DeepLabV3+ is adapted from [DeepLabV3Plus-Pytorch](https://github.com/VainF/DeepLabV3Plus-Pytorch)
* VideoMAE is adapted from [VideoMAE](https://github.com/MCG-NJU/VideoMAE?tab=readme-ov-file)


