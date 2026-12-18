# HiRP · ICLR 2027

**Hierarchical Response Preservation for Continual Adaptation of Zero-Shot Graph–Text Models**

Haopeng Zhang, Yuhan Wang, Yubing Su, Yingxin Chen, Xiao Wang, Ruijie Wang, Jianxin Li  
Beihang University · [Project page](https://pppphop.github.io/HiRP-ICLR2027/) · [Paper](https://arxiv.org/abs/2609.33607) · [OpenReview](https://openreview.net/forum?id=MSbtARE3Xf)

When new classes arrive, an old example can lose its prediction even if the ranking among old classes stays unchanged. HiRP preserves the probability of each old class and the **total** probability of new classes on unlabeled support features. The model can still learn to distinguish the new classes from one another.

![Frozen graph and text encoders, hierarchical response and constrained update](figures/overview.png)

This repository contains the GraphCLIP implementation of HiRP, the paper's class schedules, and evaluation for continual classification and zero-shot transfer. The other backbones and baseline training code are outside this release.

## Start with Cora and CiteSeer

Run commands from the HiRP repository root. Install [PyTorch](https://pytorch.org/get-started/locally/) for your device first. The paper used Python 3.10, PyTorch 2.2.2, CUDA 12.1, PyG 2.7.0 and Transformers 4.44.2. Training and evaluation from cached features require only PyTorch.

```bash
python -m pip install -r requirements.txt
git clone https://github.com/ZhuYun97/GraphCLIP.git ../GraphCLIP
git -C ../GraphCLIP checkout ce0ace8bced4d7de5fada250c0402cfa9fa632c2
```

Download the [GraphCLIP checkpoint](https://drive.google.com/file/d/178RikDLXPy-4eMGDhG5V6RzmlJhp-8fy/view?usp=sharing) and place the extracted state dict at `../GraphCLIP/checkpoints/pretrained_graphclip.pt`. The upstream checkout includes both processed graphs and the CiteSeer ego graphs. For Cora, the loader constructs three-hop neighborhoods if the JSON file is absent. The first run fetches the MiniLM configuration and tokenizer. Both encoders' weights come from GraphCLIP.

```bash
python prepare.py --root ../GraphCLIP --datasets cora citeseer
python train.py --stream whole4 --tasks 2 --seed 88 --output runs/two_tasks
python evaluate.py runs/two_tasks/whole4/seed88/readouts.pt
```

This example stops after two tasks. The main table uses complete streams. Use `--device cpu` for CPU execution, or reduce `prepare.py --batch-size` from 64 if GPU memory is limited.

## Full streams

| Stream | Class schedule | Graphs | Tasks | Classes |
| --- | --- | ---: | ---: | ---: |
| `whole4` | [One task per graph](protocols/whole4_primary.tsv) | 4 | 4 | 35 |
| `global10` | [Multiple tasks per graph](protocols/grouped10_seed88.tsv) | 4 | 10 | 35 |
| `whole6` | [Two additional graphs](protocols/whole6_seed88.tsv) | 6 | 6 | 53 |

### Four-graph streams

Add [WikiCS](https://drive.google.com/file/d/1vOo_Iql19Eccgr8t6H70AYIvxwu87846/view?usp=sharing) and [Photo](https://drive.google.com/file/d/1qFMixgszCODpo7e7syhucUjKYr75T8cx/view?usp=sharing) to the same GraphCLIP checkout. Use the [upstream data instructions](https://github.com/ZhuYun97/GraphCLIP#2-datasets) and its environment to generate target JSON files. The commands below follow the [GraphCLIP sampling script](https://github.com/ZhuYun97/GraphCLIP/blob/ce0ace8bced4d7de5fada250c0402cfa9fa632c2/gen_target_subg.sh).

```bash
cd ../GraphCLIP
python gen_target_subg.py --dataset wikics --sampler rw --walk_steps 64
python gen_target_subg.py --dataset photo --sampler rw --walk_steps 256
cd -
```

For each dataset, the loader reads `processed_data/<name>.pt` and `target_data/<name>.json`. The JSON contains one edge list per root node in node ID order. Reuse the same JSON across seeds. New random walks can change the neighborhoods and the results.

```bash
python prepare.py --root ../GraphCLIP
for stream in whole4 global10; do
  for seed in 88 89 90 91 92; do
    python train.py --stream "$stream" --seed "$seed"
    python evaluate.py "runs/$stream/seed$seed/readouts.pt"
  done
done
```

Both streams use identical graph features and class descriptions. Each call to `prepare.py` writes the pretrained readout and class banks to `cache/graphclip.pt` and encodes the requested graphs. Training uses only the current task's training labels. Each saved checkpoint contains the initial and subsequent readouts, the final text bank and the logit scale. Evaluation restricts the candidate bank to classes introduced by each stage. No task identity is given to the classifier.

### Six-graph stream

The last two tasks require prepared Sports-Fitness and Actor features. The original external graph shards and exact split IDs for these two datasets are not included. [Dataset counts](protocols/external_dataset_identity.json) and [class IDs](protocols/classes_whole6_seed88.tsv) describe the expected inputs.

For each of `sports_fitness` and `actor_hetgb`, provide `cache/<name>/{train,validation,test}.pt`. Each file contains a dictionary saved with `torch.save` with two tensors, `h` (float32, N × 2048 before the readout, without a bias column) and `y` (int64, N local class IDs). Use the same frozen checkpoint for all graphs. After preparing the four common graph caches, run

```bash
python train.py --stream whole6 --seed 88
python evaluate.py runs/whole6/seed88/readouts.pt
```

### Zero-shot transfer

For [History](https://drive.google.com/file/d/1zAlK6BdQy0YmwPu9M5GXbImLrDQS4BON/view?usp=sharing), [Computer](https://drive.google.com/file/d/1487we3C9AJryvAMCCH0W7YA0nXFQ1H8o/view?usp=sharing) and [Instagram](https://drive.google.com/file/d/1c9ZkdHyDHKaInGnmXlLGjYIPeTY-njF7/view?usp=sharing), prepare the same two input files per graph. Use the upstream random-walk commands with 32, 256 and 256 steps respectively.

```bash
python prepare.py --root ../GraphCLIP --datasets history computer instagram
python evaluate.py runs/global10/seed88/readouts.pt --zero-shot history computer instagram
```

The evaluator uses each held-out graph's full text bank and test nodes. The first value in each zero-shot trajectory is pretrained accuracy. Subsequent values follow the task sequence. These domains never supply training examples or support rows.

## Reported results

Paper means and sample standard deviations over seeds 88–92 with fixed class order and splits.

| Stream | FA (%) | AA (%) | Signed AF (pp) |
| --- | ---: | ---: | ---: |
| Four graphs, four tasks | 80.05 ± 0.15 | 71.19 ± 0.22 | −8.51 ± 0.36 |
| Six graphs, six tasks | 87.27 ± 0.44 | 73.45 ± 0.40 | −6.11 ± 0.44 |
| Four graphs, ten tasks | 75.30 ± 0.31 | 69.60 ± 0.49 | −14.88 ± 0.30 |

`evaluate.py` writes `test.json` beside the checkpoint, or `validation.json` with `--split validation`. FA weights nodes equally and AA weights tasks equally. Signed AF averages the change from acquisition to the final checkpoint over all earlier tasks. Scores nearer zero indicate less forgetting when AF is negative.

## Implementation

- [hirp.py](hirp.py) implements the source-balanced hierarchical KL, matrix-free Fisher solve, tangent correction and the two nonlinear KL checks. The default step radius is 0.002 and task radius is 0.1. Training uses three epochs per task, batches of 16 and label smoothing of 0.2.
- [graphclip.py](graphclip.py) and [prepare.py](prepare.py) extract frozen graph and text features. The graph encoder concatenates mean-pooled and center-node features before the shared projection.
- [protocol.py](protocol.py) maps dataset labels into the global class order and appends the bias coordinate. [protocols/](protocols/) records label prompts, schedules, split indices and the identities of the external reference graphs.
- [reference.pt](protocols/reference.pt) contains only the 512 unlabeled support rows used to initialize the paper runs, 256 each from arXiv-2023 and PubMed. The 2049 columns include the bias coordinate. Each augmented row is scaled by a positive scalar, which leaves normalized predictions unchanged. Subsequent support comes from training features without labels, with a total cap of 1024 rows.

## Citation

```bibtex
@inproceedings{zhang2027hirp,
  title = {Hierarchical Response Preservation for Continual Adaptation of Zero-Shot Graph--Text Models},
  author = {Zhang, Haopeng and Wang, Yuhan and Su, Yubing and Chen, Yingxin and Wang, Xiao and Wang, Ruijie and Li, Jianxin},
  booktitle = {International Conference on Learning Representations},
  year = {2027},
  url = {https://openreview.net/forum?id=MSbtARE3Xf}
}
```

The frozen encoder follows [GraphCLIP](https://github.com/ZhuYun97/GraphCLIP) by Zhu et al. We thank the authors for releasing their checkpoint and graph data.
