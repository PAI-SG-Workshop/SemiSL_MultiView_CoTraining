# SemiSL_MultiView_CoTraining

**Co-Training with Barlow Twins and VICReg feature views, Crop36 (FashionLetters36) - PAI-SG SemiSL**

Part of the *Physical AI* reference series of the **Statera Working Group**. Multi-view method of the semi-supervised Wave 3
comparison in [SSL_Wave3_FL36](https://github.com/Statera-Workshop/SSL_Wave3_FL36); deep semi-supervised methods of Wave 2 in [SemiSL_Wave2_FL36](https://github.com/Statera-Workshop/SemiSL_Wave2_FL36).

## Method

Co-Training (Blum & Mitchell 1998) with two views of every crop: Barlow Twins 200 features and VICReg 200 features
(each PCA-whitened to 128 dimensions). One logistic regression per view (C 1, lbfgs). 20 rounds; in each round every
view classifier adds its 5 most confident crops per class from a random pool of 5,000 unlabeled train crops to the
shared labeled set. Test prediction = argmax of the product of the two views' probabilities.
[Unified] the pool, the PCA and the round sizes keep a run near one CPU minute.

**Common setup** (identical for the five graph / classical repositories; all methods side by side:
[SSL_Wave3_FL36](https://github.com/Statera-Workshop/SSL_Wave3_FL36)). Frozen 512-d ResNet-18 features of Crop36 (FashionLetters36 object crops, 36 classes; 26,716 train /
6,699 test) from five backbones: random init (seed 777), SimCLR / VICReg / Barlow Twins after 200 SSL epochs
([SSL_Contrastive_SimCLR](https://github.com/Statera-Workshop/SSL_Contrastive_SimCLR), [SSL_Redundancy_VICReg](https://github.com/Statera-Workshop/SSL_Redundancy_VICReg),
[SSL_Redundancy_BarlowTwins](https://github.com/Statera-Workshop/SSL_Redundancy_BarlowTwins)) and the supervised reference trained on all Crop36
labels (an upper reference, not a semi-supervised setting). BN statistics re-estimated on the train crops (labels
unused), features L2-normalised. Labeled = the crops of the labeled images of the nested image splits of
[SemiSL_Wave2_FL36](https://github.com/Statera-Workshop/SemiSL_Wave2_FL36) (1 % = 258 crops, 5 % = 1,340, 10 % = 2,653; lists in `splits/`).
The test crops are unlabeled nodes of the graph / EM (transductive); their labels are read only for the score.
Baseline: labeled-only kNN (k 10, cosine). Deterministic methods are run once; GCN, Co-Training and Tri-Training
with seeds 777 / 778 / 779 (mean, range in brackets). CPU, about one minute per run.

## Results (Crop36 test top-1)

| Method | Features | 1 % | 5 % | 10 % |
| --- | --- | --- | --- | --- |
| Co-Training | Barlow Twins 200 + VICReg 200 | 0.757 (0.005) | 0.853 (0.001) | 0.876 (0.001) |
| kNN (labeled only, k 10) | Barlow Twins 200 | 0.598 | 0.797 | 0.832 |
| GCN | Barlow Twins 200 | 0.779 (0.006) | 0.865 (0.003) | 0.874 (0.001) |
| kNN (labeled only, k 10) | VICReg 200 | 0.605 | 0.807 | 0.850 |
| GCN | VICReg 200 | 0.794 (0.012) | 0.874 (0.003) | 0.886 (0.002) |

Co-Training gains +0.15 to +0.16 over kNN at 1 % labels and +0.03 to +0.04 at 10 %, but stays below a GCN on a
single view at 1 % (0.757 vs 0.779 / 0.794) - presumably because the two SSL views come from the same images and
similar objectives, so their errors are not as independent as Co-Training assumes.

## Run

```bash
python code/make_label_splits.py                 # nested labeled splits (needs FL36 at ~/SSL_Wave1/datasets)
python code/graph_semisl.py extract              # features of the 5 backbones (GPU, ~1 min each) -> ~/SSL_Wave3/feats
python code/graph_semisl.py run --backbone pair --ratio p10 --seed 777 --methods cotrain
python code/graph_semisl.py sweep                # 5 backbones + the Barlow / VICReg pair x 1 / 5 / 10 % x 3 seeds
```

Crop36 is built by `prep_ssl_data.py` of [SSL_Wave1_FL36](https://github.com/Statera-Workshop/SSL_Wave1_FL36); the
200-epoch backbones are in the Releases of the SSL repositories (paths: `BACKBONES` in `code/graph_semisl.py`).
`code/graph_semisl.py` holds all seven methods; `results/graph/g_sweep/` has every run (one JSON per backbone and
label ratio), `results/graph/features_knn.json` the full-label kNN of each feature set as a check against
[SSL_Wave1_FL36](https://github.com/Statera-Workshop/SSL_Wave1_FL36).
Third-party code: [THIRD_PARTY.md](THIRD_PARTY.md) (MIT notices of the imported helper code in `licenses/`).
