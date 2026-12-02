# Assignment 3 - M1 Dataset Proposal
## 1. Group and proposed task
- **Group name:** Placeholder
*Table 1. Group members*

| Full name | Student ID |
| ---------------- | ---------- |
| Vu Duc Viet Anh | 2352074 |
| Tran Lam Anh | 2352067 |
| Le Nguyen Khang | 2352470 |
| Tran Nguyen Giap | 2352284 |

- **Task track:** Multimodal learning, image-text retrieval.
- **Problem statement:** Rank captions for an image and rank images for a caption.
- **Prediction unit:** One query, either an image or a caption.
- **Input:** The query and the candidates from the other modality.
- **Output / labels:** A ranked list. Each image has five matching captions, and each caption has one source image in the official evaluation.
- **Dataset fit:** Flickr8k provides five human-written captions per image and official splits for both retrieval directions.

## 2. Dataset identity and access

- **Dataset name:** Flickr8k.
- **Source and download URL:** Original dataset information: https://hockenmaier.cs.illinois.edu/Framing_Image_Description/KCCA.html. Download mirror: https://github.com/jbrownlee/Datasets/releases/tag/Flickr8k.
- **Version / release / access date:** Downloaded from the mirror release tagged `Flickr8k`, published on 20 February 2019. Download date: 10 November 2026.
- **License and permitted use:** The original authors provide access for non-commercial research and educational use. Image use must respect Flickr's terms of use.
- **Data format and storage size:** JPEG images and plain-text caption and split files. Each caption record contains an image filename, a caption ID from 0 to 4, and the caption text. The downloaded archives contain 1,115,419,746 bytes of image data and 2,340,801 bytes of text data in compressed form. The extracted dataset contains 1,114,733,885 bytes of RGB JPEGs (about 1,063.09 MiB) and 10,113,299 bytes of tab-separated text (about 9.64 MiB). The text files contain captions, split lists, and human judgments.
- **Collection and annotation process, if known:** Images were collected from Flickr and paired with five human-written English captions per image. Captions describe the visible objects, actions, and scenes. Image filenames link each image to its captions.
- **Known limitations or biases:** The dataset focuses on people and animals performing everyday actions, which limits its coverage of other visual domains. Captions are in English and differ in wording and the details they describe. The standard split contains only 8,000 images. Our downloaded files contain 8,091 JPEG images but captions for 8,092 image IDs; all 8,000 images in the supplied train, validation, and test lists have corresponding image files and captions.

## 3. Dataset size and preliminary analysis

*Table 2. Dataset size and input statistics*

| Measure | Result |
| --- | --- |
| Full release | 8,091 images and 40,455 matched English captions |
| Official splits | 8,000 images and 40,000 image-caption pairs (Table 4) |
| Exclusions | 91 images outside the official splits and five lines with the malformed key `2258277193_586949ec62.jpg.1` |
| Image dimensions | Width 164–500 px (median 500), height 127–500 px (median 375). There are 597 distinct sizes. Forty-eight images have a short side below 224 px. |
| Caption length | Training range 2–36 tokens (median 10). Mean lengths are 10.79 in training, 10.90 in validation, and 10.84 in test. |
| Vocabulary | 7,692 training words, including 3,188 that occur once. The most frequent content words are "dog" (6,159) and "man" (5,374). |
| Tokens absent from training | 1.34% in validation and 1.22% in test |

The official splits contain 40,000 aligned image–text pairs, including 30,000 for training. Instructor approval is pending.

*Table 3. Image and caption quality*

| Check | Result |
| --- | --- |
| File integrity | Every image decoded and had five matching captions after the malformed lines were removed. |
| Duplicates | One of 6,701 candidate pairs matched pixel for pixel. Both copies are in training and are retained. |
| Captions of at most three tokens | 141 in training, 19 in validation, and 28 in test. All are retained. |
| Caption text shared by multiple images | 142 distinct texts in training, five in validation, and seven across 13 test images after tokenization. |
| CrowdFlower judgments | A majority accepted 700 of 721 original pairs (97.1%) and 2,004 of 47,109 pairs with a caption from another image. |
| Expert judgments | The mean rating rounded to 4 for 155 of 158 original pairs and to 3 for the other three. All three experts gave 4/4 to 103 of 5,664 pairs with a caption from another image. |

The human judgments cover test pairs and are used only for error analysis. See the [EDA results](../results/a3/eda/flickr8k/summary.json) and Appendix A.

## 4. Split and leakage prevention

- **Official or custom train / validation / test split:** We use the official split files `Flickr_8k.trainImages.txt`, `Flickr_8k.devImages.txt` and `Flickr_8k.testImages.txt`, with the dev split as validation. No image is listed in more than one file, and no file lists an image twice. `summary.json` records the SHA-256 digest of each file, so a new download can be checked against the files we used.
- **Expected sample counts per split:**

*Table 4. Images and caption pairs by split*

| Split | Images | Image-caption pairs | Source file |
| --- | ---: | ---: | --- |
| train | 6,000 | 30,000 | `Flickr_8k.trainImages.txt` |
| validation | 1,000 | 5,000 | `Flickr_8k.devImages.txt` |
| test | 1,000 | 5,000 | `Flickr_8k.testImages.txt` |
| total | 8,000 | 40,000 | usable samples of section 3 |

- **Split unit (for example, subject, scene, document, or source video):** One image together with all five of its captions. The official files list images, and every caption follows its image into that image's split.
- **Why this unit prevents leakage:** No test image, and therefore no test image-caption pair, is seen during training or model selection, because an image and its captions are never in different splits. Two weaker forms of overlap remain.
  - **Identical caption text:** 62 of the 5,000 test captions (for 58 images) and 43 of the 5,000 dev captions (for 40 images) are identical, after tokenization, to a training caption. An example is "two dogs playing in the snow". These captions describe different images, so no pair leaks, but the model has seen their exact wording. We keep them so that the test set matches the published one, and we will note them as a limitation.
  - **Related photographs:** different photographs of the same event cannot be grouped, as explained in the duplicate check below.
- **Stratification or grouping policy:** We keep the official image-level split. The release has no photographer or event IDs for grouping related images.
- **Random seed and reproducible split procedure:** Use the official split files and record their SHA-256 digests. Use seed 42 for training.
- **Duplicate / near-duplicate checks across splits:** A difference hash (dHash) of each image finds candidate pairs within 12 of 64 bits, and a candidate is confirmed when the mean absolute RGB difference at 64x64 pixels is below 5.0 on the 0 to 255 scale. These are the thresholds of our Assignment 2 audit. Of 6,701 candidates, one pair is confirmed, and both images are in the training split, so no duplicate crosses splits. The check detects copies of the same photograph, not different photographs of the same event. The release provides no photographer or event identifiers, so such related images cannot be grouped and may appear in different splits.
- **Test-set isolation plan:** The test split is used only for the final evaluation.
  - **Selection on dev:** models, hyperparameters and checkpoints are chosen on the dev split, and the test split is evaluated once, after all configurations are fixed.
  - **No test data in training:** test images and captions are never used for training, for building a vocabulary, or for computing any statistic used in preprocessing.
  - **Candidate pools:** Rank 5,000 test captions for each of 1,000 image queries and 1,000 test images for each of 5,000 caption queries. Apply the same protocol within validation.
  - **Human judgements:** they cover only test images, so they are used only to analyse results, never for training or model selection.
- **Subset selection rules, if any:** We use every image in the official splits and all five of its captions. We exclude only the 91 images that are in no split file and the five captions whose key `2258277193_586949ec62.jpg.1` names no image. We keep the very short captions, the 21 own pairs without a CrowdFlower majority yes, and the duplicate pair in the training split (section 3).

## 5. Evaluation plan

- **Primary metrics:** Report Recall@1, @5, and @10 in both directions. A query counts as a hit if any official match appears in the top K.
- **Secondary analysis:** Break down caption-to-image recall by query length.
- **Qualitative examples:** Show the query, its official matches, and the top-ranked results for a fixed sample of hits and misses.
- **Error analysis:** Check whether misses confuse objects or actions, and flag plausible matches that the official labels do not credit. Use the human judgments where available.
- **Decision criterion:** Select checkpoints by the mean validation Recall@1 across both directions. Report all six recall scores on test once the configurations are fixed.

## 6. Model and experiment plan

- **Simple baseline:** Use single-modality query-independent controls (image-only ResNet-50 training-mean prior for text-to-image, text-only training word-frequency prior for image-to-text) and a seeded random ranking baseline in both directions.
- **Planned models:** Compare a 2×2 panel of global dual encoders formed by crossing two frozen pretrained vision encoders—torchvision ResNet-50 (`ResNet50_Weights.IMAGENET1K_V2`, 2,048-D) and DINOv2-S/14 (`facebook/dinov2-small`, 384-D `[CLS]` plus 256 spatial patch tokens)—with two language encoders—a trainable single-layer 128-D LSTM initialized from scratch and frozen DistilBERT (`distilbert/distilbert-base-uncased`, 768-D masked mean pooling). Linear projections map both branches into an L2-normalized shared space (128-D default) and rank candidates by cosine similarity. Add an improved residual patch reranker on top of the selected global DINOv2–DistilBERT model to rescore the top-50 shortlist using local DINOv2 patch tokens, and include frozen zero-shot CLIP (`openai/clip-vit-base-patch32`) as an external multimodal reference.
- **Pretraining and fine-tuning strategy:** Keep all pretrained backbones (ResNet-50, DINOv2-S/14, and DistilBERT) completely frozen in evaluation mode and cache their extracted features; do not fine-tune backbone weights. Fit only the linear projection heads and the scratch-initialized LSTM with a symmetric bidirectional contrastive loss (InfoNCE, temperature 0.07) using one randomly sampled caption per distinct image in each batch. For the improved model, freeze the selected global DINOv2–DistilBERT checkpoint and train only the lightweight residual patch scorer under the same contrastive loss. Evaluate CLIP zero-shot without Flickr8k fitting.
- **Controlled experiments:**
  - **Fusion ablation (patch reranking):**
    - **Hypothesis:** Adding a local patch-caption residual scorer to the frozen global DINOv2–DistilBERT model improves retrieval over global late fusion alone.
    - **Changed factor:** Evaluate the selected 128-D global checkpoint with vs. without the residual patch reranker on the top-50 shortlist.
    - **Fixed factors:** Keep the dataset splits, frozen encoders, base global checkpoint, contrastive loss, optimizer, training budget, and seed (42) fixed.
    - **Decision criterion:** Compare both runs using the validation selection and test protocol in Section 5, together with extra reranking runtime and cache cost.
  - **Shared-space width ablation:** Compare 64-D, 128-D, and 256-D projections for DINOv2–DistilBERT under the same frozen features, optimizer, epoch budget, and seed.

## 7. Compute and reproducibility estimate

- **Hardware:** Record the GPU model, VRAM, and system RAM before training.
- **Runtime:** Use a pilot to estimate training time per epoch. Time image encoding, text encoding, and ranking separately.
- **Storage:** Budget about 2.1 GiB for the archives and extracted dataset. Measure feature caches, checkpoints, and logs during the pilot.
- **Software:** Record and lock the Python, PyTorch, torchvision, and Transformers versions before training.
- **Seed and checkpoint:** Use seed 42 and the validation rule in Section 5.
- **Fallback:** Cache image features for the frozen run. If memory limits require smaller batches, use the same batch size and negative sampling procedure for the compared runs.

## 8. Approval record

- **Submission date and location:** Not yet submitted. Planned submission: 18 November 2026, through the course-designated channel.
- **Instructor decision:** Pending.
- **Decision date:** Pending.
- **Conditions or requested changes:** Pending instructor feedback.
- **Changes made in response:** Not applicable yet.

---
## Appendix A. EDA evidence

All numbers and figures come from one run of `scripts/eda/run_flickr8k.py` and are stored in `results/a3/eda/flickr8k/`.

*Table 5. Flickr8k data quality checks*

| Check | Result | Method |
| --- | ---: | --- |
| Images that fail to decode | 0 | Full decode of every image |
| Images without captions | 0 | Caption keys matched to filenames |
| Captions without an image | 0 | Same matching |
| Captions with a malformed key | 5 | Key does not end in `.jpg` |
| Images in no split file | 91 | Split files matched to filenames |
| Images listed in two split files | 0 | Pairwise overlap of split files |
| Confirmed duplicate image pairs | 1 (within train) | dHash candidates, then pixel check |
| Test captions shared by several images | 7 (13 images) | Identical text after tokenization |
| Own test pairs without a CrowdFlower majority yes | 21 of 721 | `CrowdFlowerAnnotations.txt` |

![Flickr8k test images with their five captions](../results/a3/eda/flickr8k/pair_examples.png)

*Figure 1. The first four test images and their reference captions.*

![Caption length distribution by split](../results/a3/eda/flickr8k/caption_length.png)
*Figure 2. Caption length by split.*

![Twenty most frequent content words in training captions](../results/a3/eda/flickr8k/top_words.png)
*Figure 3. The 20 most frequent content words in training captions.*

![Image size distribution](../results/a3/eda/flickr8k/resolution_distribution.png)
*Figure 4. Image dimensions across Flickr8k.*

![Confirmed duplicate image pair](../results/a3/eda/flickr8k/duplicate_examples.png)

---
## Appendix B. Architecture and compute analysis

The models here are the compute assumptions behind §7 and must be checked against the model plan in §6.

All numbers come from `results/a3/compute/estimate.json`, written by `scripts/evaluation/estimate_retrieval_compute.py`. The script builds each model with random weights, so it downloads nothing, and measures parameters, forward FLOPs per pair, checkpoint size and, on the GPU, the peak memory and pairs per second of one full training step. Every training step uses a symmetric InfoNCE loss with temperature 0.07 over the image-text similarity matrix, and AdamW at a learning rate of 1e-4.

### B.1 VSE baseline with frozen ResNet-50

- **Image encoder:** torchvision ResNet-50 with its classifier replaced by an identity layer. It maps a 224x224 RGB image to a 2048-dimensional feature vector. The encoder is frozen and stays in eval mode.
- **Text encoder:** a learned token embedding of size 300 for a vocabulary of 7,696 (7,692 training words plus 4 special tokens), then one GRU layer with a hidden size of 1024. The last hidden state is the text embedding.
- **Embedding dimension:** 1024 for both sides. A linear layer projects the 2048 image features to 1024, and both sides are L2-normalised before the loss.
- **Trainable:** the image projection (2.10 M parameters) and the text encoder (6.38 M). The model has 31.99 M parameters in total and 8.48 M trainable.
- **Cost at batch 128:** 8.47 GFLOPs per pair forward, 0.96 GB peak GPU memory, 942.5 pairs per second.

### B.2 VSE with ResNet-50 layer4 fine-tuned

- **Image encoder:** the same ResNet-50, but the parameters of layer4, the last stage of three bottleneck blocks, are also trainable.
- **Text encoder:** unchanged from B.1.
- **Embedding dimension:** 1024.
- **Trainable:** the image projection, the text encoder and layer4, giving 23.45 M trainable parameters out of 31.99 M.
- **Cost at batch 128:** 8.47 GFLOPs per pair forward, 1.08 GB peak GPU memory, 760.2 pairs per second.

### B.3 CLIP ViT-B/32

- **Image encoder:** torchvision ViT-B/32 (32-pixel patches, 12 transformer layers of width 768 with 12 heads and a feedforward width of 3072) with its classification head replaced by an identity layer, then a linear projection from 768 to 512.
- **Text encoder:** the CLIP text tower. It embeds CLIP's 49,408-token byte-pair vocabulary at width 512, adds learned position embeddings for 77 tokens, and runs 12 pre-LN transformer layers (8 heads, feedforward width 2048, GELU) under a causal mask. A final LayerNorm and a 512-to-512 projection follow, and the feature at the last token is the text embedding.
- **Embedding dimension:** 512 for both sides, L2-normalised.
- **Trainable:** all 151.28 M parameters.
- **Cost at batch 128:** 14.54 GFLOPs per pair forward, 7.02 GB peak GPU memory, 289.5 pairs per second.

The ladder costs more at each step. Fine-tuning layer4 raises trainable parameters from 8.48 M to 23.45 M and peak memory from 0.96 GB to 1.08 GB, while throughput falls 19 percent, from 942.5 to 760.2 pairs per second. CLIP then raises trainable parameters to 151.28 M, more than four times the entire VSE model, raises the forward cost 1.7 times to 14.54 GFLOPs per pair, takes 7.02 GB of the 8 GB of VRAM and falls to 289.5 pairs per second, 3.3 times slower than the frozen VSE. B.1 and B.2 differ in one factor only, whether layer4 trains, so their gap measures what adapting the image encoder to Flickr8k buys. B.3 changes both encoders at once and starts from image-text pretraining, so it is compared as a different model family, not as a one-factor ablation. Each step up buys more representational power at a measured cost in memory and time.
