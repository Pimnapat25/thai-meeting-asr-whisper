# Thai Meeting Transcription: Full Fine-Tuning of Pathumma-Whisper

NECTEC AI Thailand Benchmark 2025, Online Meeting Transcription track (Thai ASR), June 2025.
7th in the national ranking and one of 5 finalists. Team project. My part: the full fine-tuning pipeline in this repo (training, augmentation experiments, inference and text clean-up).
The same benchmark also had MT and QA tracks; they are not covered here.

## Highlights

- Full fine-tune of a 1.5B-parameter Thai Whisper (Pathumma large-v3): every weight trained, no adapters.
- Fits on 40 GB A100 GPUs: bf16 weights, 8-bit AdamW, gradient checkpointing, and log-mel features built per batch instead of a ~36 GB feature cache.
- Final model trained on train + dev: WER **14.73%** on the competition test set, against a baseline of about **20%**.
- Augmentation in the collator (speed, pitch, Gaussian noise, SpecAugment masks) and wavelet denoising at inference, each tested as a separate experiment.
- Thai text normalisation before writing the submission.

## Question

Can a Thai Whisper large-v3 be fully fine-tuned (every weight, no adapters) on about 24k
meeting utterances without running out of GPU memory, and which training choices lower WER on
noisy online-meeting audio?

## Data and split

- Provided by NECTEC, not redistributable, not included. Layout and schema: [data/README.md](data/README.md).
- Utterance-level mp3 clips from online meetings, transcripts in a `path,sentence` CSV.
  Transcripts are already word-segmented with spaces; English words are upper case.
- train: 23,633 utterances. dev: 3,185 utterances. test: 12,924 utterances, labels hidden,
  scored by the organizer.
- I trained on train and picked checkpoints on dev. The final submission model was then
  retrained on train + dev, so it has no held-out dev score.

## Baseline

The starting point is `nectec/Pathumma-whisper-th-large-v3`, NECTEC's Thai fine-tune of
Whisper large-v3. The baseline WER on the competition test set was about 20%.
Which model produced that baseline is not recorded in my files.

## Method

The work was mostly about making a full fine-tune of a 1.5B-parameter model fit and run fast.

1. Full fine-tune, not LoRA: All weights of Pathumma-Whisper large-v3 are trained with
   `Seq2SeqTrainer`. Generation is fixed to Thai transcription; forced decoder ids and token
   suppression are removed so the model predicts from the audio alone.
2. Memory: Weights are loaded in bf16 and trained with bf16, the optimizer is 8-bit AdamW
   (`adamw_8bit`, bitsandbytes), and gradient checkpointing is on. Batch 8 per device with
   gradient accumulation 2 (effective 16).
3. Features built per batch: Precomputing log-mel features for the whole set does not scale.
   Large-v3 takes 128 mel bins x 3,000 frames per clip, which is about 36 GB in float32
   for the train split alone. The collator in `src/thai_asr/data.py` instead decodes each batch,
   computes log-mel features, and pads or cuts them to exactly the 3,000 frames the encoder
   expects. Nothing is cached, and augmentation is fresh every epoch.
4. Labels: The tokenizer adds the Whisper prefix
   (`<|startoftranscript|><|th|><|transcribe|><|notimestamps|>`). Decoder inputs drop the last
   token, labels drop the first, and padding is masked with -100.
5. Schedule: lr 3e-5, linear decay, 500 warmup steps, weight decay 0.01, a checkpoint every
   epoch, selection on dev WER. Final model: train + dev, 15 epochs, lr 2e-5.
6. Augmentation (`configs/pathumma_full_ft_aug.yaml`, applied in the collator, each with
   p = 0.5): speed perturbation 0.9-1.1, pitch shift up to 2 semitones, Gaussian noise with
   std 0.005, and SpecAugment-style masks (one time band up to 50 frames, one mel band up to
   10 bins). Mixing recorded background noise at 5-20 dB SNR is implemented but off by default;
   I used it with ESC-50 noise in a separate FLEURS experiment. The 14.73 submission did not use these augmentations:
   it matches the train + dev full fine-tune (no augmentation) after text clean-up, differing from
   that run's raw output in 32 of 12,924 lines, while the augmented run's output differs in 9,397.
7. Inference: Greedy decoding, optional wavelet denoising before feature extraction
   (db8, 4 levels, soft universal threshold), then Thai text normalisation (merge split vowel
   code points, map dashes and quotes, drop punctuation, collapse spaces) before writing the
   `path,sentence` CSV.

This repo fixes one bug from my notebooks: the first augmented collator cut every clip to
16,000 samples (1 second) before feature extraction. Here augmentation never shortens a clip.
Evaluation also reads the reference text from the CSV instead of decoding the padded label
tensors.

## Results

| metric | test set | baseline | mine |
|---|---|---|---|
| WER (%) | competition test set, 12,924 utterances, scored by NECTEC | about 20 | **14.73** |

Dev runs on the way there (train split only, greedy decoding). WER/CER are my own jiwer scores
on the space-separated words, not the organizer's scorer, so they do not compare directly with
the test number. I re-ran notebook cells during the competition, so the starting weights of
each run are not fully recorded.

| run | dev WER (%) | dev CER (%) |
|---|---|---|
| 3 epochs, lr 5e-5 cosine, warmup 250, batch 4 x 2 | **23.637** | **17.085** |
| 10 epochs, lr 5e-5 linear, warmup 300, batch 8 x 2 | **22.559** | **16.372** |
| step-11,824 checkpoint (8 epochs), lr 3e-5 linear, batch 8 x 2 | **21.650** | **15.665** |

In a run with per-epoch dev evaluation, dev loss was **0.303**, **0.283**, **0.274**, **0.289**
and **0.307** for epochs 1-5 while training loss fell from **0.270** to **0.038**. Dev loss
bottomed at epoch 3, yet the 10-epoch run still beat the 3-epoch run on dev WER, so I selected
checkpoints on WER, not loss.

Speed: 3 epochs at batch 4 x 2 took **4,810** s (**14.7** samples/s); 10 epochs at batch 8 x 2
took **12,592** s (**18.8** samples/s). Hardware: NVIDIA A100-SXM4-40GB (GPU count not recorded).

## What didn't work

- LoRA: None of my adapter attempts gave a usable model. One LoRA run logged training loss
  0.0, NaN validation loss and WER 100 at step 100; others stopped on setup errors or CUDA
  out-of-memory. The full fine-tune with bf16 weights, 8-bit AdamW and checkpointing trained
  without trouble, so I kept it.
- First augmented run: Besides the 1-second truncation bug above, it was planned for 30
  epochs and I stopped it at step 2,956 of 88,650.
- Whisper-small with augmentation (audiomentations noise, pitch, gain and shift): It was
  trained on train + dev, so it has no clean dev score. I went back to large-v3.
- SeamlessM4T v2: My fine-tuned checkpoint stayed around 31 WER on dev with the
  organizer-style metric (per-utterance mean, re-segmented words). That metric differs from my
  table above, but the gap was large enough that I dropped it.
- wav2vec2 XLSR Thai (CTC): That run trained on train + dev and was evaluated on dev, so its
  score is leaky and not comparable. Dropped.
- Wavelet denoising at test time: I wrote a denoised inference pass but have no dev score
  for it. It stays as an option (`wavelet_denoise`), off by default.

## Next steps

- Log every run's config and dev WER automatically. The notebooks lost which settings produced
  14.73.
- Score dev with the organizer's segmentation-based metric so dev and leaderboard numbers line up.
- Measure each augmentation on its own, and try recorded meeting noise (`background_noise`) on
  large-v3 instead of white noise only.
- Stop on dev WER automatically, since dev loss rose after epoch 3.

## How to reproduce

Full run (needs a bf16-capable GPU and the organizer data in `data/`):

```bash
pip install -r requirements-gpu.txt   # requirements.txt + bitsandbytes for adamw_8bit
pip install -e .
python scripts/train.py    --config configs/pathumma_full_ft_aug.yaml
python scripts/evaluate.py --config configs/pathumma_full_ft_aug.yaml   # dev WER/CER
python scripts/predict.py  --config configs/pathumma_full_ft_aug.yaml   # path,sentence CSV
```

Use `configs/pathumma_full_ft.yaml` for the run without augmentation. All paths,
hyperparameters and the seed are in the YAML files.

Dry run on CPU, no data and no network (random-init tiny Whisper, synthetic tones, four fake
Thai sentences, 2 training steps):

```bash
pip install -r requirements-dev.txt
pip install -e .
python scripts/train.py    --config configs/pathumma_full_ft.yaml --dry-run
python scripts/evaluate.py --config configs/pathumma_full_ft.yaml --dry-run
python scripts/predict.py  --config configs/pathumma_full_ft.yaml --dry-run
pytest -q
```

Weights are not in this repo. Related fine-tuned checkpoints I released are on Hugging Face at
https://huggingface.co/PogusTheWhisper, for example
`PogusTheWhisper/Pathumma-whisper-th-large-v3-natural-noise-finetuned` and
`PogusTheWhisper/TheScamper-Pathumma-whisper-th-large-v3-extreme-noise-finetuned`.
None of these is the 14.73 submission model: they are LoRA runs on a separate noise-augmented
dataset.

## Based on

- Robust Speech Recognition via Large-Scale Weak Supervision (Radford, Kim, Xu, Brockman, McLeavey, Sutskever, 2022) - https://arxiv.org/abs/2212.04356
- Pathumma-whisper-th-large-v3 model card (NECTEC) - https://huggingface.co/nectec/Pathumma-whisper-th-large-v3
- SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition (Park, Chan, Zhang, Chiu, Zoph, Cubuk, Le, 2019) - https://arxiv.org/abs/1904.08779
- 8-bit Optimizers via Block-wise Quantization (Dettmers, Lewis, Shleifer, Zettlemoyer, 2021) - https://arxiv.org/abs/2110.02861
- Training Deep Nets with Sublinear Memory Cost (Chen, Xu, Zhang, Guestrin, 2016) - https://arxiv.org/abs/1604.06174
- Ideal Spatial Adaptation by Wavelet Shrinkage (Donoho, Johnstone, 1994) - https://doi.org/10.1093/biomet/81.3.425
