# Data

The audio and transcripts were provided by NECTEC for the AI Thailand Benchmark 2025
(Online Meeting Transcription track). They are not redistributable, so nothing from the
dataset is in this repository. Get access from the organizer and place the files as below.

## Expected layout

```
data/asr_dataset/
  training/train/annotation/train.csv
  training/train/audio/utt/<utterance>.mp3
  deving/dev/annotation/dev.csv
  deving/dev/audio/utt/<utterance>.mp3
  testing/test/annotation/test.csv
  testing/test/audio/utt/<utterance>.mp3
```

The paths are set in `configs/*.yaml` under `data.splits`; change them there if your copy is
laid out differently. The organizer also shipped full-session audio and TextGrid annotations;
this code does not use them.

## Size

| split | utterances | labels |
|---|---|---|
| train | 23,633 | yes |
| dev | 3,185 | yes |
| test | 12,924 | no (scored by the organizer) |

## Schema of the annotation CSVs

| column | type | meaning |
|---|---|---|
| `path` | string | audio file name, relative to the split's `audio/utt/` folder |
| `sentence` | string | Thai transcript, already word-segmented with single spaces; English words are written in upper case. Absent or empty for the test split. |

Audio is decoded with librosa and resampled to 16 kHz mono when loaded.

## Submission format

`scripts/predict.py` writes a CSV with the same two columns, `path` and `sentence`, one row per
test utterance.
