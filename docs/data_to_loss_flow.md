# Data To Loss Flow

消融分支由 `model_arch` 自动选择数据流：

```text
time_only:
  raw sample -> ToChannelFirst -> pad_time_collate -> time_x/time_mask

freq_only:
  raw sample -> ToChannelFirst -> FFTMagnitude -> pad_frequency_collate
  -> drop 0Hz/DC bin -> keep first max_freq_bins non-DC bins -> freq_x/freq_mask

timefreq:
  raw sample -> ToChannelFirst -> TimeFrequencyPair -> pad_timefreq_collate
  -> time_x/time_mask + freq_x/freq_mask
```

预训练：

```text
time_only:
  time augmented views -> NTXentLoss

freq_only:
  frequency augmented views -> NTXentLoss

timefreq:
  time feature vs frequency feature -> NTXentLoss
```

微调：

```text
time_only: time feature -> classifier
freq_only: frequency feature -> classifier
timefreq: [time feature, frequency feature] -> classifier
```
