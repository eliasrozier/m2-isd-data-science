# Decision log

One entry per scientific choice, at least one per milestone. Keep entries short and factual: the oral
exam asks you to defend them, including the alternatives you rejected.

## D1 — <decision in a few words>   (milestone: d1)
- Question:
- Alternatives:
- Protocol:
- Evidence:
- Decision:
- Would change our mind if:



## Decision — Day 3: Deployment under a 200 ms median finish-delay budget

We evaluated seven streaming configurations on the same 20 LibriSpeech utterances, comparing streaming WER and median finish delay.

The reference FastConformer 114M INT8 achieved the lowest streaming WER (2.1%) and the lowest median finish delay (150 ms), with no observed processing backlog.

It dominates all six offline re-decoding configurations on these two objectives and is the only candidate satisfying our 200 ms median finish-delay budget.

We therefore select FastConformer 114M INT8 as our deployment candidate.

This decision is limited to the evaluated utterances and hardware. Further validation should include more recordings, noisy conditions, memory consumption and latency variability.

## Day 3 Afternoon — Live ASR Demonstration and Validation

### Objective

We integrated our Day 2 CTC decoder with a 3-gram language model into the provided ASR demonstration framework. We also implemented LocalAgreement-2 to simulate streaming recognition using offline models.

The objective was to compare recognition accuracy, computational cost, and responsiveness, and to verify whether the deployment decision made during the morning benchmark remained justified.

### Experimental protocol

We conducted two experiments:

1. **Initial experiment (24 November):** We tested Whisper Tiny, wav2vec2 Greedy, our CTC + 3-gram system, and FastConformer in a noisy environment. The offline systems were evaluated using replay, while FastConformer was tested live.
2. **Controlled recording experiment (29 November):** We recorded the following sentence once and reused the same recording across the available backends:

   *"Artificial intelligence is changing the way we interact with computers. Speech recognition allows machines to understand spoken language in real time."*

The recording lasted 14.568 seconds.

The second experiment included offline models, LocalAgreement wrappers, and native streaming transducers. We compared WER, Real-Time Factor (RTF), time to first partial transcription, and final latency.

### Results

The most relevant results from the second experiment were:

| Backend | WER | RTF | Final latency |
|---|---:|---:|---:|
| Whisper Base + partials | 4.76% | 3.788 | 41.61 s |
| FastConformer 114M INT8 (live) | 14.29% | 0.302 | 0.235 s |
| Whisper Tiny + LocalAgreement | 28.57% | 2.265 | 19.42 s |
| wav2vec2 Greedy | 33.33% | 0.269 | 3.92 s |
| wav2vec2 + LocalAgreement | 33.33% | 1.948 | 14.30 s |
| Whisper Tiny offline | 33.33% | 0.164 | 2.39 s |
| Our CTC + 3-gram | 57.14% | 0.378 | 5.49 s |
| Our CTC + 3-gram + LocalAgreement | 57.14% | 1.954 | 14.40 s |

The initial noisy experiment had produced a WER of 0% for Whisper Tiny, 38% for both CTC configurations, and 25% for FastConformer. These results were not directly comparable because the execution conditions differed.

### Analysis

**Accuracy versus latency**

Whisper Base achieved the lowest WER (4.76%) on the controlled recording. However, its RTF of approximately 3.79 and final latency of 41.61 seconds make this configuration unsuitable for an interactive voice assistant on our CPU laptop.

FastConformer achieved a WER of 14.29%, with a final latency of 235 ms and a first partial transcription after approximately 1.63 seconds. Although less accurate than Whisper Base on this recording, it provided substantially better responsiveness.

Its final latency slightly exceeded our 200 ms budget on this particular trial. This does not invalidate the morning benchmark result of 150 ms median finish delay, but it shows that individual utterances can exceed a median-based budget.

**Effect of LocalAgreement**

LocalAgreement enables offline models to provide partial transcriptions by repeatedly decoding the growing audio buffer.

However, this introduces substantial computational overhead.

For wav2vec2, RTF increased from 0.269 to 1.948 when using LocalAgreement, without improving WER on this recording.

For our CTC + 3-gram system, RTF increased from 0.378 to 1.954, while WER remained at 57.14%.

These results illustrate that simulated streaming can significantly increase computational cost, particularly when the complete buffer is reprocessed at every update.

**Effect of the language model**

Our CTC + 3-gram configuration achieved a WER of 57.14%, compared with 33.33% for the provided wav2vec2 Greedy backend.

However, these systems use different acoustic checkpoints. Therefore, this comparison does not isolate the effect of the 3-gram language model.

The controlled CTC experiments from Day 2 are more appropriate for evaluating the contribution of explicit language information.

### Deployment decision

We maintain our decision to deploy **FastConformer 114M INT8** for the push-to-talk assistant.

The main evidence remains the Day 3 morning benchmark on 20 LibriSpeech utterances, where FastConformer achieved:

- Streaming WER: 2.1%.
- Median finish delay: 150 ms.
- RTF: 0.283.
- No observed processing backlog.

The afternoon demonstration supports this decision by showing that native streaming provides a better responsiveness–accuracy compromise than the evaluated offline re-decoding configurations.

### Limitations and future validation

The afternoon experiment used a single recording and cannot establish general performance rankings.

Although the same recorded audio was reused, the FastConformer result came from a live session while the other results came from replay. Differences in execution mode may affect timing measurements.

Further validation should include more recordings, several speakers, different acoustic conditions, and repeated latency measurements.

We would reconsider our deployment choice if another system consistently achieved a lower WER while meeting the same 200 ms median finish-delay budget on the target CPU hardware.