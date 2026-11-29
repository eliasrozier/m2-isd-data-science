# Decision log

One entry per scientific choice, at least one per milestone. Keep entries short and factual: the oral
exam asks you to defend them, including the alternatives you rejected.

## D1 — Selecting the GMM-HMM acoustic model (milestone: d1)

- **Question:** Which GMM-HMM configuration provides the best trade-off between isolated-digit recognition accuracy, inference latency, and model complexity?
- **Alternatives:** We evaluated 8 configurations combining 2, 3, 5, and 8 HMM states with 1 or 2 Gaussian mixtures per state.
- **Protocol:** Models were trained on the Free Spoken Digit Dataset (FSDD) and evaluated on 300 test recordings from seen speakers. We measured accuracy, inference latency, and parameter count under clean and degraded acoustic conditions. We also evaluated generalisation to the unseen speaker `theo`.
- **Evidence:** `results/results.jsonl` (`task=gmm_isolated`, `cfg_milestone=d1`) and `results/figures/isolated_digits.png`.
  - S2M2: 97.33% accuracy, 7.21 ms latency, 3,683 parameters.
  - S3M2: 98.33% accuracy, 9.40 ms latency, 5,313 parameters.
  - S5M2: 99.00% accuracy, 13.18 ms latency, 8,633 parameters.
  - S8M2: 99.00% accuracy, 16.72 ms latency, 13,763 parameters.
  - S3M2 achieved 98.8% accuracy on the unseen speaker, although this evaluation uses a different test split and should not be interpreted as a direct improvement over the standard split.
- **Decision:** We select **S3M2 as our preferred accuracy–latency compromise for isolated-digit recognition**. Compared with S5M2, it sacrifices only 0.67 percentage points of accuracy while reducing inference latency by approximately 29% and parameter count by 38%. S5M2 remains the accuracy-oriented option and the configuration used by the provided connected-digit benchmark.
- **Would change our mind if:** A larger or more diverse test set demonstrated a statistically significant accuracy advantage for S5M2, particularly under noise or with unseen speakers, or if deployment latency were sufficiently unconstrained to prioritise accuracy.

## D1 — Choosing the n-gram order and smoothing method (milestone: d1)

- **Question:** How much language-model context is useful, and how does the optimal n-gram order depend on training-data size?
- **Alternatives:** We evaluated n-gram orders 1–5 using add-k smoothing and interpolation, with training sets of 50, 500, and 5,000 synthetic digit sequences.
- **Protocol:** Models were trained on sequences generated from a second-order digit grammar and evaluated using perplexity on an independent set of 1,000 sequences.
- **Evidence:** `results/results.jsonl` (`task=ngram_lm`, `cfg_milestone=d1`).
  - With 5,000 training sequences, add-k smoothing achieved perplexities of 10.687 (unigram), 8.886 (bigram), 5.046 (trigram), 5.165 (4-gram), and 5.670 (5-gram).
  - With 500 sequences, the best add-k model was also the trigram, with perplexity 5.686.
  - Interpolation performed best at order 4 for all three training sizes, although the best overall perplexity at 5,000 sequences was obtained by the add-k trigram.
- **Decision:** We select the **add-k trigram trained on 5,000 sequences**, which achieved the lowest observed perplexity (5.046). This is consistent with the grammar's second-order dependencies: predicting the next digit requires the previous two digits. Increasing the n-gram order beyond three introduces additional parameters without useful extra context for this grammar.
- **Would change our mind if:** The language had longer-range dependencies, the available training corpus were substantially smaller, or a different smoothing method achieved a lower perplexity on independent test data.

## D1 — Language-model integration and beam pruning (milestone: d1)

- **Question:** How much does a bigram language model improve connected-digit recognition, and how aggressively can Viterbi search be pruned without changing the result?
- **Alternatives:** Acoustic-only decoding versus bigram decoding with language-model weights from 0.5 to 256, under matched and mismatched language domains. We also compared exact Viterbi, score-beam pruning, and top-N pruning.
- **Protocol:** We generated 150 connected-digit utterances per experimental domain, using 30 for insertion-penalty tuning and the remaining 120 for evaluation. We measured WER in clean conditions and at 20, 15, and 10 dB. Beam experiments compared WER, average active states per frame, and search errors under clean conditions and at 15 dB.
- **Evidence:** `results/results.jsonl` (`task=gmm_connected` and `task=gmm_beam`, `cfg_milestone=d1`); `results/figures/connected_digits_lm.png` and `results/figures/beam_search.png`.
  - With a matched language model, clean WER decreased from 4.12% (acoustic-only) to 1.81% (LM weight 32, insertion penalty −150).
  - At 15 dB, WER decreased from 46.13% to 18.95% (LM weight 64, insertion penalty −100).
  - At 10 dB, WER decreased from 59.47% to 29.32% (LM weight 64, insertion penalty −60).
  - With mismatched language, improvements were substantially smaller. At 15 dB, the best observed WER decreased from 43.12% to 39.09%.
  - Exact Viterbi kept approximately 52.51 active states per frame.
  - Score beam 400 kept approximately 39.86 active states in clean conditions and 45.42 at 15 dB, with no observed search errors and the same WER as exact Viterbi.
- **Decision:** We use a **matched bigram language model**, with weights tuned according to acoustic conditions. For the 15 dB experiment, we select λ = 64 and β = −100. We also select **score beam 400** as a conservative pruning configuration: it reduces the number of active states while preserving the exact-search results in both evaluated conditions. The measured wall-clock decoding time did not consistently improve, so the benefit demonstrated here is reduced search-state activity rather than faster execution.
- **Would change our mind if:** The deployment language differed from the training domain, if a smaller beam achieved equivalent recognition and lower measured latency across a larger test set, or if the language-model gain failed to generalise to natural connected speech.

## D2 — Selecting a neural ASR model (milestone: d2)

- **Question:** Which pretrained neural ASR model provides the best accuracy–latency compromise on CPU?
- **Alternatives:** Whisper Tiny English, wav2vec2-base-960h, and Moonshine Tiny, evaluated with batch sizes 1 and 16.
- **Protocol:** We evaluated the models on the same 200 LibriSpeech test-clean utterances, using CPU inference. We measured WER, real-time factor (RTF), median latency, 90th-percentile latency, and model size.
- **Evidence:** `results/results.jsonl` (`task=asr`, `cfg_milestone=d2`, `cfg_n=200`).
  - Whisper Tiny, batch 1: WER 4.97%, RTF 0.133, median latency 823 ms.
  - wav2vec2-base-960h, batch 1: WER 3.32%, RTF 0.057, median latency 306 ms.
  - Moonshine Tiny, batch 1: WER 3.61%, RTF 0.080, median latency 448 ms.
  - CPU batching did not improve throughput in these measurements. In particular, wav2vec2 produced a WER of 24.47% with batch 16, compared with 3.32% with batch 1; this unusually large difference requires investigation before it can be interpreted as an intrinsic batching limitation.
- **Decision:** We select **wav2vec2-base-960h with batch size 1 as the preferred offline acoustic model** among the evaluated CPU candidates. It achieved both the lowest WER and the lowest median latency. Batch size 1 is also appropriate for an interactive push-to-talk application, where individual request latency matters more than throughput.
- **Would change our mind if:** Additional models provided a better accuracy–latency trade-off, the batching discrepancy were resolved in favour of another configuration, or evaluation on noisy, accented, or domain-specific speech changed the ranking. This offline-model decision is separate from the final streaming deployment decision made on D3.

## D2 — Evaluating explicit language information in CTC decoding (milestone: d2)

- **Question:** Does adding an explicit n-gram language model improve CTC recognition enough to justify its decoding cost?
- **Alternatives:** Greedy CTC, beam search without a language model, and beam search with a 3-gram language model.
- **Protocol:** We used `facebook/wav2vec2-base-100h` on 200 LibriSpeech utterances, divided into 100 development and 100 test utterances. On the development set, we swept language-model weights (alpha), word bonuses (beta), and beam widths. We selected the best non-greedy configuration on development data and evaluated it once on the held-out test set.
- **Evidence:** `results/results.jsonl` (`task=ctc_decoding`, `cfg_milestone=d2`).
  - Best development configuration: beam + 3-gram, alpha = 0.5, beta = 1.0, beam = 10, WER 3.46%.
  - Test greedy CTC: WER 5.92%, decoding time 0.35 ms per utterance.
  - Test beam without LM: WER 6.19%, decoding time 9.21 ms per utterance.
  - Test beam + 3-gram: WER 3.93%, decoding time 7.03 ms per utterance.
- **Decision:** We select **CTC beam decoding with a 3-gram language model**, using alpha = 0.5, beta = 1.0, and beam = 10. Compared with greedy CTC, the language model reduced test WER by approximately 1.99 percentage points, a relative reduction of 33.6%. Beam search without a language model did not provide an accuracy improvement in this experiment, supporting the conclusion that the improvement mainly comes from the added linguistic information. The decoding cost increased from approximately 0.35 to 7.03 ms per utterance, excluding acoustic-model inference.
- **Would change our mind if:** The language model degraded recognition on out-of-domain speech, the accuracy gain disappeared on a larger test set, or a different decoding strategy achieved comparable accuracy with substantially lower computational cost. Whisper's implicit language knowledge is relevant as an alternative architecture, but the present experiment does not isolate an explicit-versus-implicit language-model effect across otherwise identical acoustic models.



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

### Additional evidence: streaming latency and prediction validation

The deployment budget is defined using `f`



`inish_p50`, the median waiting time between speech release and the final transcription. It must not be confused with `lag_p50`, which measures the delay between a word's reference end time and its commitment.

On 20 LibriSpeech utterances, FastConformer achieved:

- Streaming WER: 2.09%.
- Median finish delay (`finish_p50`): 0.150 s.
- Median word commitment lag (`lag_p50`): 0.674 s.
- 90th-percentile commitment lag (`lag_p90`): 0.861 s.
- RTF: 0.283.
- Fraction of utterances falling behind the input stream: 0%.

These results support the selection of FastConformer under our 0.2 s median finish-delay budget. The budget is satisfied on the benchmark median, not necessarily on every individual recording.

In the controlled afternoon recording, FastConformer produced its first partial transcription after approximately 1.63 s and its final result approximately 0.235 s after release. This individual result exceeded the 0.2 s budget, illustrating latency variability and the importance of evaluating distributions rather than isolated examples.

The predicted first-partial latency should be documented separately from the measured value. The afternoon experiment supports the morning deployment choice, but the comparison between live and replay backends remains subject to differences in execution conditions.


### Limitations and future validation

The afternoon experiment used a single recording and cannot establish general performance rankings.

Although the same recorded audio was reused, the FastConformer result came from a live session while the other results came from replay. Differences in execution mode may affect timing measurements.

Further validation should include more recordings, several speakers, different acoustic conditions, and repeated latency measurements.

We would reconsider our deployment choice if another system consistently achieved a lower WER while meeting the same 200 ms median finish-delay budget on the target CPU hardware.