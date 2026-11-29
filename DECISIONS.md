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


## D3 — Deployment under a 200 ms median finish-delay budget (milestone: d3)

### Morning — Streaming ASR benchmark and deployment decision

- **Question:** Which ASR system should we deploy on a CPU laptop for a push-to-talk assistant under a 200 ms median finish-delay budget?

- **Alternatives:** We evaluated seven streaming configurations:
  - Whisper Tiny English with LocalAgreement-2 at steps of 0.5, 1, and 2 seconds.
  - wav2vec2-base-960h with LocalAgreement-2 at steps of 0.5, 1, and 2 seconds.
  - FastConformer 114M INT8 with native streaming.

- **Protocol:** All seven configurations were evaluated on the same 20 LibriSpeech test-clean utterances using CPU inference. We measured streaming Word Error Rate (WER), word commitment lag, median finish delay, Real-Time Factor (RTF), and the fraction of utterances where processing fell behind the incoming audio stream.

- **Evidence:** `results/results.jsonl` (`task=asr_streaming`) and `results/pareto.yaml`.

  | Model | Step | Streaming WER | Finish p50 | Lag p50 | RTF |
  |---|---:|---:|---:|---:|---:|
  | Whisper Tiny + LocalAgreement-2 | 0.5 s | 5.22% | 2.271 s | 2.523 s | 1.507 |
  | Whisper Tiny + LocalAgreement-2 | 1.0 s | 5.22% | 1.512 s | 2.538 s | 0.861 |
  | Whisper Tiny + LocalAgreement-2 | 2.0 s | 4.70% | 1.105 s | 3.707 s | 0.516 |
  | wav2vec2 + LocalAgreement-2 | 0.5 s | 3.39% | 0.768 s | 1.178 s | 0.718 |
  | wav2vec2 + LocalAgreement-2 | 1.0 s | 3.39% | 0.563 s | 1.960 s | 0.458 |
  | wav2vec2 + LocalAgreement-2 | 2.0 s | 3.39% | 0.472 s | 3.213 s | 0.273 |
  | **FastConformer 114M INT8** | **Native** | **2.09%** | **0.150 s** | **0.674 s** | **0.283** |

  FastConformer also achieved a 90th-percentile commitment lag (`lag_p90`) of 0.861 seconds and a processing backlog fraction (`behind_frac`) of 0%.

  **Understanding the latency metrics:**

  - `finish_p50`: Median time between speech release and the final transcription. This is the metric used for our deployment budget.
  - `lag_p50`: Median delay between a word's reference end time and its commitment by the recogniser.
  - `lag_p90`: 90th-percentile word commitment delay, reflecting the slower portion of word commitments.
  - `RTF`: Processing time divided by audio duration. Values below 1 indicate that average processing is faster than real time.
  - `behind_frac`: Fraction of evaluated utterances where processing fell behind the incoming audio stream.

  A smaller re-decoding step does not necessarily improve responsiveness. Frequent re-decoding increases computational overhead and can create processing backlogs, while larger steps reduce computational cost but may delay word commitment.

- **Decision:** We select **FastConformer 114M INT8 with native streaming** as our deployment candidate.

  It achieved the lowest streaming WER (2.09%) and the lowest median finish delay (150 ms) among all seven configurations.

  It dominates the six LocalAgreement configurations on these two objectives and is the only system satisfying our 200 ms median finish-delay budget.

  Native streaming provides a more suitable accuracy–responsiveness compromise than repeatedly decoding growing audio buffers with offline models on our CPU laptop.

- **Would change our mind if:** Another model consistently achieved lower WER while satisfying the same 200 ms median finish-delay budget on our target hardware. We would also reconsider our decision if evaluations on noisy speech, accented speakers, or longer recordings revealed a substantial performance degradation.

---

### Afternoon — Live ASR demonstration and validation

#### Objective

We integrated our Day 2 CTC decoder with a 3-gram language model into the provided ASR demonstration framework.

We also implemented LocalAgreement-2 wrappers to simulate streaming recognition using offline models.

The objective was to compare recognition accuracy, computational cost, and responsiveness, and to determine whether the afternoon experiments supported our deployment decision from the morning.

#### Experimental protocol

We conducted two experiments.

**1. Initial experiment (24 November)**

We evaluated Whisper Tiny, wav2vec2 Greedy, our CTC + 3-gram decoder, and FastConformer in a noisy environment.

Offline models were evaluated using replay, while FastConformer was tested live.

These measurements were exploratory because execution conditions were not fully controlled.

**2. Controlled recording experiment (29 November)**

We recorded the following sentence once and reused the same recording across the evaluated backends:

*"Artificial intelligence is changing the way we interact with computers. Speech recognition allows machines to understand spoken language in real time."*

The recording lasted **14.568 seconds**.

We compared offline models, LocalAgreement wrappers, and native streaming transducers using:

- Word Error Rate (WER).
- Real-Time Factor (RTF).
- Time to first partial transcription.
- Final latency after speech release.

Reusing the same recording reduced differences caused by pronunciation, speaking speed, and acoustic conditions between trials.

However, execution modes were not identical: FastConformer was measured live, while other systems were evaluated using replay.

#### Results

The controlled experiment produced the following results:

| Backend | WER | RTF | Final latency |
|---|---:|---:|---:|
| Whisper Base + partials | 4.76% | 3.788 | 41.61 s |
| **FastConformer 114M INT8 (live)** | **14.29%** | **0.302** | **0.235 s** |
| Whisper Tiny + LocalAgreement | 28.57% | 2.265 | 19.42 s |
| wav2vec2 Greedy | 33.33% | 0.269 | 3.92 s |
| wav2vec2 + LocalAgreement | 33.33% | 1.948 | 14.30 s |
| Whisper Tiny offline | 33.33% | 0.164 | 2.39 s |
| Our CTC + 3-gram | 57.14% | 0.378 | 5.49 s |
| Our CTC + 3-gram + LocalAgreement | 57.14% | 1.954 | 14.40 s |

In the initial noisy experiment, Whisper Tiny achieved 0% WER, both CTC configurations obtained approximately 38%, and FastConformer obtained 25%.

These initial measurements should not be used for direct model ranking because the experimental conditions differed.

#### Analysis

**1. Recognition accuracy versus responsiveness**

Whisper Base achieved the lowest WER (4.76%) on the controlled recording.

However, its RTF of 3.788 and final latency of 41.61 seconds make this configuration unsuitable for an interactive push-to-talk assistant on our CPU laptop.

FastConformer achieved a higher WER (14.29%) but produced its final transcription in approximately 235 ms after speech release.

Its first partial transcription appeared after approximately **1.63 seconds**.

This illustrates an important distinction: the model with the lowest WER is not necessarily the most appropriate system for real-time interaction.

**2. Morning benchmark versus afternoon measurements**

During the morning benchmark, FastConformer achieved a median finish delay of 150 ms over 20 LibriSpeech utterances.

During the afternoon experiment, its finish delay was approximately 235 ms for one controlled recording.

This individual measurement exceeded our 200 ms budget.

However, our budget applies to the **median finish delay across multiple utterances**, not to a strict maximum latency for every recording.

Therefore, the afternoon measurement does not contradict the morning benchmark result.

It does highlight the importance of measuring latency distributions and testing multiple speakers, utterances, and acoustic conditions.

**3. Computational cost of LocalAgreement**

LocalAgreement provides partial transcriptions by repeatedly decoding a growing audio buffer.

However, this introduces substantial computational overhead.

For wav2vec2:

- Offline RTF: 0.269.
- LocalAgreement RTF: 1.948.
- WER remained 33.33%.

For our CTC + 3-gram system:

- Offline RTF: 0.378.
- LocalAgreement RTF: 1.954.
- WER remained 57.14%.

These results show that simulated streaming can significantly increase computational cost without necessarily improving final recognition accuracy.

In particular, repeatedly processing the entire audio buffer can make a system slower than real time.

**4. Contribution of the language model**

Our CTC + 3-gram configuration obtained a WER of 57.14%, compared with 33.33% for the provided wav2vec2 Greedy backend.

However, these two systems use different acoustic checkpoints.

Therefore, this comparison does not isolate the contribution of the language model.

The controlled Day 2 CTC experiments provide stronger evidence of the benefit of explicit language information.

In those experiments, adding a 3-gram language model reduced test WER from 5.92% with greedy decoding to 3.93% with beam + 3-gram decoding.

#### Validation of the deployment decision

We maintain our decision to deploy **FastConformer 114M INT8** for the push-to-talk assistant.

The afternoon demonstration supports the morning benchmark by confirming the responsiveness advantage of native streaming over the evaluated offline re-decoding configurations.

Although Whisper Base achieved better recognition accuracy on the controlled recording, its computational cost and final latency were incompatible with our deployment objective.

FastConformer provided the best practical compromise among the evaluated candidates, considering recognition quality and responsiveness.

The measurements also confirm that choosing a streaming system requires considering both the time to first partial transcription and the delay after speech release.

These two quantities describe different aspects of the user experience.

#### Limitations and future validation

The afternoon controlled experiment used only one recording and cannot establish general performance rankings.

Although the same audio was reused across the evaluated systems, differences between live and replay execution may influence timing measurements.

The reference transcription was also relatively short, so a small number of recognition errors could substantially change the reported WER.

Further validation should include:

- More recordings and multiple speakers.
- Different accents and acoustic environments.
- Longer utterances and continuous speech.
- Repeated latency measurements.
- Memory consumption and CPU utilisation.
- Additional evaluation of out-of-domain language.

We would reconsider our deployment choice if another system consistently achieved lower WER while meeting the same median finish-delay budget on our target hardware.

Overall, the Day 3 experiments support our main conclusion: **for an interactive speech-recognition application, recognition accuracy must be evaluated together with latency, computational cost, and streaming behaviour.**