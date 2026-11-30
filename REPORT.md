# Project S — Speech Recognition: Accuracy, Latency, and Language Information

**M2 ISD — Data Science**  
**Team:** Javier Peña Castaño, Johan Martin-Borret, Elias Rozier et Amine Ouatmani 
**Repository:** https://github.com/eliasrozier/m2-isd-data-science  
**Report status:** Draft for final review, 30 November 2026


## Task and constraints

The objective of Project S is to answer two related questions: **how much does language information improve acoustic speech recognition, and what computational cost does it introduce?** We also have to decide which recognition system to deploy on a CPU laptop for an interactive **push-to-talk assistant**. Recognition accuracy alone is not sufficient: users need early feedback, a short wait after releasing the recording button, and predictable performance on the target machine.

We approached this problem in three stages. **Day 1** implements a classical recogniser based on MFCC acoustic features, Gaussian Mixture Model–Hidden Markov Models (GMM-HMMs), and n-gram language models. **Day 2** evaluates pretrained neural speech recognisers and explicitly integrates an n-gram language model into CTC decoding. **Day 3** evaluates simulated and native streaming systems, integrates student models into a live demonstration, and applies an explicit deployment latency budget. Neural networks were used as pretrained models, not trained from scratch.

The practical constraints were:

- **Target hardware:** a laptop CPU, with no GPU required for deployment. Benchmark hardware is recorded in `results/results.jsonl`; results from different machines are not assumed directly comparable.
- **Quality:** word error rate (WER) for transcriptions; isolated-digit accuracy for the classical classification task.
- **Cost:** inference latency, real-time factor (RTF), active search states, model parameters, and streaming delays.
- **Deployment requirement:** a **200 ms maximum median finish delay** measured after speech release, expressed as `finish_p50 <= 0.2` seconds. This is a *median* requirement, not a strict maximum for every utterance.
- **Scientific reproducibility:** held-out evaluation, experiment metadata, logged results, public tests and figures showing trade-offs rather than a single accuracy ranking.

The project's principal finding is that language context can materially improve acoustic decoding, especially under noisy conditions, but decoding and repeated inference have computational costs. On the measured CPU streaming benchmark, a native streaming FastConformer provided the best combination of WER and final response delay under the chosen deployment budget.

## Method

### Day 1: Classical recognition and explicit language context

We extracted **Mel-frequency cepstral coefficients (MFCCs)** from audio and trained an independent left-to-right **GMM-HMM** for each digit. In an HMM, the hidden state sequence models the temporal progression through a word, while Gaussian mixtures model acoustic feature distributions within states. Model training uses the EM/Baum–Welch framework; the notebook also illustrates sensitivity to GMM initialisation and convergence to local optima.

For **isolated-digit recognition**, we computed each candidate word model's acoustic log-likelihood and selected the highest-scoring digit. We varied the number of HMM states and Gaussian mixtures to quantify the accuracy–latency–complexity trade-off. We evaluated acoustic degradations and an unseen-speaker split.

For **connected digits**, choosing the best word independently at each frame is inadequate: frame-level acoustic scores are noisy, and a word must progress through valid HMM states. We therefore constructed a **word-loop decoding graph** and used **Viterbi** to find the highest-scoring state sequence. The decoding score combines acoustic evidence and language information, with a language-model weight `λ` and a word insertion penalty `β`:

\[
S(W,X) = \log P(X\mid W) + \lambda\log P_{\mathrm{LM}}(W) + \beta |W|.
\]

We trained a **bigram language model** for connected-digit decoding. Separately, we implemented **n-gram orders 1–5** on an artificial grammar with second-order dependence, evaluating perplexity and smoothing. These are related but distinct experiments: the n-gram perplexity winner does not automatically replace the fixed bigram used in connected-digit word-loop decoding.

To reduce search complexity, we compared exact Viterbi against two beam-pruning policies: a **score beam**, which retains states within a threshold of the current best log score, and a **top-N beam**, which retains only the N highest-scoring states. We measured both recognition errors and the mean number of active states. The provided `prune` function is called at every frame; this is also verified by tests.

### Day 2: Neural acoustic models and CTC shallow fusion

We evaluated three pretrained model families: **Whisper Tiny English** (encoder–decoder), **wav2vec2-base-960h** (CTC), and **Moonshine Tiny**. The same LibriSpeech recordings and transcript normalisation were used for the compared configurations. We measured WER, per-request latency percentiles, real-time factor, and batching effects (`batch=1` versus `batch=16`).

We then isolated the role of an **explicit language model** with `facebook/wav2vec2-base-100h` and three decoding strategies:

1. **Greedy CTC:** at each acoustic frame, select the most probable token, collapse repetitions and remove blank symbols.
2. **CTC beam search without LM:** maintain several candidate prefixes and search for a high-probability output sequence.
3. **CTC beam search with a 3-gram LM:** rerank hypotheses using shallow fusion, combining acoustic and language probabilities plus a word bonus.

The CTC decoder evaluates a weighted objective of the form:

\[
S(W,X) = \log P_{\mathrm{CTC}}(W\mid X)
            + \alpha\log P_{\mathrm{LM}}(W) + \beta |W|.
\]

The interpolation weight `α`, word bonus `β`, and beam width were chosen **on development recordings only** and then evaluated **once** on held-out test recordings. This design avoids selecting hyperparameters based on the final test WER. Decoder-only timings are distinguished from full acoustic-model inference.

### Day 3: From offline recognition to streaming

We implemented **LocalAgreement-2**, a policy that periodically re-decodes an expanding audio prefix and commits only the stable common prefix agreed upon across successive hypotheses. We also implemented the streaming simulation clock, accounting for inference time, scheduling and potential processing backlog. The policy exposes a critical trade-off: shorter re-decoding intervals can deliver earlier partial hypotheses but may cause more computation and falling behind the incoming audio.

The native streaming reference, **FastConformer 114M INT8**, incrementally processes audio chunks instead of repeatedly re-decoding the entire prefix. The project compares these alternatives using:

- `wer_stream`: WER of the committed streaming output.
- `lag_p50` and `lag_p90`: median and 90th-percentile word-commitment delay relative to each word's reference end.
- `finish_p50`: median wait **after the user releases the button** for the final transcription.
- `rtf`: total computation divided by the audio duration.
- `behind_frac`: fraction of utterances where simulated processing falls behind incoming audio.

Finally, we integrated student systems into the provided `asr_demo` contract and compared recorded audio across backends, including our CTC + 3-gram decoder and LocalAgreement wrappers. This deployment demonstration is supplementary to the controlled morning streaming benchmark.

## Benchmark protocol

### Datasets and evaluation separation

| Stage | Data | Protocol | Metrics |
|---|---|---|---|
| D1 isolated | **FSDD**, 3,000 digit recordings | Standard split: 2,700 training / 300 test; 8 HMM configurations × 5 acoustic conditions; separate unseen-speaker evaluation | Accuracy, latency, RTF, parameters, training time |
| D1 n-grams | Synthetic second-order digit grammar | 50 / 500 / 5,000 training sequences; independent 1,000-sequence test | Perplexity, number of LM entries |
| D1 connected | Synthetic connected-digit utterances using FSDD word recordings | 150 utterances per domain; first 30 for insertion penalty tuning; remaining 120 for evaluation; matched/mismatched text and several SNRs | WER, decoding time |
| D1 beam | Connected-digit benchmark | Exact / score / top-N beam; clean and 15 dB | WER, search errors, active states, decoding time |
| D2 model zoo | **LibriSpeech test-clean** | Same 200 utterances, 3 model families, batch 1 and 16 on CPU | WER, RTF, latency p50/p90, model size |
| D2 CTC + LM | LibriSpeech; wav2vec2-base-100h | 200 utterances: 100 development / 100 held-out test | WER, decoding milliseconds per utterance |
| D3 streaming | LibriSpeech test-clean | Same 20 utterances, 2 re-decoded models × 3 steps plus native reference | WER, lag p50/p90, finish p50, RTF, backlog |
| D3 live validation | Single team recording, 14.568 seconds | Same recording replayed across available backends; FastConformer measured live | WER, first partial, post-release final latency, RTF |

### Metric interpretation

**Word error rate** is defined as `(substitutions + deletions + insertions) / number of reference words`; lower is better. Its sampling uncertainty matters, especially on the single-utterance D3 demonstration. **Accuracy** for isolated digits is the fraction of correctly classified files and should not be compared numerically with connected-speech WER. **Latency** is hardware-sensitive and should be reported with percentiles instead of only means. **RTF** below one is evidence of faster-than-real-time total processing but does not by itself imply rapid partial updates or low finalisation delay.

The experiment scripts append structured records to `results/results.jsonl` and preserve the source configuration, `cfg_milestone`, timestamp, metrics and hardware. `DECISIONS.md` links scientific claims back to these records and the figures. A previous version of the D3 streaming rows had `cfg_milestone=untagged`; the team subsequently reported correcting those seven labels. The final checked-out JSONL should be verified before submission.

## Pareto analysis

### D1 — Acoustic-model complexity and language information

On clean, standard FSDD evaluation, representative GMM-HMM results were:

| Configuration | Accuracy | Latency | Parameters |
|---|---:|---:|---:|
| S2M2 | 97.33% | 7.21 ms | 3,683 |
| **S3M2** | **98.33%** | **9.40 ms** | **5,313** |
| S5M2 | 99.00% | 13.18 ms | 8,633 |
| S8M2 | 99.00% | 16.72 ms | 13,763 |

We selected **S3M2 for isolated-digit recognition** as an accuracy–latency compromise: compared with S5M2, it reduces measured latency by approximately 29% and parameters by 38%, at a cost of 0.67 accuracy percentage points. The higher-accuracy S5M2 remains non-dominated against S3M2 on accuracy versus latency and is the **provided standard model in connected-digit experiments**. We do not claim that S3M2 was demonstrated optimal for connected-digit decoding.

The standalone language-model experiment showed an optimal tested perplexity of **5.046** for the **add-k trigram** trained on 5,000 synthetic sequences. The synthetic grammar depends on the previous two digits, so additional n-gram history is not intrinsically useful here; higher orders also suffer sparsity.

In connected-digit recognition, a **matched bigram** strongly improved WER:

| Condition | Acoustic-only WER | Best matched bigram WER | Bigram settings |
|---|---:|---:|---|
| Clean | 4.12% | **1.81%** | λ=32, β=−150 |
| 15 dB | 46.13% | **18.95%** | λ=64, β=−100 |
| 10 dB | 59.47% | **29.32%** | λ=64, β=−60 |

At 15 dB with *mismatched* language, the baseline and best LM WER were **43.12%** and **39.09%**, showing a much smaller within-domain improvement. The matched/mismatched evaluations generate different sequences, so they are not controlled paired comparisons of the exact same utterances.

For search, **score beam 400** kept the exact WER without observed search errors in both clean and 15 dB evaluations, while reducing mean active states from ~52.51 to ~39.86 (clean) and ~45.42 (15 dB). This demonstrates an improvement in search-state cost, **not necessarily wall-clock speed**, which did not consistently decrease in the measured Python implementation.

**Figures:** `results/figures/isolated_digits.png`, `results/figures/connected_digits_lm.png`, `results/figures/beam_search.png`.

### D2 — Pretrained recognition and explicit LM gains

On CPU and the same 200 LibriSpeech test-clean utterances (`batch=1`):

| Pretrained model | WER | RTF | Median request latency |
|---|---:|---:|---:|
| Whisper Tiny English | 4.97% | 0.133 | 823 ms |
| **wav2vec2-base-960h** | **3.32%** | **0.057** | **306 ms** |
| Moonshine Tiny | 3.61% | 0.080 | 448 ms |

We therefore selected **wav2vec2-base-960h at batch size 1** as the most attractive measured **offline** acoustic model. This is not the final streaming-deployment decision. The batch-16 wav2vec2 WER of **24.47%**, compared with **3.32%** at batch 1, is anomalous and remains an unresolved benchmark/implementation concern rather than an established characteristic of batching.

The controlled CTC decoding experiment on a different checkpoint, `wav2vec2-base-100h`, showed:

| Held-out test decoder | WER | Decoding cost / utterance |
|---|---:|---:|
| Greedy CTC | 5.92% | 0.35 ms |
| Beam, no LM | 6.19% | 9.21 ms |
| **Beam + 3-gram** | **3.93%** | **7.03 ms** |

The best **development** configuration was `alpha=0.5`, `beta=1.0`, `beam=10` (dev WER ~3.46%). We used it without retuning on the held-out 100-utterance test set. Adding explicit language information reduced test WER by **1.99 percentage points**, or **approximately 33.6% relative**, compared with greedy. Beam alone did not help on this test. The extra ~6.7 ms per utterance is the *decoder-only* cost, not the full neural forward pass. This is clear evidence that explicit language context can help a CTC acoustic model, although the gain is domain-dependent.

**Figure:** `results/figures/asr_pareto.png`. The CTC decoder sweep is additionally documented in the D2 afternoon notebook and logged JSONL rows.

### D3 — Streaming deployment under a 200 ms budget

All seven streaming configurations were tested on the same 20 LibriSpeech utterances:

| Model / policy | WER stream | `finish_p50` | `lag_p50` | RTF | Behind fraction |
|---|---:|---:|---:|---:|---:|
| Whisper Tiny / LA-2, step 0.5 s | 5.22% | 2.271 s | 2.523 s | 1.507 | 1.00 |
| Whisper Tiny / LA-2, step 1 s | 5.22% | 1.512 s | 2.538 s | 0.861 | 0.10 |
| Whisper Tiny / LA-2, step 2 s | 4.70% | 1.105 s | 3.707 s | 0.516 | 0.00 |
| wav2vec2 / LA-2, step 0.5 s | 3.39% | 0.768 s | 1.178 s | 0.718 | 0.15 |
| wav2vec2 / LA-2, step 1 s | 3.39% | 0.563 s | 1.960 s | 0.458 | 0.00 |
| wav2vec2 / LA-2, step 2 s | 3.39% | 0.472 s | 3.213 s | 0.273 | 0.00 |
| **FastConformer 114M INT8, native** | **2.09%** | **0.150 s** | **0.674 s** | **0.283** | **0.00** |

**FastConformer** is the only tested system satisfying the **200 ms median finish-delay budget**, while also achieving the lowest observed streaming WER. It dominates all six local-agreement configurations on the stated *WER versus finish delay* objectives. Its word-lag p90 was 0.861 s. Our deployed choice is therefore **`reference/fastconformer-114M-int8`**. The selection is recorded in `results/pareto.yaml`:

```yaml
quality: {column: wer_stream, direction: min}
cost: {column: finish_p50, direction: min}
budget: 0.2
claimed_front: [reference/fastconformer-114M-int8]
chosen: reference/fastconformer-114M-int8
```

**Figure:** `results/figures/streaming_pareto.png`. Note that the existing streaming plot shows WER against **commitment lag**, whereas the formal deployment decision uses **finish delay**. These are different useful latency views; a supplementary WER–`finish_p50` plot with a 0.2 s budget line would display the exact constrained decision more directly.

## Pipeline

The completed project connects several methods through a consistent workflow:

```text
Audio recording
  ├── Classical D1: MFCC → GMM-HMM emission likelihoods
  │                  → word-loop Viterbi + optional bigram + beam pruning
  │                  → digit or connected-digit transcript
  │
  ├── Neural D2: pretrained waveform-to-text model
  │                 ├── Whisper / Moonshine recognition
  │                 └── wav2vec2 CTC emissions → greedy / beam / 3-gram fusion
  │                 → offline transcript
  │
  └── Deployment D3:
          ├── offline model repeatedly decoded with LocalAgreement-2
          └── native FastConformer streaming transducer
          → partial word commitments → final transcript after release

All branches → benchmark metrics → results/results.jsonl
             → Pareto comparisons → DECISIONS.md / results/pareto.yaml
             → live ASR demo and final deployment decision
```

The shared evaluation harness performs audio loading, distortion generation where applicable, text normalisation, timing and JSONL logging. Student implementations focus on the scientific algorithms rather than rewriting benchmark infrastructure. The six notebooks—`d1_morning`, `d1_afternoon`, `d2_morning`, `d2_afternoon`, `d3_morning`, `d3_afternoon`—illustrate feature extraction, EM, HMM paths, beam search, CTC labels, LM fusion, local agreement, clock scheduling, and live-system behaviour. The executable scripts provide the graded records; notebook figures alone are not the ground truth for all benchmark claims.

The D3 demonstration registers student backends including `student/ctc+3gram` and LocalAgreement wrappers, alongside provided offline and native references. In a 14.568 s controlled recording, FastConformer live produced **14.29% WER, RTF 0.302, first partial at ~1.63 s and final result ~0.235 s after release**. Whisper Base + partials achieved **4.76% WER** but at **RTF 3.788 and 41.61 s final delay**. This illustrates why low WER alone cannot determine an interactive deployment decision. Because native FastConformer was run live and other backends mostly via replay, these latencies are not perfectly equivalent and should not override the controlled D3 morning experiment.

## Limits

### Dataset representativeness and uncertainty

FSDD contains isolated digits and a small speaker population, while the connected-digit corpus is synthetic. The n-gram grammar is deliberately simple and second-order. Consequently, D1 conclusions reveal the value of acoustic and linguistic context **within these controlled conditions**, not performance on arbitrary natural conversations. An isolated-digit test set of 300 examples has limited resolution (one changed prediction changes accuracy by about 0.33 percentage points). Small observed differences between HMM configurations may not be statistically conclusive.

Neural model selection uses LibriSpeech **test-clean**, which does not represent all accents, spontaneous speech, far-field microphones, noisy rooms, or target deployment domains. D3 streaming uses 20 utterances, giving a useful controlled comparison but still limited precision. The live-demo WER comes from a **single recording**; even a few word errors substantially alter its percentage and cannot establish a general accuracy ranking.

### Language-model domain dependence

The D1 matched bigram gains are larger than those under mismatched text. A model of common digit transitions can bias decoding towards expected but incorrect sequences if the user's true language differs. In D2, a 3-gram improved held-out test WER on a particular wav2vec2 checkpoint and LibriSpeech domain, but it does not automatically generalise to technical vocabulary, accented speech or other domains. Beam search without LM offered no gain in the D2 test, reinforcing the need to measure rather than assume the benefit of a more complex search.

### Computational and evaluation limitations

The large wav2vec2 WER difference between batch 1 and 16 (**3.32% versus 24.47%**) needs investigation. Plausible causes include padding, attention masking, length handling, or output/reference pairing; its source has **not** been established. It is inappropriate to infer that batching intrinsically damages CTC accuracy from this observation alone.

Timing depends on CPU, thread configuration, warm-up, model load, and software dependencies. The D2 model-zoo benchmark and later WSL2 streaming benchmarks recorded different execution environments, so the headline selection uses only the directly comparable **within-stage** results. The 3-gram timing counts decoding, not the acoustic forward pass. Beam pruning reduced active-state counts but did not consistently improve measured execution time in this small implementation.

LocalAgreement provides intermediate hypotheses but can repeatedly compute the same features and create backlogs, especially for models unsuited to incremental processing. A native transducer avoids much of this redundant re-decoding. The D3 `finish_p50` objective is a **median**, so individual utterances may exceed the 200 ms budget: the controlled live recording measured 235 ms. Also, `finish_p50` is not the same as `lag_p50` (delay in committing individual words) or the time to the first partial.

### Required additional controlled limits study

**Before final submission, document one explicitly controlled limits study beyond simply citing existing benchmarks, as required by `SUBJECT.md`.** A strong low-cost option is to compare **the same selected D2 CTC model with greedy and 3-gram decoding on clean versus deliberately noisy versions of the same held-out recordings**, keeping model/checkpoint, utterance set, decoder settings and hardware fixed. Report paired WER and decoding-time changes; this would directly test whether the LM's observed benefit survives acoustic degradation. Alternatively, formalise the already logged D1 *matched versus mismatched* comparison as the controlled limits study, but clearly disclose that the generated utterance sets differ by domain and therefore cannot isolate LM mismatch on identical audio. **No new experiment is claimed to have been performed here.**

## Reproducibility

The project is distributed through the team Git repository and uses a Python virtual environment. Typical setup:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/fetch_data.py
```

Detailed platform-specific setup, model downloads and optional dependencies should follow the current `README.md`. CTC 3-gram decoding requires `pyctcdecode` and KenLM bindings; a previous dependency conflict involved `pyctcdecode` requiring NumPy below 2 while other packages required newer NumPy. The reproducible version constraints of the final environment should be verified rather than guessed. Older `scripts/fetch_data.sh` had a path-resolution error that was fixed in the project history.

**Tests and smoke check:**

```bash
pytest -m d1 -v
pytest -m d2 -v
pytest -m d3 -v
pytest -m stretch -v
bash run_smoke.sh
```

The team's latest reported `bash run_smoke.sh` output was **35 passed, 16 warnings, in 17.48 s**. Warnings originated from a NumPy deprecation in `hmmlearn` and an outdated NVIDIA driver for optional CUDA initialization. They did not fail tests. The team also reported that `pytest -m stretch -v` passes. This confirms **test success**, not the validity of all scientific claims. Inspect the actual `run_smoke.sh` to determine whether it performs a small end-to-end pipeline in addition to running tests; the final requirement is under ten minutes.

**Main benchmark commands** (run only when intentionally creating new measurements, because scripts append to the JSONL):

```bash
export DSP_MILESTONE=d1
python -m speech.run_classical_baseline --fsdd data/fsdd/recordings --part isolated --states 2 3 5 8 --mixes 1 2
python -m speech.run_classical_baseline --fsdd data/fsdd/recordings --part lm --lm_sizes 50 500 5000 --max_order 5
python -m speech.run_classical_baseline --fsdd data/fsdd/recordings --part connected --n_utts 150
python -m speech.run_classical_baseline --fsdd data/fsdd/recordings --part beam --n_utts 150
python -m speech.run_classical_baseline --fsdd data/fsdd/recordings --part plot

export DSP_MILESTONE=d2
python -m speech.asr_benchmark --n 200 --batch 1 16 --device cpu
python -m speech.ctc_lm --librispeech data/LibriSpeech --model facebook/wav2vec2-base-100h --arpa data/lm/3-gram.pruned.1e-7.arpa --n 200 --device cpu

export DSP_MILESTONE=d3
python -m speech.streaming_sim --librispeech data/LibriSpeech --n 20 --device cpu
python -m asr_demo.server
```

The latest shared local measurement log contained **379 JSONL records**: 48 `gmm_isolated`, 30 `ngram_lm`, 88 `gmm_connected`, 56 `gmm_beam`, 8 `asr`, 43 `ctc_decoding`, 7 `asr_streaming`, 16 `demo`, and 83 `demo_replay`. The team subsequently reported relabelling the seven previously `untagged` streaming records as `d3`. The latest live repository and exact file state should be checked before citing these as committed deliverables.

Version control uses the `dev` branch for development, with `main` protected by the team's workflow. The team reports that annotated tags **`d1`, `d2`, `d3` are present**, and that tests and figures have been checked. The **`final`** tag should be created only after this report, `slides.pdf`, README contribution information, and all required results are committed and verified. Historical D1/D2 tags may precede subsequent code fixes and results; their exact contents should be inspected if the instructor checks each tag independently.

### Contributions

- **Johan Martin-Borret + Amine Ouatmani —  Day 1 :** Implementation of the classical speech recognition pipeline (GMM-HMM, Viterbi decoding, n-gram language models and beam pruning). Evaluation of acoustic robustness and the impact of language models on recognition accuracy.

- **Amine Ouatmani + Johan Martin-Borret — Day 2 :** Benchmarking of pretrained ASR models on CPU, comparing WER, latency and computational cost. Implementation and evaluation of CTC decoding with beam search and a 3-gram language model.

- **Elias Rozier + Javier Peña — Day 3 (Morning) :** Implementation of LocalAgreement and streaming simulation, including timing and latency measurements. Benchmarking of native streaming and re-decoding approaches, followed by the final deployment decision using Pareto analysis.

- **Javier Peña + Elias Rozier — Day 3 (Afternoon) & Final Evaluation :** Integration of ASR backends into the interactive demonstration, implementation and testing of streaming sessions, and comparison of live and replay performance. Analysis of experimental limitations and preparation of the live demonstration for the final presentation.
Collaborative work included defining comparable evaluation protocols, interpreting acoustic and language-model trade-offs, evaluating streaming behaviour and discussing the deployment decision. All members should be able to explain the implementation and results during the 15-minute defence and subsequent questions.

**Conclusion.** The project shows that explicit language information can substantially improve speech decoding but also affects search complexity, latency and robustness to domain mismatch. A useful model cannot be selected solely by accuracy. On the team's benchmark and the stated **200 ms median finish-delay budget**, the native **FastConformer 114M INT8** was the supported deployment choice. The main scientific limitations concern restricted evaluation domains, small streaming samples, batching anomalies, and distinctions between offline, simulated-streaming and live measurement protocols.
