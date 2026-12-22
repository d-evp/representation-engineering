# Research log

## 2026-12-22 — Stage 0

**Objective.** Establish a local environment, load Qwen2.5-0.5B-Instruct, and identify the purpose and dimensions of its major modules.

**Setup.** Reused `.venv312` and its registered Jupyter kernel with Python 3.12.16, PyTorch 2.2.2, and Transformers 4.46.3. The Mac has an Intel Core i5, four cores, and 8 GB RAM. PyTorch reported both CUDA and MPS unavailable. Used CPU with FP32 parameters and loaded the existing Hugging Face snapshot `7ae557604adf67be50417f59c2c2f167def9a775` from cache. This let the session proceed when the volume reported 442 MiB available and the checkpoint alone was about 942 MiB.

**Prediction.** With hidden width 896 and 14 query heads, each head should have width 64. Two key-value heads should give 128 output features for each key and value projection. For a linear layer PyTorch stores the weight as `(out_features, in_features)`.

**Observations.** The printed model has 24 decoder blocks, RoPE, RMSNorm, and a gated MLP with SiLU and intermediate width 4,864. The query weight was `(896, 896)` and the key and value weights were each `(128, 896)`. The embedding and output weight objects were identical. The model had 494,032,768 parameter elements occupying 1,976,131,072 bytes (1.840 GiB) in FP32. An equivalent two-byte representation would use 0.920 GiB for parameters. The model vocabulary had 151,936 rows and the tokenizer exposed 151,665 entries.

**Verification.** A direct model load succeeded. The command sandbox disallowed socket binding for a Jupyter kernel. The notebook schema was validated and its cells were executed using IPython in the selected Python environment.

**Open questions for the learner.** Can I derive a decoder block's parameter count including biases and normalisation scales? Can I explain why leaving a model in evaluation mode still allows differentiation?

**Sources.** [Checkpoint configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/config.json) · [Qwen2 implementation in Transformers 4.46.3](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/qwen2/modeling_qwen2.py)

## 2026-12-22 — Stage 1

**Objective.** Trace ordinary text and chat messages through Qwen's tokenizer and inspect padded batch inputs.

**Setup and prediction.** Reused the Stage 0 Python environment and the cached tokenizer. The fast tokenizer exposes a BPE model. We expected leading spaces and casing to affect the selected pieces, and the chat template to introduce additional tokens.

**Observations.** The plain sentence `"The capital of France is"` produced five IDs, `[785, 6722, 315, 9625, 374]`, and decoded exactly to the input. `"France"` produced `[49000]`, `" France"` produced `[9625]`, and `"france"` produced `[1626, 681]`. Qwen's template inserted a default system message, role markers, and an assistant prefix, yielding 34 IDs. With the assistant prefix disabled it yielded 31. A batch of `"France"` and the full sentence had input and attention mask tensors of shape `(2, 5)` with valid lengths 1 and 5.

**Interpretation.** ID differences reflect the tokenizer's segmentation and vocabulary lookup. Even the same user text can yield a different model input when wrapped in the chat template. For later activation comparisons, record the template and formatting alongside the text.

**Open questions for the learner.** Can I recover each unpadded sequence from the mask? Can I explain why repeated occurrences of the same written word can use different token IDs?

**Sources.** [Hugging Face BPE walkthrough](https://huggingface.co/learn/llm-course/chapter6/5) · [Transformers chat templates](https://huggingface.co/docs/transformers/v4.46.3/en/chat_templating) · [Qwen tokenizer configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/7ae557604adf67be50417f59c2c2f167def9a775/tokenizer_config.json)

## 2026-12-22 — Stage 2

**Objective.** Reproduce the token embedding lookup and compare the geometry of a small sample of Qwen's token vectors.

**Setup and prediction.** Used the CPU FP32 checkpoint from Stage 0. The formula `X0[b, i] = E[T[b, i]]` predicts that a `(1, 5)` ID tensor yields a `(1, 5, 896)` activation and that equal IDs select identical rows. The sample for PCA uses 24 strings that each resolve to one vocabulary ID. The NumPy SVD is applied to the mean-centred sample without normalising individual token vectors.

**Observations.** The weight had shape `(151936, 896)`. Direct indexing matched the embedding module exactly in IPython. The last two positions of `"Paris Paris Paris"` shared ID 12095 and equal embeddings. The first two principal components explained 33.3% of variance in the selected rows, and the plot rendered using Matplotlib's noninteractive backend. The cosine similarity of `" happy"` with `" sad"` was 0.3477, compared with 0.3096 for `" happy"` and `" joy"`.

**Interpretation.** The lookup selects a fixed vector for each ID. Later hidden states can differ for occurrences of the same ID because of context and position. PCA fits the selected sample and the first two directions retain only a portion of its variance, so the chart is exploratory.

**Open questions for the learner.** Can I recover the whole input's embeddings with one indexing operation? Can I explain why magnitude changes Euclidean distance but leaves cosine similarity unchanged under positive rescaling?

**Sources.** [PyTorch Embedding](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html) · [Qwen2 source](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/qwen2/modeling_qwen2.py) · [NumPy SVD](https://numpy.org/doc/1.26/reference/generated/numpy.linalg.svd.html)

## 2026-12-22 — Stage 3

**Objective.** Identify where Qwen saves hidden states and extract final-prompt-token representations across depth.

**Setup and predictions.** Reused the cached CPU FP32 checkpoint and called the decoder directly with hidden-state collection enabled and key/value caching disabled. Each residual update preserves shape `(B, n, d)`. Equal token IDs should have identical embeddings. Once the model has processed the prefix, their hidden states can differ.

**Observations.** For the five-token France prompt, the decoder returned 25 tensors of shape `(1, 5, 896)`. The first equalled the embedding lookup exactly. The last equalled `last_hidden_state`. In the installed source, the loop records block inputs, and final RMSNorm runs before the last tensor is appended. For the matching bank IDs at positions 1 and 5, cosine went from 1.0000 at the lookup to 0.5807 after final RMSNorm. For the final token in the France and Germany prompts, it went from 1.0000 to 0.9180.

**Interpretation.** The comparisons show that fixed token IDs can have different contextual states. The bank example varies both the prefix and token position. The final point in a depth plot includes the effect of final RMSNorm.

**Verification and next exercise.** Validated the notebook format and executed the code cells in IPython with the project environment and a noninteractive plotting backend. Verified the final-token extraction checks separately. The notebook leaves that extraction to the learner.

**Sources.** [Qwen2 forward in Transformers 4.46.3](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/qwen2/modeling_qwen2.py#L874-L930) · [Zou et al., Equation 1](https://arxiv.org/html/2310.01405#S3.SS1.SSS1)
