# Report on Log-Likelihood Training of a Non-Autoregressive Text Summarization Model Incorporating a CRF Layer, Using GLAT

## Motivation for the calculation

### The Need for Research into Non-Autoregressive Models

Currently, the mainstream approach in generative AI is the autoregressive model. Generating text with an autoregressive model requires iterating a transformer decoder a number of times equal to the number of words in the generated text, which demands significant computational resources and time. To ensure that users are not kept waiting, such systems must be designed for high speed—a requirement that, on top of the already substantial need for computational resources, makes the systems quite expensive. In contrast, the non-autoregressive model presented here—which incorporates a Conditional Random Field (CRF) layer—enables high-speed inference even on less costly hardware, thanks to the application of appropriate approximations (specifically, top-k and low-rank approximations) to the CRF layer. Consequently, non-autoregressive models are a suitable choice when a relatively affordable system is required. Further research into non-autoregressive models is therefore highly desirable.

### Non-Autoregressive Model Computation in Image Captioning

We have previously evaluated whether non-autoregressive image captioning models incorporating a CRF layer allow for fast inference, and assessed their level of accuracy.

#### Computational Report on a Non-Autoregressive Image Captioning Model Incorporating a CRF Layer (Log-Likelihood Training)

https://qiita.com/toshiouchi/items/90dbbb667d101d901d1e

#### Computational Report on a Non-Autoregressive Image Captioning Model Incorporating a CRF Layer (Reinforcement Learning)

https://qiita.com/toshiouchi/items/3a24b9d6c5b4bc8f0de6

As a result, it was found that inference is fast while maintaining a reasonable level of accuracy.

### On Log-Likelihood Learning in Text Summarization

In this work, we trained a non-autoregressive model for text summarization that incorporates a Conditional Random Field (CRF) layer, using log-likelihood maximization. During standard training, a discontinuity appeared in the language metric graphs at approximately 1.8 epochs; the generated text began to consist of repeated [EOS] tokens, and the model ceased to learn effectively thereafter. Through various experiments, we found that integrating GLAT (Guided Latent Attention) into the training process yielded successful results, which we report here.

![Screenshot from 2026-11-20 17-41-37.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/739e7ca0-bebf-4899-b38c-32996777a173.png)

## Computing environment

### Regarding GPUs and Computation Time

The GPU used—an older model—was a single RTX A6000 with 48GB of memory. The computation took approximately three days.

### About Training Data

I used the CNN/DailyMail dataset for training. Since performing training directly on the raw text data would result in significant overhead—due to the time required for loading and tokenization during each run—I pre-processed the data by tokenizing it and saving the results as pickle files. The code used to prepare this data is available in a notebook named `build_data.ipynb` on GitHub. If I recall correctly, I ran this script after downloading the CNN/DailyMail dataset from Kaggle.

### Regarding Repetition Suppression

In non-autoregressive text generation, it is known that generated text can exhibit word repetition. I opted not to incorporate repetition suppression into the CRF training process—which relies on maximizing log-likelihood—as doing so proved difficult. The backward pass was performed as it would be in standard log-likelihood-based CRF training. During training, I applied repetition suppression when generating text via the Viterbi algorithm for monitoring purposes. Furthermore, during evaluation, I also incorporated repetition suppression into the Viterbi-based generation process used to compute language metrics. There are two approaches to repetition suppression: one using `repeat_penalty` and another using `candidate` sets. For further details, please refer to the following resource:

https://qiita.com/toshiouchi/items/b7fcac13f0012ec4d3ad

## On Non-Autoregressive Text Summarization Models Incorporating a CRF Layer

### Model

The model architecture is as follows:

```
BERT + transformer_decoder + layer_norm + linear + CRF layer
```

The input to the BERT component consists of articles from the CNN/Daily Mail dataset, processed using the BERT tokenizer and truncated to 512 tokens. The training data (ground truth) consists of the corresponding highlights from the CNN/Daily Mail dataset, truncated to 128 tokens. The output sequence length from BERT is 512; this serves as the "memory" input to the `transformer_decoder`, while the target (`tgt`) input has a sequence length of 128. We utilized the `transformer_decoder` implementation from PyTorch. The output of the `transformer_decoder` has a sequence length of 128 (with a shape of `(batch_size, 128, d_model=1024)`). This output is passed through a layer normalization (`layer_norm`) and a linear transformation to produce a tensor of shape `(batch_size, 128, len(tokenizer))`, which is then fed into the CRF layer.

For the CRF layer, we used a modified version of the implementation found here:

https://arxiv.org/pdf/2102.08220

https://github.com/yxuansu/NAG-BERT/tree/main

Specifically, we utilized the `_compute_score` (for the numerator of the likelihood) and `_compute_normalizer` (for the denominator) functions directly from the referenced GitHub repository. We modified the `forward` method to incorporate a mechanism for suppressing repetitions within the Viterbi algorithm. The output of the Viterbi algorithm in the CRF layer has a shape of `(batch_size, 128)`.

### Regarding Text Length Prediction

In non-autoregressive text summarization, the model often struggles to generate coherent text unless the length of the output is specified. To address this, during training, we set the target text length to the length of the ground-truth text (excluding padding tokens) and used this value to train a text length prediction function. The implementation is as follows:

```
Definition:
self.length_prediction_linear = nn.Linear(dim_embedding, max_target_length + 1).to(device)

Execution:
predicted_text_logits = self.length_prediction_linear(memory[:, 0, :])
(where 'memory' is the output from BERT)

Loss Function:
loss_length = criterion_length(predicted_text_logits, target_text_length)
(where 'target_text_length' is the length of the ground-truth text)
```

Rather than predicting the length value directly, the model is trained to predict logits corresponding to lengths ranging from 0 to 128.

### Regarding GLAT

In the model description, while the `memory` input to the `transformer_decoder` is the output from BERT, it may not be immediately clear what the `tgt` input is. Essentially, the `tgt` input looks like this:

```
[CLS],[MASK],[MASK]…[MASK],[SEP],[EOS],[EOS],[PAD]…[PAD]
-------------------Text Length--------------
----------------------------128--------------------------
```

However, in the initial stages of training, this `tgt` input makes the learning process too difficult. GLAT addresses this by mixing in a certain percentage of ground-truth tokens among the `[MASK]` tokens. Specifically, for the first 5 out of 10 epochs, a portion of the `[MASK]` tokens are replaced with the actual ground-truth tokens. Starting with 80% ground-truth tokens, this proportion is reduced linearly to 0% by the end of the 5th epoch.

### Regarding Approximations

In this calculation, we employ both top-k and low-rank approximations within the CRF layer. I will provide a brief explanation of each.

#### Low-rank approximation

The transition matrix is ​​originally of size (vocab_size, vocab_size). Since a matrix of this size is too large (with a typical `vocab_size` of 32k), we employ a low-rank approximation, decomposing the transition matrix as `transition_matrix = matmul( E1, E2.transpose ).transpose`. Here, `E1 = nn.Embedding(vocab_size, low_rank=32)` and `E2 = nn.Embedding(vocab_size, low_rank=32)`, which reduces the size from `vocab_size * vocab_size` to `2 * vocab_size * low_rank` (where `low_rank=32`).

#### Regarding Top-k Approximation

The output from BERT is passed through `layer_norm` and a linear layer to obtain emission probabilities, which have the shape `(batch_size, seq_len, vocab_size)`. Incorporating a CRF transition matrix—representing transitions from sequence position $i-1$ to $i$—would result in a matrix of shape `(vocab_size, vocab_size)`. Since the BERT tokenizer’s vocabulary size exceeds 32,000, such a transition matrix would be computationally expensive and time-consuming; therefore, we seek to reduce its dimensionality. To achieve this, we employ a top-k approximation, focusing only on the top `beam = 256` emission scores at each sequence position.

This is performed as follows:

`beam_emission_scores, beam_targets = torch.topk(emissions, beam, 2)`

```python
beam_transition_score1 = E1(beam_targets[:, :-1])  # B x (T-1) x K x D
beam_transition_score2 = E2(beam_targets[:, 1:])   # B x (T-1) x K x D
beam_transition_matrix = torch.bmm(
    beam_transition_score1.view(-1, beam, low-rank),
    beam_transition_score2.view(-1, beam, low-rank).transpose(1, 2))
beam_transition_matrix = beam_transition_matrix.view(batch_size, -1, beam, beam) # bsz, seq_len, beam, beam
```
As a result, the transition matrix—`beam_transition_matrix`—takes the shape `(batch_size, seq_len - 1, beam=256, beam=256)`, which helps save both computational resources and processing time.



## Regarding the calculations

These are the programs `bert_large_18_5trial_glat.ipynb` and `graph_bert_large_18_5trial_glat.ipynb`.

### Configuration Values

The total number of epochs is 10, and the batch size is 24. The lengths of the data loaders are: `len(train_dataloader) = 11964` and `len(val_dataloader) = 42`.

The parameters are as follows:
```
lr_bert = 1.0677805054996179e-05 (learning rate for BERT)
lr_td = 0.0001404696142205931 (learning rate for the transformer_decoder)
lr_emission = 7.5432814081631705e-06 (learning rate for the LayerNorm and linear layers following the transformer_decoder)
lr_crf = 0.00011594577401432891 (learning rate for the CRF layer)
lr_others = 0.00011993337517254489 (learning rate for all other components)
clip_grad_threshold = 4.584536582378958 (gradient clipping threshold)
weight_decay = 0.002445456885753439 (weight decay for AdamW)
```

The loss is defined as:
```
loss = 1.0 * crf_loss + ce_coef * ce_loss + length_coef * loss_length
```
Here, `ce_loss` is the cross-entropy loss between the output of the LayerNorm and linear layers (following the transformer_decoder) and the target text, while `loss_length` represents the loss associated with the text length. Here are the values:

```
#crf_coef = 1.0
ce_coef = 0.6488161409440697 * 3, 
length_coef = 0.529782234041065 * 3 
```

For `repeat_penalty`, I have set it as follows:

```
repeat_penalty = 0.04
```

### Calculation result

#### glat. A graph showing the proportion of correct answers for a single `tgt` input.

![Screenshot from 2026-11-20 18-38-04.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/25b81ba8-59e7-430c-b2ad-7ba4ef95e149.png)


#### Loss Graph

![Screenshot from 2026-11-21 18-43-47.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/7a6b0028-89a6-4eed-be16-c47f59bf950c.png)

![Screenshot from 2026-11-21 18-44-10.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/b3014842-3ec3-4137-9dae-b21ee15ccde8.png)

![Screenshot from 2026-11-21 18-45-35.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/a951ec12-e76f-47c5-b006-b2e201c88589.png)

![Screenshot from 2026-11-21 18-45-50.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/7c6cf6a4-5056-4461-8448-17fd9082089d.png)


#### Graphs for each language metric

![Screenshot from 2026-11-21 18-46-08.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/0673d887-63fe-4fc6-8637-15e18fba8ce9.png)

![Screenshot from 2026-11-21 18-46-24.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/a82b2417-ca4f-4e81-aa0e-6f5ebd5c221c.png)

![Screenshot from 2026-11-21 18-46-38.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/3863ee41-6e9e-4c1a-9f1d-99a092676f7a.png)

![Screenshot from 2026-11-21 18-46-53.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/135451d0-7151-4cb5-9794-57a0c31bed6d.png)

![Screenshot from 2026-11-21 18-47-09.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/218afbe0-3a1e-4b1a-bffb-e59efa2341c3.png)

![Screenshot from 2026-11-21 18-47-29.png](https://qiita-image-store.s3.ap-northeast-1.amazonaws.com/0/2958180/52d86b0d-8c0d-409e-9a05-434add477f9d.png)


## Test results using test data

The program is bert_large_18_glat_test.ipynb.

### repeat_penalty = 0.04, cand = 0

#### Index
```
rouge1      :0.380
rouge2      :0.112
rougeL      :0.268
bert_score  :0.812
bleu        :0.144
wer         :0.692   
repeat_count:0.687
```
#### Generated text
```
input: [CLS] by. associated press. published :. 14 : 11 est, 25 october 2013. |. updated :. 15 : 36 est, 25 october 2013. the bishop of the fargo catholic diocese in north dakota has exposed potentially hundreds of church members in fargo, grand forks and jamestown to the hepatitis a virus in late september and early october. the state health department has issued an advisory of exposure for anyone who attended five churches and took communion. bishop john folda ( pictured ) of the fargo catholic diocese in north dakota has exposed potentially hundreds of church members in fargo, grand forks and jamestown to the hepatitis a. state immunization program manager molly howell says the risk is low, but officials feel it ' s important to alert people to the possible exposure. the diocese announced on monday that bishop john folda is taking time off after being diagnosed with hepatitis a. the diocese says he contracted the infection through contaminated food while attending a conference for newly ordained bishops in italy last month. symptoms of hepatitis a include fever, tiredness, loss of appetite, nausea and abdominal discomfort. fargo catholic diocese in north dakota ( pictured ) is where the bishop is located. [SEP] [unused1] [unused1]

hypo: [CLS] bishop john strokea has chad haitian diocese cathedral southeast grand north carolina in october in september priest nausea hepatitis. he minnesota through the maryland infection to treat pastor meat department. he says he is being eating sick asthma sufferingtine and last month. [SEP] [unused1] [unused1]

target: [CLS] bishop john folda, of north dakota, is taking time off after being diagnosed. he contracted the infection through contaminated food in italy. church members in fargo, grand forks and jamestown could have been exposed. [SEP] [unused1] [unused1]

```

### repeat_penalty = 0.0, cand = 6
#### Index
```
rouge1      :0.363
rouge2      :0.0941
rougeL      :0.252
bert_score  :0.802
bleu        :0.131
wer         :0.696   
repeat_count:3.20
```
#### Generated text
```
input: [CLS] by. associated press. published :. 14 : 11 est, 25 october 2013. |. updated :. 15 : 36 est, 25 october 2013. the bishop of the fargo catholic diocese in north dakota has exposed potentially hundreds of church members in fargo, grand forks and jamestown to the hepatitis a virus in late september and early october. the state health department has issued an advisory of exposure for anyone who attended five churches and took communion. bishop john folda ( pictured ) of the fargo catholic diocese in north dakota has exposed potentially hundreds of church members in fargo, grand forks and jamestown to the hepatitis a. state immunization program manager molly howell says the risk is low, but officials feel it ' s important to alert people to the possible exposure. the diocese announced on monday that bishop john folda is taking time off after being diagnosed with hepatitis a. the diocese says he contracted the infection through contaminated food while attending a conference for newly ordained bishops in italy last month. symptoms of hepatitis a include fever, tiredness, loss of appetite, nausea and abdominal discomfort. fargo catholic diocese in north dakota ( pictured ) is where the bishop is located. [SEP] [unused1] [unused1]

hypo: [CLS] bishop john strokea of the wisconsin baptist clergy kansas nebraska has been maine. pastor dakota and grand north carolina in october. he minnesota. the sick. the sick. he says he department infection to sick asthma being nausea hepatitis and low. [SEP] [unused1] [unused1]

target: [CLS] bishop john folda, of north dakota, is taking time off after being diagnosed. he contracted the infection through contaminated food in italy. church members in fargo, grand forks and jamestown could have been exposed. [SEP] [unused1] [unused1]
```

### repeat_penalty = 0.0, cand = 0
#### Index
```
rouge1      :0.294
rouge2      :0.104
rougeL      :0.243
bert_score  :0.790
bleu        :0.136
wer         :0.708   
repeat_count:27.4
```
#### Generated text
```
Test phase.
progress : 0.023809523809523808 rouge1_mean: 0.2833564877510071 rouge2_mean: 0.10885143280029297 rougeL_mean: 0.23729801177978516 bert_score_mean: 0.7806825637817383 bleu_score_mean: 0.13317720592021942 wer_mean: 0.6898708343505859 rc_mean 32.0

Test phase.
input: [CLS] by. associated press. published :. 14 : 11 est, 25 october 2013. |. updated :. 15 : 36 est, 25 october 2013. the bishop of the fargo catholic diocese in north dakota has exposed potentially hundreds of church members in fargo, grand forks and jamestown to the hepatitis a virus in late september and early october. the state health department has issued an advisory of exposure for anyone who attended five churches and took communion. bishop john folda ( pictured ) of the fargo catholic diocese in north dakota has exposed potentially hundreds of church members in fargo, grand forks and jamestown to the hepatitis a. state immunization program manager molly howell says the risk is low, but officials feel it ' s important to alert people to the possible exposure. the diocese announced on monday that bishop john folda is taking time off after being diagnosed with hepatitis a. the diocese says he contracted the infection through contaminated food while attending a conference for newly ordained bishops in italy last month. symptoms of hepatitis a include fever, tiredness, loss of appetite, nausea and abdominal discomfort. fargo catholic diocese in north dakota ( pictured ) is where the bishop is located. [SEP] [unused1] [unused1]

hypo: [CLS] bishop john strokea has chad haitian diocese cathedral southeast grand north carolina priest nausea hepatitis in october in october priest nausea hepatitis infection nausea hepatitis is nausea hepatitis is nausea hepatitis is nausea hepatitis is nausea hepatitis is nausea hepatitis is nausea hepatitis is low. [SEP] [unused1] [unused1]

target: [CLS] bishop john folda, of north dakota, is taking time off after being diagnosed. he contracted the infection through contaminated food in italy. church members in fargo, grand forks and jamestown could have been exposed. [SEP] [unused1] [unused1]

```

https://github.com/toshiouchi/text_summarize_glat
