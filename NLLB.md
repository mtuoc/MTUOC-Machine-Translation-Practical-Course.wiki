## 1. Introduction

NLLB (No Language Left Behind) is a multilingual neural machine translation model. This means that the same model can translate from and to many languages (in the case of the NLLB model, more than 200; the complete list of languages is provided in the appendix). The MTUOC-server can deploy this model and performs the download automatically. However, when launching the model, we must specify which language pair we require (although if we change it later, it will not be necessary to download the model again). 

To learn more about this model, you can read the following article: 

[NLLB Team. Scaling neural machine translation to 200 languages. Nature 630, 841–846 (2024).](https://doi.org/10.1038/s41586-024-07335-x)

## 2. Starting NLLB in MTUOC-server

To start the MTUOC-server using an NLLB model we need to configure 2 files:

**config-server.yaml***

We simply need to set the **MTEngine** field to **NLLB**

```
MTengine: NLLB
...
```

**config-NLLB.yaml**

We have to configure the following parameters:

```
NLLB:
  model: facebook/nllb-200-distilled-600M
  #A HuggingFace repository folder for the  model or full or relative path to a local ./NLLB-FT-model
  src_lang: eng_Latn
  tgt_lang: spa_Latn
  device: cpu
  beam_size: 5
  num_hypotheses: 5
```

Firstly, we must state the model. The NLLB model is distributed in several sizes:

* facebook/nllb-200-distilled-600M
* facebook/nllb-200-1.3B
* facebook/nllb-200-distilled-1.3B
* facebook/nllb-200-3.3B

You can also set a local path (both full or relative) to an already downloaded model or a fine-tuned one.
