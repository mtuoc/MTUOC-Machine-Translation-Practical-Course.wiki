## 1. Introduction

NLLB (No Language Left Behind) is a multilingual neural machine translation model. This means that the same model can translate from and to many languages (in the case of the NLLB model, more than 200; the complete list of languages is provided in the appendix). The MTUOC-server can deploy this model and performs the download automatically. However, when launching the model, we must specify which language pair we require (although if we change it later, it will not be necessary to download the model again). 

To learn more about this model, you can read the following article: 

[NLLB Team. Scaling neural machine translation to 200 languages. Nature 630, 841–846 (2024).](https://doi.org/10.1038/s41586-024-07335-x)

## 2. Starting NLLB in MTUOC-server

To start the MTUOC-server using an NLLB model we need to configure 2 files:

**config-server.yaml**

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

Firstly, we must state the **model**. The NLLB model is distributed in several sizes:

* facebook/nllb-200-distilled-600M
* facebook/nllb-200-1.3B
* facebook/nllb-200-distilled-1.3B
* facebook/nllb-200-3.3B

You can also set a local path (both full or relative) to an already downloaded model or a fine-tuned one.

The source language code (**scr_lang**) and target language code (**tgt_lang**) should be set, following the available languages and codes on Annex 1.


## Annex 1. Available languages and codes

| Language | Code |
| :--- | :--- |
| Adamawa Fulfulde | fub_Latn |
| Adamorobe | adr_Latn |
| Adangme | ada_Latn |
| Adhola | adh_Latn |
| Aekyom | aqy_Latn |
| Africàans | afr_Latn |
| Aghem | agq_Latn |
| Akan | aka_Latn |
| Akebu | keu_Latn |
| Akoose | bss_Latn |
| Alabama | aao_Latn |
| Alemany | deu_Latn |
| Amhàric | amh_Ethi |
| Anglès | eng_Latn |
| Apurinã | apu_Latn |
| Àrab Estàndard Modern | arb_Arab |
| Àrab Algerià | arq_Arab |
| Àrab Marroquí | ary_Arab |
| Àrab Tunisià | aeb_Arab |
| Àrab de l'Iraq | acm_Arab |
| Àrab del Llevant (Nord) | apc_Arab |
| Àrab Egipci | arz_Arab |
| Àrab Sudà | apd_Arab |
| Are | maew_Latn |
| Ashaninka | cjo_Latn |
| Asu | asa_Latn |
| Asua | sj_Latn |
| Asturià | ast_Latn |
| Avar | ava_Cyrl |
| Aymara | ayr_Latn |
| Azerbaidjanès (Nord) | azj_Latn |
| Azerbaidjanès (Sud) | azb_Arab |
| Bafanji | bfj_Latn |
| Bamanankan | bam_Latn |
| Banjarese | bjn_Latn |
| Basaa | bas_Latn |
| Basc | eus_Latn |
| Bats | bbl_Latn |
| Bavarès | bar_Latn |
| Beja | bej_Latn |
| Bemba | bem_Latn |
| Bengalí | ben_Beng |
| Bhili | bhb_Deva |
| Bielorús | bel_Cyrl |
| Bikol | bik_Latn |
| Birmanès | mya_Mymr |
| Boko | bqc_Latn |
| Búlgar | bul_Cyrl |
| Cabilenc | kab_Latn |
| **Català** | **cat_Latn** |
| Cebuà | ceb_Latn |
| Chechen | che_Cyrl |
| Coreà | kor_Latn |
| Croat | hrv_Latn |
| Danès | dan_Latn |
| Dari | prs_Arab |
| Dioula | dyu_Latn |
| Dinka (Sud-oest) | dik_Latn |
| Edo | bin_Latn |
| Estonià | est_Latn |
| Ewondo | ewo_Latn |
| Farsi / Persa (Oest) | pes_Arab |
| Fijià | fij_Latn |
| Filipí (Tagalog) | tgl_Latn |
| Finès | fin_Latn |
| Fon | fon_Latn |
| Francès | fra_Latn |
| Friülà | fur_Latn |
| Ga | gaa_Latn |
| Gallec | glg_Latn |
| Georgià | kat_Geor |
| Gilbertes | gil_Latn |
| Grec | ell_Grek |
| Guaraní | grn_Latn |
| Gujarati | guj_Gujr |
| Haitenc | hat_Latn |
| Haussa | hau_Latn |
| Hebreu | heb_Hebr |
| Hindi | hin_Deva |
| Hongarès | hun_Latn |
| Igbo | ibo_Latn |
| Ilocà | ilo_Latn |
| Indonesi | ind_Latn |
| Irlandès | gle_Latn |
| Islàndès | isl_Latn |
| Italià | ita_Latn |
| Japonès | jpn_Jpan |
| Javanès | jav_Latn |
| Karakalpak | kaa_Latn |
| Kanuri | krc_Latn |
| Kazan Tatar | stat_Cyrl |
| Kaqchikel | cak_Latn |
| Kashmiri (Àrab) | kas_Arab |
| Kashmiri (Devanagari) | kas_Deva |
| Kazakh | kaz_Latn |
| Khmer | khm_Khmer |
| Kikuyu | kik_Latn |
| Kituba | ktu_Latn |
| Kimbundu | kmb_Latn |
| Kinyarwanda | kin_Latn |
| Kirguís | kir_Cyrl |
| Komi | kpv_Cyrl |
| Konkani | knn_Deva |
| Konzo | kng_Latn |
| Krio | kri_Latn |
| Kurdi (Kurmanji) | kmr_Latn |
| Kurdi (Sorani) | ckb_Arab |
| Ladino | lad_Latn |
| Lao | lao_Laoo |
| Letó | lav_Latn |
| Lingala | lin_Latn |
| Lituà | lit_Latn |
| Lombardo | lmo_Latn |
| Luganda | lug_Latn |
| Luyia | luy_Latn |
| Macedoni | mkd_Cyrl |
| Maithili | mai_Deva |
| Malai (Escriptura Llatina) | zsm_Latn |
| Malayalam | mal_Mlym |
| Maltès | mlt_Latn |
| Marathi | mar_Deva |
| Maori | mri_Latn |
| Meithei | mni_Beng |
| Minangkabau (Jawi) | min_Arab |
| Minangkabau (Llatí) | min_Latn |
| Mongi | mon_Cyrl |
| Neerlandès / Holandès | nld_Latn |
| Nepalès | nep_Deva |
| Noruec Bokmål | nob_Latn |
| Noruec Nynorsk | nno_Latn |
| Nuer | nus_Latn |
| Oriya | ory_Orya |
| Oromo | orm_Latn |
| Papiament | pap_Latn |
| Pastu | pbt_Arab |
| Polonès | pol_Latn |
| Portuguès | por_Latn |
| Punjabi (Gurmukhi) | pan_Guru |
| Quítxua | quy_Latn |
| Romanès | ron_Latn |
| Romanx | roh_Latn |
| Rundi | run_Latn |
| Rus | rus_Cyrl |
| Samoà | smo_Latn |
| Sango | sag_Latn |
| Santali | sat_Olck |
| Serbi | srp_Cyrl |
| Shan | shn_Mymr |
| Shona | sna_Latn |
| Sicilià | scn_Latn |
| Silesià | szl_Latn |
| Somalí | som_Latn |
| Sòrab (Alt) | hsb_Latn |
| Sòrab (Baix) | dsb_Latn |
| Sotho (Sud) | sot_Latn |
| **Castellà / Espanyol** | **spa_Latn** |
| Sundanès | sun_Latn |
| Suec | swe_Latn |
| Swahili | swh_Latn |
| Tàmil | tam_Taml |
| Tailandès | tha_Thai |
| Telugu | tel_Telu |
| Tetum | tet_Latn |
| Tibet | bod_Tibt |
| Tigrinya | tir_Ethi |
| Tok Pisin | tpi_Latn |
| Tonga | tog_Latn |
| Tswana | tsn_Latn |
| Tumbuka | tum_Latn |
| Turc | tur_Latn |
| Turcman | tuk_Latn |
| Txecc | ces_Latn |
| Twi | twi_Latn |
| Ucraïnès | ukr_Cyrl |
| Uigur | uig_Arab |
| Urdu | urd_Arab |
| Uzbek | uzn_Latn |
| Venda | ven_Latn |
| Vietnamita | vie_Latn |
| Waray | war_Latn |
| Wolof | wol_Latn |
| Xhosa | xho_Latn |
| Xinès (Simplificat) | zho_Hans |
| Xinès (Tradicional) | zho_Hant |
| Yiddish | ydd_Hebr |
| Yoruba | yor_Latn |
| Zulu | zul_Latn |

