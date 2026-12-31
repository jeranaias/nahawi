<p align="center" dir="ltr"><span dir="rtl" lang="ar">بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ</span><br>
<sub>In the name of Allah, the Most Gracious, the Most Merciful.</sub></p>

<p align="center" dir="ltr"><span dir="rtl" lang="ar">الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ</span><br>
<sub>Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.</sub></p>

# Scoreboard

Who corrects written Arabic best: the strongest systems that we found on the standard tests, how large they are, and where each figure comes from. The numbers are F0.5, from 0 to 100, with the standard M2 scorer, unless a row says otherwise. Higher is better.

**Nahawi has no row yet.** Version 1 has no score with the standard scorer. Version 2 is being built, and gets its row after one run on the official test.

[The numbers to beat](#the-numbers-to-beat) · [The official test](#the-official-test) · [Counted again by us](#counted-again-by-us) · [What the tests measure](#what-the-tests-measure) · [Models](#models) · [Check it yourself](#check-it-yourself)

## The numbers to beat

The best published figure that we found on each test, by the makers' own count. Every number links to its source.

<!-- table: beat -->
| Test | What it is | With punctuation (official) | Without punctuation |
| --- | --- | --- | --- |
| **QALB-2014 dev** | 1,017 readers' comments | **[82.8](https://arxiv.org/abs/2511.14230)** ArbESC+ | **[89.8](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/ensembles/qalb14/dev.ensemble.seq2seq%2Bseq2edit%2Bseq2edit-nopnx-pnx%2Bgpt4o.txt.nopnx.m2)** 4-Ensemble |
| **QALB-2014 test** | 968 readers' comments | **[82.6](https://arxiv.org/abs/2511.14230)** ArbESC+ | **[89.6](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/ensembles/qalb14/test.ensemble.seq2seq%2Bseq2edit%2Bseq2edit-nopnx-pnx%2Bgpt4o.txt.nopnx.m2)** 4-Ensemble |
| **QALB-2015 test, native writers** | 920 readers' comments | **[84.6](https://arxiv.org/abs/2511.14230)** ArbESC+ | **[91.5](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/ensembles/qalb15/test.ensemble.seq2seq%2Bseq2edit%2Bseq2edit-nopnx-pnx%2Bgpt4o.txt.nopnx.m2)** 4-Ensemble |
| **QALB-2015 test, learners** | 158 essays | **[65.6](https://arxiv.org/abs/2511.14230)** ArbESC+ | **[62.9](https://github.com/CAMeL-Lab/arabic-gec/blob/8c7fb84f3ed84d1d30beb7080b02d0f6bfe1c5bf/gec/predictions/qalb15/seq2seq/bart%2Bged-43/qalb15_test-L2.preds.txt.nopnx.m2)** Seq2Seq++ |
| **ZAEBUC test** | 31 student essays | **[87.2](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/ensembles/zaebuc/test.ensemble.seq2seq%2Bseq2edit%2Bseq2edit-nopnx-pnx%2Bgpt4o.txt.m2)** 4-Ensemble | **[90.2](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/ensembles/zaebuc/test.ensemble.seq2seq%2Bseq2edit%2Bseq2edit-nopnx-pnx%2Bgpt4o.txt.nopnx.m2)** 4-Ensemble |
| **ZAEBUC-W2 test (2026)** | 15 student essays | **[81.1](https://aclanthology.org/2026.lrec-1.137/)** GPT-4o | not published |
| **Nahw-Passage (2026)** | 511 mistakes in 100 passages | **[71.6%](https://aclanthology.org/2026.eacl-long.296/)** of the mistakes corrected, GPT-4o |  |

- The two columns can hold different systems, since few makers publish both.
- ArbESC+'s 82.8 and 65.6 are as its paper prints them. Its precision and recall in the same rows give 81.4 and 65.4. On QALB-2014 dev, the best figure that can be counted again is the 4-Ensemble's [81.8](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/ensembles/qalb14/dev.ensemble.seq2seq%2Bseq2edit%2Bseq2edit-nopnx-pnx%2Bgpt4o.txt.m2).
- The ZAEBUC tests are small. A few sentences more or less move their scores a lot.
<!-- end -->

## The official test

QALB-2014, 968 comments, by the makers' own count. The columns count punctuation, as the official score does; the last one leaves it out. A number links to the makers' score file, or to the paper when there is none. We found no public outputs of ArbESC+ and STAGEET, so we cannot count them again.

<!-- table: test -->
| System | How it works | Weights | Precision | Recall | **F0.5** | F0.5 without punctuation |
| --- | --- | --- | --: | --: | --: | --: |
| [ArbESC+](https://arxiv.org/abs/2511.14230) | nine models; a logistic regression decides which of their edits stay | not stated | 90.3 | 61.6 | **[82.6](https://arxiv.org/abs/2511.14230)** |  |
| [4-Ensemble](https://arxiv.org/abs/2503.00985) | Seq2Seq++, SWEET², the SWEET cascade and GPT-4o; an edit stays when three of the four make it | 908M and GPT-4o | 89.7 | 60.2 | **[81.7](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/ensembles/qalb14/test.ensemble.seq2seq%2Bseq2edit%2Bseq2edit-nopnx-pnx%2Bgpt4o.txt.m2)** | [89.6](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/ensembles/qalb14/test.ensemble.seq2seq%2Bseq2edit%2Bseq2edit-nopnx-pnx%2Bgpt4o.txt.nopnx.m2) |
| [3-Ensemble](https://arxiv.org/abs/2503.00985) | the same without GPT-4o; two of three | 908M | 85.7 | 67.4 | **[81.3](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/ensembles/qalb14/test.ensemble.seq2seq%2Bseq2edit%2Bseq2edit-nopnx-pnx.txt.m2)** | [88.5](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/ensembles/qalb14/test.ensemble.seq2seq%2Bseq2edit%2Bseq2edit-nopnx-pnx.txt.nopnx.m2) |
| [SWEET cascade](https://arxiv.org/abs/2503.00985) | two taggers on AraBERTv02: letters twice, then punctuation | 270M | 84.5 | 67.7 | **[80.5](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/taggers/arabertv02/qalb14/pnx_seg/qalb14-nopnx-prune-30%2Bpnx-prune-20/compressed/subword-level/test.txt.2.pnx_edit.m2)** | [87.3](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/taggers/arabertv02/qalb14/pnx_seg/qalb14-nopnx-prune-30%2Bpnx-prune-20/compressed/subword-level/test.txt.2.pnx_edit.nopnx.m2) |
| [STAGEET-Sep](https://arxiv.org/abs/2608.28614) | four taggers, one for each kind of mistake | 540M | 86.0 | 62.8 | **[80.1](https://arxiv.org/abs/2608.28614)** |  |
| [SWEET²](https://arxiv.org/abs/2503.00985) | one tagger on AraBERTv02 for everything, run twice | 135M | 82.6 | 69.5 | **[79.6](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/taggers/arabertv02/qalb14/qalb14-prune-10/compressed/subword-level/test.txt.2.m2)** | [86.7](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/taggers/arabertv02/qalb14/qalb14-prune-10/compressed/subword-level/test.txt.2.nopnx.m2) |
| [Seq2Seq++](https://aclanthology.org/2023.emnlp-main.396/) | AraBART, told by a second model which words are wrong | 248M | 84.2 | 65.4 | **[79.6](https://github.com/CAMeL-Lab/arabic-gec/blob/8c7fb84f3ed84d1d30beb7080b02d0f6bfe1c5bf/gec/predictions/qalb14/seq2seq/bart%2Bged-43/qalb14_test.preds.txt.m2)** | [87.3](https://github.com/CAMeL-Lab/arabic-gec/blob/8c7fb84f3ed84d1d30beb7080b02d0f6bfe1c5bf/gec/predictions/qalb14/seq2seq/bart%2Bged-43/qalb14_test.preds.txt.nopnx.m2) |
| [STAGEET-MH](https://arxiv.org/abs/2608.28614) | one encoder with four heads | 135M | 84.7 | 63.6 | **[79.4](https://arxiv.org/abs/2608.28614)** |  |
| [Seq2Seq](https://aclanthology.org/2023.emnlp-main.396/) | AraBART alone | 139M | 84.0 | 64.7 | **[79.3](https://github.com/CAMeL-Lab/arabic-gec/blob/8c7fb84f3ed84d1d30beb7080b02d0f6bfe1c5bf/gec/predictions/qalb14/seq2seq/bart/qalb14_test.preds.txt.m2)** | [86.8](https://github.com/CAMeL-Lab/arabic-gec/blob/8c7fb84f3ed84d1d30beb7080b02d0f6bfe1c5bf/gec/predictions/qalb14/seq2seq/bart/qalb14_test.preds.txt.nopnx.m2) |
| [GPT-4o, 5 examples](https://arxiv.org/abs/2503.00985) | five examples in the prompt | closed | 81.5 | 65.5 | **[77.7](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/llms/gpt-4o/5-shot-en/qalb14/test.preds.txt.m2)** | [85.4](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/llms/gpt-4o/5-shot-en/qalb14/test.preds.nopnx.txt.m2) |

- ArbESC+ also learned from the training sets of QALB-2015 and ZAEBUC. CAMeL Lab trained its systems for this test on QALB-2014 alone.
- Weights are the makers' numbers. For Seq2Seq++ on this test they are its two parts, AraBART (139M) and a tagger on CAMeLBERT (109M).
- Not in the table: a thesis at the American University of Beirut (2026) gives 80.9 for one AraT5, 81.6 for an ensemble and 82.4 with GPT-4o "on QALB-test" ([abstract](https://hdl.handle.net/10938/35303)). It does not say which QALB test, and its text is closed until May 2028.
- Not in the table: a paper of 2025 gives an F1 of 92.1% on QALB-2014 ([abstract](https://doi.org/10.1007/s00521-025-11145-1)). The abstract does not name the scorer. The best F1 in this table is 75.5.
<!-- end -->

## Counted again by us

The development set of QALB-2014, 1,017 comments. We ran the standard scorer over the outputs that the makers published, everybody with the same program and the same settings. The last two columns count punctuation, the others leave it out. The range says how far the score can move by chance: the comments are drawn again 10,000 times.

<!-- table: dev -->
| System | Weights | Precision | Recall | **F0.5** | 95% range | The makers say | F0.5 with punctuation | The makers say |
| --- | --- | --: | --: | --: | --- | --: | --: | --: |
| 4-Ensemble | 908M and GPT-4o | 94.8 | 74.5 | **89.9** | 89.2 to 90.5 | [89.8](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/ensembles/qalb14/dev.ensemble.seq2seq%2Bseq2edit%2Bseq2edit-nopnx-pnx%2Bgpt4o.txt.nopnx.m2) | 81.9 | [81.8](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/ensembles/qalb14/dev.ensemble.seq2seq%2Bseq2edit%2Bseq2edit-nopnx-pnx%2Bgpt4o.txt.m2) |
| 3-Ensemble | 908M | 91.4 | 78.6 | **88.5** | 87.8 to 89.2 | [88.4](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/ensembles/qalb14/dev.ensemble.seq2seq%2Bseq2edit%2Bseq2edit-nopnx-pnx.txt.nopnx.m2) | 81.2 | [81.1](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/ensembles/qalb14/dev.ensemble.seq2seq%2Bseq2edit%2Bseq2edit-nopnx-pnx.txt.m2) |
| SWEET² NoPnx | 135M | 90.0 | 79.0 | **87.6** | 86.8 to 88.3 | [87.4](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/taggers/arabertv02/qalb14/pnx_seg/qalb14-nopnx-prune-30/compressed/subword-level/dev.txt.2.nopnx.m2) | 76.3 |  |
| SWEET cascade | 270M | 89.9 | 79.1 | **87.5** | 86.8 to 88.2 | [87.4](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/taggers/arabertv02/qalb14/pnx_seg/qalb14-nopnx-prune-30%2Bpnx-prune-20/compressed/subword-level/dev.txt.2.pnx_edit.nopnx.m2) | 80.4 | [80.3](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/taggers/arabertv02/qalb14/pnx_seg/qalb14-nopnx-prune-30%2Bpnx-prune-20/compressed/subword-level/dev.txt.2.pnx_edit.m2) |
| Seq2Seq++ | 248M and a morphological analyser | 89.2 | 80.9 | **87.4** | 86.7 to 88.1 |  | 79.7 | [79.5](https://github.com/CAMeL-Lab/arabic-gec/blob/8c7fb84f3ed84d1d30beb7080b02d0f6bfe1c5bf/gec/predictions/qalb14/seq2seq/bart%2Bmorph%2Bged-13/qalb14_dev.preds.txt.pp.m2) |
| SWEET² | 135M | 89.4 | 78.4 | **86.9** | 86.2 to 87.7 | [86.8](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/taggers/arabertv02/qalb14/qalb14-prune-10/compressed/subword-level/dev.txt.2.nopnx.m2) | 79.3 | [79.3](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/taggers/arabertv02/qalb14/qalb14-prune-10/compressed/subword-level/dev.txt.2.m2) |
| Seq2Seq | 139M | 89.1 | 77.6 | **86.5** | 85.8 to 87.3 |  | 78.9 | [78.7](https://github.com/CAMeL-Lab/arabic-gec/blob/8c7fb84f3ed84d1d30beb7080b02d0f6bfe1c5bf/gec/predictions/qalb14/seq2seq/bart/qalb14_dev.preds.txt.pp.m2) |
| Word list | not stated | 89.2 | 73.4 | **85.5** | 84.7 to 86.3 |  | 74.2 | [74.1](https://github.com/CAMeL-Lab/arabic-gec/blob/8c7fb84f3ed84d1d30beb7080b02d0f6bfe1c5bf/gec/predictions/qalb14/mle%2Bmorph/qalb14_dev.preds.txt.pp.m2) |
| GPT-4o | closed | 85.3 | 85.2 | **85.2** | 84.5 to 86.0 | [85.0](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/llms/gpt-4o/0-shot-en/qalb14/dev.preds.txt.nopnx.m2) | 75.5 | [75.2](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/llms/gpt-4o/0-shot-en/qalb14/dev.preds.txt.m2) |
| GPT-4o, 5 examples | closed | 84.5 | 85.9 | **84.8** | 84.0 to 85.5 | [84.5](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/llms/gpt-4o/5-shot-en/qalb14/dev.preds.txt.nopnx.m2) | 77.4 | [77.2](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/llms/gpt-4o/5-shot-en/qalb14/dev.preds.txt.m2) |

- SWEET² NoPnx was trained without the punctuation edits, so its score with punctuation is low by design.
- Seq2Seq++ is here AraBART with a morphological analyser and 13 kinds of mistakes. The makers' best version for this set, with AraT5 (502M), is missing: one comment kept the scorer busy for more than 15 minutes, and we stopped it. The makers give it [79.6](https://github.com/CAMeL-Lab/text-editing/blob/4d552ca3ae98029550f27fc52aa1b22883e16e61/gec/predictions/seq2seq/qalb14/dev.arat5%2Bmorph%2Bged-43.txt.m2) with punctuation.
- Every trained system, the word list too, learned from QALB's own training set: the same website, corrected in the same project as the tests. A system that learned elsewhere has the harder task.
<!-- end -->

## What the tests measure

<!-- table: facts -->
- **Punctuation is 39% of the official key.** A system that corrects everything else and leaves commas and full stops alone cannot pass 88.5.
- **The rest is mostly spelling.** Hamza alone is 47% of it, one other letter 15%, a space 14%, ta marbuta or alif maqsura 11%. The endings of case and number are 4%. A high score here says little about grammar.
- **Precision counts more than recall.** The 4-Ensemble finds 74% of the mistakes and the best single tagger 79%, but 95% of the 4-Ensemble's changes are right, against 90%, and so it leads by 2.3.
- **Our counts and the makers' differ by up to 0.3.** Their program gives a comment 30 seconds and then counts it as if nothing had been corrected. Ours waits. They also saved their outputs in that state: counted from these files, our program gives all 16 of their figures exactly.
<!-- end -->

What the two answer keys of the development set ask for:

<!-- table: key -->
| What is wrong | With punctuation | Without |
| --- | --: | --: |
| only punctuation | 6,568 (39.4%) |  |
| hamza | 4,761 (28.6%) | 4,764 (47.1%) |
| one other letter | 1,483 (8.9%) | 1,487 (14.7%) |
| a space, put in or taken out | 1,433 (8.6%) | 1,419 (14.0%) |
| ta marbuta or alif maqsura at the end of a word | 1,148 (6.9%) | 1,146 (11.3%) |
| two other letters | 371 (2.2%) | 383 (3.8%) |
| more than one word, or a whole word added or dropped | 365 (2.2%) | 381 (3.8%) |
| the accusative's alif at the end (-an) | 292 (1.8%) | 291 (2.9%) |
| more of the word | 145 (0.9%) | 150 (1.5%) |
| ending of the plural or dual (-ūn, -īn, -ān) | 93 (0.6%) | 93 (0.9%) |
| **all** | **16,659** | **10,114** |
<!-- end -->

The key without punctuation was made by a program from the corrected texts, not by people ([CAMeL Lab's page](https://github.com/CAMeL-Lab/arabic-gec/tree/8c7fb84f3ed84d1d30beb7080b02d0f6bfe1c5bf/data)).

## Models

What can be downloaded, and what a device would have to load.

<!-- table: models -->
| Model | What it is | MB | Licence |
| --- | --- | --: | --- |
| [CAMeL-Lab/text-editing-qalb14-nopnx](https://huggingface.co/CAMeL-Lab/text-editing-qalb14-nopnx) | SWEET cascade and SWEET² NoPnx | 539 | MIT |
| [CAMeL-Lab/text-editing-qalb14-pnx](https://huggingface.co/CAMeL-Lab/text-editing-qalb14-pnx) | SWEET cascade | 539 | MIT |
| [CAMeL-Lab/arabart-qalb14-gec-ged-13](https://huggingface.co/CAMeL-Lab/arabart-qalb14-gec-ged-13) | Seq2Seq++, the writer; it also needs CAMeL Tools' morphological analyser | 557 | MIT |
| [CAMeL-Lab/camelbert-msa-qalb14-ged-13](https://huggingface.co/CAMeL-Lab/camelbert-msa-qalb14-ged-13) | Seq2Seq++, the tagger | 434 | MIT |
| [alnnahwi/gemma-3-1b-arabic-gec-v1](https://huggingface.co/alnnahwi/gemma-3-1b-arabic-gec-v1) | Gemma 3 1B, tuned for correction; no figure on these tests | 2,000 | Gemma |
| [ar2a/daad-arabic-gec-litertlm](https://huggingface.co/ar2a/daad-arabic-gec-litertlm) | the same in 4 bits, for phones and browsers; no figure on these tests | 592 | Gemma |
<!-- end -->

## Check it yourself

Everything needs Python 3.10 or newer; the recount also needs numpy.

- **The figures of others:** `python benchmark/field/check.py --sources` fetches the makers' score files and the pages of the models, and compares figures, sizes and licences with this page. It lists the few figures that stand only in a paper, with their table, for you to look up.
- **Our counts:** `python benchmark/field/recount.py` fetches the outputs, the keys and the scorer from their makers, checks their SHA-256, and counts everything again. A few comments take minutes each, so this takes a while.
- **Our program:** `python benchmark/field/recount.py --makers` counts the files that the makers saved with their time limit. Every figure must be the one that they published. This takes a few minutes.
- **Without installing anything:** the workflow [Field](https://github.com/jeranaias/nahawi/actions/workflows/field.yml) does all of this on GitHub's machines. Fork the repository and press "Run workflow".
- **Any other output,** with its punctuation and one line for every comment, is counted the same way with `python benchmark/field/recount.py --file OUT.txt`. `--comments IN.txt` writes the comments to correct. Nahawi's own output will be counted like that.
- **The official test stays closed** until version 2 is finished, so that nothing can be tuned on it. Our programs read the development set only.
- **QALB** is free for research and evaluation and may not be passed on. This page and its programs hold numbers, no QALB text. By downloading it you accept [its licence](https://github.com/CAMeL-Lab/arabic-gec/blob/8c7fb84f3ed84d1d30beb7080b02d0f6bfe1c5bf/data/gec/QALB-0.9.1-Dec03-2021-SharedTasks/LICENSE.txt).

Is a figure wrong, or is a system missing? Please [open an issue](https://github.com/jeranaias/nahawi/issues) with a link to the source.

<p align="center" dir="ltr"><span dir="rtl" lang="ar">سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ</span><br>
<sub>Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)</sub></p>
