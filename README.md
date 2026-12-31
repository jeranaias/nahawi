<p align="center" dir="ltr"><span dir="rtl" lang="ar">بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ</span><br>
<sub>In the name of Allah, the Most Gracious, the Most Merciful.</sub></p>

<p align="center" dir="ltr"><span dir="rtl" lang="ar">الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى نَبِيِّنَا مُحَمَّدٍ وَعَلَى آلِهِ وَصَحْبِهِ أَجْمَعِينَ</span><br>
<sub>Praise be to Allah, Lord of all worlds, and prayers and peace be upon our Prophet Muhammad and upon his family and all his companions.</sub></p>

<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/title-dark.svg">
    <img alt="نَحْوِي Nahawi" src="docs/readme/title-light.svg" width="460">
  </picture>
</h1>

<p align="center">Nahawi, "the grammarian", will correct written Arabic: spelling, punctuation and grammar.<br>
<b>Version 2 is being built</b> from scratch, to run in the browser beside <a href="https://github.com/jeranaias/harakat">Harakat</a>, which writes the vowel marks.<br>
<b>Here today:</b> who corrects Arabic best, every figure with its source, and a program that counts any system.</p>

<p align="center">
  <a href="https://github.com/jeranaias/nahawi/actions/workflows/field.yml"><img alt="Field: the figures are checked against their sources" src="https://github.com/jeranaias/nahawi/actions/workflows/field.yml/badge.svg?branch=main"></a>
  <a href="#where-nahawi-stands"><img alt="Version 2: being built" src="https://img.shields.io/badge/version%202-being%20built-f59e0b"></a>
  <a href="SCOREBOARD.md"><img alt="Scorer: the standard M2 scorer" src="https://img.shields.io/badge/scorer-standard%20M2-38bdf8"></a>
  <a href="LICENSE"><img alt="Licence: MIT" src="https://img.shields.io/badge/licence-MIT-0ea5e9"></a>
</p>

<p align="center">
  <b><a href="SCOREBOARD.md">Scoreboard</a></b> ·
  <b><a href="#count-your-own-system">Count your own system</a></b> ·
  <b><a href="#what-goes-wrong-in-written-arabic">What goes wrong</a></b> ·
  <b><a href="#where-nahawi-stands">Where Nahawi stands</a></b>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/task-dark.svg">
    <img alt="Animation: three Arabic sentences as people type them, with the mistakes underlined, and then as they should be, with the corrected letters in green. Drawn by hand to show the task; not the output of a model." src="docs/readme/task-light.svg" width="640">
  </picture>
</p>

## The field today

<!-- table: chart -->
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme/field-dark.svg">
    <img alt="Chart: 10 systems on the official test of QALB-2014, from ArbESC+, 82.6, to GPT-4o, 5 examples, 77.7. Nahawi 2 is being built and has no place yet. The numbers are in SCOREBOARD.md." src="docs/readme/field-light.svg" width="640">
  </picture>
</p>
<!-- end -->

<!-- table: short -->
- **To beat: 82.6.** ArbESC+ joins nine models, and its outputs are not public. The best that anyone can count again is 81.7: four systems that vote, GPT-4o among them.
- **One model alone** reaches 79.6 (SWEET², 135M weights).
- **We found no small one.** The smallest single model with a score on these tests is a [download of 539 MB](https://huggingface.co/CAMeL-Lab/text-editing-qalb14-nopnx). Version 2 is meant to run in a web page.
- **Most mistakes are small.** Punctuation is 39% of the corrections that the development set asks for, and hamza 29%. The endings of case and number are 2%, so a high score says little about grammar.
<!-- end -->

**[SCOREBOARD.md](SCOREBOARD.md)** has the rest: seven tests, how each system works and how large it is, our own counts of the outputs that the makers published, and what can be downloaded.

## What goes wrong in written Arabic

<!-- table: wrong -->
| What is wrong | As typed | Corrected | Share |
| --- | --: | --: | --: |
| commas, full stops and the like | <span dir="rtl" lang="ar">وصل الوفد أمس</span> | <span dir="rtl" lang="ar">وصل الوفد أمس.</span> | 39.4% |
| hamza | <span dir="rtl" lang="ar">اعلنت</span> | <span dir="rtl" lang="ar">أعلنت</span> | 28.6% |
| one other letter | <span dir="rtl" lang="ar">هاذا</span> | <span dir="rtl" lang="ar">هذا</span> | 8.9% |
| a space | <span dir="rtl" lang="ar">عبدالرحمن</span> | <span dir="rtl" lang="ar">عبد الرحمن</span> | 8.6% |
| ta marbuta or alif maqsura | <span dir="rtl" lang="ar">الحكومه</span> | <span dir="rtl" lang="ar">الحكومة</span> | 6.9% |
| the alif of the ending -an | <span dir="rtl" lang="ar">كان الجو جميل</span> | <span dir="rtl" lang="ar">كان الجو جميلا</span> | 1.8% |
| the ending of a plural or dual | <span dir="rtl" lang="ar">وصل المهندسين</span> | <span dir="rtl" lang="ar">وصل المهندسون</span> | 0.6% |
| the rest |  |  | 5.3% |

The shares are of all corrections in the official answer key: 16,659 in the 1,017 readers' comments of QALB-2014's development set. The examples are ours.
<!-- end -->

## Count your own system

With Python 3.10 or newer, on the development set of QALB-2014:

```bash
pip install numpy
python benchmark/field/recount.py --comments IN.txt   # the comments to correct
your-system < IN.txt > OUT.txt                        # one line for every comment
python benchmark/field/recount.py --file OUT.txt      # with and without punctuation
```

It is the standard M2 scorer, without its time limit, and it adds a range that says how far the score can move by chance. From the files that CAMeL Lab published it gives all of their figures exactly. The comments, the key and the scorer come from CAMeL Lab's repositories, not from here; by downloading them you accept [QALB's licence](https://github.com/CAMeL-Lab/arabic-gec/blob/8c7fb84f3ed84d1d30beb7080b02d0f6bfe1c5bf/data/gec/QALB-0.9.1-Dec03-2021-SharedTasks/LICENSE.txt).

The workflow [Field](https://github.com/jeranaias/nahawi/actions/workflows/field.yml) checks every number on these pages on GitHub's machines. [How to do that yourself](SCOREBOARD.md#check-it-yourself).

## Where Nahawi stands

- **Version 2** is being built from scratch, small enough for the browser. It claims no score until one is measured with the standard scorer on the official test, and that test stays closed until version 2 is finished.
- **Version 1**, December 2025 to January 2026, was a research prototype with 124M parameters. Its scores came from a home-made measure and are withdrawn; its weights no longer exist. Its code and notes are kept in [legacy/](legacy/).

## Licences

- **Code and pages:** MIT, see [LICENSE](LICENSE).
- **QALB:** free for research and evaluation, and not to be passed on. This repository holds numbers, none of its text.

Is a figure wrong, or is a system missing? Please [open an issue](https://github.com/jeranaias/nahawi/issues) with a link to the source.

<p align="center" dir="ltr"><span dir="rtl" lang="ar">سُبْحَانَ رَبِّكَ رَبِّ الْعِزَّةِ عَمَّا يَصِفُونَ ۝ وَسَلَامٌ عَلَى الْمُرْسَلِينَ ۝ وَالْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ</span><br>
<sub>Glory be to your Lord, the Lord of might, above all that they ascribe to Him. Peace be upon the messengers. And praise be to Allah, Lord of all worlds. (Quran 37:180-182)</sub></p>
