# ENG417A-blake-eden

# Installation
To install, use
  conda env create -f environment.yaml

# Description
This code finetunes an ASR model (whisper-tiny), translation model (NLLB-200 distilled 600M), and end-to-end model (whisper-tiny) using the AST split of Spanish data from YODAS-granary. To "create" a cascade model, outputs from the ASR model are input to the translation model. It then tests the models, also using YODAS-granary, by calculating the BLEU score for the cascade model and end-to-end model. It also outputs a subset of the test translations to be checked for lexical and morphological errors, which are anonymized with random IDs. IDs are correlated to the proper model in a separate .csv file.

# Running
To run this code,

# Citation
If you use this code, cite as
  Blake, E. (2026). Comparing cascade and end-to-end translation models for Spanish to English
