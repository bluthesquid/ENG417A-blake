# ENG417A-blake-eden

# Installation
To install and set up an environment with the proper dependencies, use "conda env create -f environment.yaml"

# Description
This code finetunes an ASR model (whisper-tiny), translation model (t5-efficient-base), and end-to-end model (whisper-tiny) using the AST split of Spanish data from YODAS-granary. To "create" a cascade model, outputs from the ASR model are input to the translation model. It then tests the models, also using examples YODAS-granary, and calculates the BLEU and ROUGE scores for the cascade and end-to-end model. It also outputs a subset of the test translations to be checked for lexical and morphological errors / check that you are getting useful results.

# Running
To recreate my results, you can run the code as-is. If you would like to adjust the epochs, number of batches, batch size, or learning rate, the hyperparameters are defined near the top of the code.
The number of epochs for the translation model is timezed by two manually in the function call, so adjust it there.
The number of tokens to generate are defined within each wrapper function for the models. If you are getting translations that are too short or repeating the same phrase, adjust the max tokens.

# Citation
If you use this code, cite as
  Blake, E. (2026). Cascade versus end-to-end speech translation: Spanish to English with limited data.
