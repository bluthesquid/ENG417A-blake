from transformers import (AutoTokenizer, AutoModelForSeq2SeqLM, WhisperProcessor, WhisperForConditionalGeneration, WhisperTokenizer)
from datasets import load_dataset
import torch
from tqdm import tqdm
import evaluate

#import the models
asr_processor = WhisperProcessor.from_pretrained("openai/whisper-tiny")
asr_tokenizer = WhisperTokenizer.from_pretrained("openai/whisper-tiny", language="spanish", task="transcribe")
asr_model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny")

trans_tokenizer = AutoTokenizer.from_pretrained("google/t5-efficient-base")
trans_model = AutoModelForSeq2SeqLM.from_pretrained("google/t5-efficient-base")

e2e_processor = WhisperProcessor.from_pretrained("openai/whisper-tiny")
forced_decoder_ids = e2e_processor.get_decoder_prompt_ids(language = "spanish", task = "translate")
e2e_tokenizer = WhisperTokenizer.from_pretrained("openai/whisper-tiny", language="spanish", task="translate")
e2e_model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny")

#load dataset
ds = load_dataset("espnet/yodas-granary", "Spanish", streaming=True)

#hyperparameters
#increase num_batches or epochs to see more examples training, batch_size is to conserve RAM
lr=5e-5
epochs = 3
batch_size = 10
num_batches = 200
num_test_batches = 10
device = 'cuda' if torch.cuda.is_available() else 'cpu'

#get smaller portions of the ast split (we need the translations)
ds = ds['ast']
train_dataset = ds.take(batch_size*num_batches)
ds = ds.skip(batch_size*num_batches)
test_dataset=ds.take(batch_size*num_test_batches)

#all our optimizers
asr_optimizer = torch.optim.AdamW(asr_model.parameters(), lr=lr, weight_decay=0)
trans_optimizer = torch.optim.AdamW(trans_model.parameters(), lr=lr, weight_decay=0)
e2e_optimizer = torch.optim.AdamW(e2e_model.parameters(), lr=lr, weight_decay=0)


#function definitions
#preprocessing for each model type

def asr_preprocess_data(examples):
  samples = examples['audio']
  if len(torch.tensor([sample['sampling_rate'] for sample in samples]).unique()) == 1:
    sampling_rate = samples[0]['sampling_rate']
  else:
    raise ValueError('Not all examples have the same sampling rate!')

  inputs = asr_processor([sample['array'] for sample in samples], sampling_rate=sampling_rate, return_tensors='pt')
  inputs['labels'] = asr_tokenizer(examples['text'], padding=True, return_tensors='pt').input_ids
  return inputs

def trans_preprocess_data(examples):
  text = [f'translate Spanish to English: {target}' for target in examples['text']]
  inputs = trans_tokenizer(examples['text'], text_target=examples['translation_en'], padding=True, return_tensors='pt')

  return inputs

def e2e_preprocess_data(examples):
  samples = examples['audio']
  if len(torch.tensor([sample['sampling_rate'] for sample in samples]).unique()) == 1:
    sampling_rate = samples[0]['sampling_rate']
  else:
    raise ValueError('Not all examples have the same sampling rate!')
  inputs = e2e_processor([sample['array'] for sample in samples], sampling_rate=sampling_rate, return_tensors='pt')
  inputs['labels'] = e2e_tokenizer(examples['translation_en'], padding=True, return_tensors='pt').input_ids

  return inputs
  #also gets used during testing loop

#wrapper to train each model
def train_model(model, dataset, optimizer, preprocessor, num_epochs, batch_size, num_batches, device):
  device = 'cuda' if torch.cuda.is_available() else 'cpu'
  model.to(device)

  train_dataset=dataset.map(preprocessor, batched=True, batch_size=batch_size, remove_columns=list(dataset.features.keys()))

  #training loop
  for epoch in range(num_epochs):
    dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size)

    with tqdm(dataloader) as t:
      for i, batch in enumerate(t):
        batch = {k: v.to(device) for k, v in batch.items()}
        optimizer.zero_grad(set_to_none=True)

        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        optimizer.step()

        #so we don't train on all 8m examples
        if i >= num_batches:
          break
  #for conserving GPU
  model.to('cpu')

#wrapper for using the cascade model
def cascade_quoteunquote_model(input, device):
  asr_model.to(device)
  trans_model.to(device)

  #asr model half
  asr_ids = asr_model.generate(**input)
  transcription = asr_processor.batch_decode(asr_ids, skip_special_tokens = True)
  #format to put into translation model
  transcription = [f'translate Spanish to English: {target}' for target in transcription]
  trans_input = trans_tokenizer(transcription, padding=True, return_tensors='pt')
  trans_input = {k: v.to(device) for k, v in trans_input.items()}
  #translation model half
  trans_tokens = trans_model.generate(**trans_input,max_new_tokens=100)
  output = trans_tokenizer.batch_decode(trans_tokens,skip_special_tokens = True)

  return output

#wrapper for the e2e model so it looks prettier
def e2e_wrapper(input, device):
  e2e_model.to(device)
  ids = e2e_model.generate(**input, forced_decoder_ids=forced_decoder_ids)
  output = e2e_tokenizer.batch_decode(ids, skip_special_tokens = True)

  return output

#train cascade models
train_model(asr_model, train_dataset, asr_optimizer, asr_preprocess_data, epochs, batch_size, num_batches, device)
train_model(trans_model, train_dataset, trans_optimizer, trans_preprocess_data, epochs*2, batch_size, num_batches, device)
  #note twice as many epochs for translation model -- if using a proper one, this is likely unecessary
#train the e2e model
train_model(e2e_model, train_dataset, e2e_optimizer, e2e_preprocess_data, epochs, batch_size, num_batches, device)


#get our different evaluation metrics
cascade_metric = evaluate.load("sacrebleu")
cascade_rouge = evaluate.load("rouge")

#cascade testing
#no wrapper for testing -- would write with more time
#get our data in usable format
other_test_dataset = test_dataset.map(e2e_preprocess_data, batched=True, batch_size=batch_size, remove_columns=list(test_dataset.features.keys()))
dataloader = torch.utils.data.DataLoader(other_test_dataset, batch_size=batch_size)

#so we can run metrics
c_output = ["xxx"]
c_to_look_at = ["xxx"]
c_to_look_at_original = [f' {target}' for target in test_dataset['text']]
c_target = ["xxx"]

#cascade test loop
with torch.no_grad():
  i = 0
  for batch in tqdm(dataloader):
    batch = {k: v.to(device) for k, v in batch.items()}

    c_output.extend(cascade_quoteunquote_model(batch,device))
    #gets subsection of data for manual analysis
    if i == 0:
      c_to_look_at.extend(cascade_quoteunquote_model(batch,device))
      i +=1

#so we don't have bunk strings
c_output.remove("xxx")
c_target.extend([f' {target}' for target in test_dataset['translation_en']])
c_target.remove("xxx")

#bleu score
cascade_metric.add_batch(predictions=c_output, references=c_target)
cascade_bleu_score = cascade_metric.compute()

#rouge score
cascade_rouge.add_batch(predictions=c_output, references=c_target)
cascade_rouge_score=cascade_rouge.compute()

#for manual analysis when file io not possible
c_to_look_at.remove("xxx")
for i in range(len(c_to_look_at)):
  print(c_to_look_at[i])
  print(c_to_look_at_original[i])
print(cascade_bleu_score)
print(cascade_rouge_score)
print('/n')

#wow what incredible file io
#with open(f'{save_dir}/{file_name}', 'wt') as outfile:
  #for i in range(len(c_to_look_at)):
    #outfile.write(c_to_look_at[i])
    #outfile.write(c_to_look_at_original[i])


#and now the e2e model

#so we can run metrics
output = ["xxx"]
to_look_at = ["xxx"]
to_look_at_original = [f' {target}' for target in test_dataset['text']]
target = ["xxx"]

#test loop
with torch.no_grad():
  i = 0
  for batch in tqdm(dataloader):
    batch = {k: v.to(device) for k, v in batch.items()}

    #add outputs from each batch to overall list
    output.extend(e2e_wrapper(batch,device))

    #for manual analysis
    if i == 0:
      to_look_at.extend(e2e_wrapper(batch,device))
      i += 1

#remove bunk strings
output.remove("xxx")
target.extend([f' {target}' for target in test_dataset['translation_en']])
target.remove("xxx")

#bleu score
e2e_metric.add_batch(predictions=output, references=target)
e2e_bleu_score = e2e_metric.compute()

#rouge score
e2e_rouge.add_batch(predictions=output, references=target)
e2e_rouge_score = e2e_rouge.compute()

#for manual analysis
to_look_at.remove("xxx")
for i in range(len(to_look_at)):
  print(to_look_at[i])
  print(to_look_at_original[i])
print(e2e_bleu_score)
print(e2e_rouge_score)

#if file io would work
#with open(f'{save_dir}/e2eoutputs.gsheet', 'wt') as outfile:
  #for i in range(len(to_look_at)):
    #outfile.write(to_look_at[i])
    #outfile.write(to_look_at_original[i])
