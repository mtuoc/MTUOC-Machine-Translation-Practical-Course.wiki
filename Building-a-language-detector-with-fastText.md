Tutorial for learning how to build a language detector with fastText

# 1. Introduction
**Language identification** is the task of automatically recognizing the language of a given text, document, or audio sample.  For textual data, this task can be performed using a language identification model based on **fastText**, an open-source library designed for efficient learning of word representations and sentence classification.  The resulting tool is fast and accurate, capable of recognizing more than 170 languages while requiring less than 1 MB of memory and classifying thousands of documents per second. 


For language identification, two pretrained models are available: lid.176.bin and lid.176.ftz.
They were trained on multilingual datasets and support the identification of 176 different languages.

## 1.1. Building your own language detector 

The two already available model can support 176 languages. But if you are working with smaller languages with limited annotated data or scarce digital resources, there may be cases in which you'll need to build your own detector. In such situations, a fast and lightweight language detector using fastText can be trained with just a few command-line instructions, as we will show in this tutorial.

# 2. Practical part

per ora metti tutto il codice che hai usato e poi spiegherai cosa effettivamente stai facendo passo per passo)

## 2.1. Building fastText as a command line tool

To build fastText, use the following:

```
$ git clone https://github.com/facebookresearch/fastText.git
$ cd fastText
$ make

```
Running the binary without any argument will print the high level documentation, showing the different use cases supported by fastText:

```
$ ./fasttext

usage: fasttext <command> <args>

The commands supported by fasttext are:

  supervised              train a supervised classifier
  quantize                quantize a model to reduce the memory usage
  test                    evaluate a supervised classifier
  test-label              print labels with precision and recall scores
  predict                 predict most likely labels
  predict-prob            predict most likely labels with probabilities
  skipgram                train a skipgram model
  cbow                    train a cbow model
  print-word-vectors      print word vectors given a trained model
  print-sentence-vectors  print sentence vectors given a trained model
  print-ngrams            print ngrams given a trained model and word
  nn                      query for nearest neighbors
  analogies               query for analogies
  dump                    dump arguments,dictionary,input/output vectors

```





