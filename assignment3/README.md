# CS224N Assignment 3: Neural Machine Translation

This is **Assignment 3** for CS224N (Natural Language Processing with Deep Learning) from Stanford University, Spring 2024. The assignment focuses on implementing a **Neural Machine Translation (NMT)** system using sequence-to-sequence models with attention mechanisms.

## 📋 Project Overview

This project implements a **Chinese-to-English Neural Machine Translation** system using:
- **Bidirectional LSTM Encoder** for processing source sentences
- **Unidirectional LSTM Decoder** for generating target sentences  
- **Global Attention Mechanism** (Luong et al. 2015)
- **SentencePiece** tokenization for subword-level processing
- **Beam Search** decoding for translation generation

## 🗂️ Project Structure

```
student/
├── nmt_model.py              # Main NMT model implementation (🚨 INCOMPLETE)
├── model_embeddings.py       # Word embeddings module (🚨 INCOMPLETE) 
├── vocab.py                  # Vocabulary and SentencePiece handling
├── run.py                    # Training and inference script
├── sanity_check.py          # Unit tests for model components
├── utils.py                 # Utility functions
├── beam_search_diagnostics.py # Beam search debugging tools
├── requirements.txt         # Python dependencies
├── zh_en_data/             # Chinese-English parallel corpus
│   ├── train.zh/.en        # Training data (200K sentence pairs)
│   ├── dev.zh/.en          # Development/validation data
│   └── test.zh/.en         # Test data
└── sanity_check_en_es_data/ # Smaller English-Spanish test data
```

## 🎯 What You Need to Implement

### 1. Model Embeddings (`model_embeddings.py`)
**Status: 🚨 INCOMPLETE**

**Location:** Lines 38-48
```python
### YOUR CODE HERE (~2 Lines)
### TODO - Initialize the following variables:
###     self.source (Embedding Layer for source language)
###     self.target (Embedding Layer for target langauge)
```

**What to do:**
- Initialize source and target embedding layers using `nn.Embedding`
- Use vocabulary sizes from `vocab.src` and `vocab.tgt`
- Include padding tokens with correct indices

### 2. NMT Model Architecture (`nmt_model.py`)

#### A. Model Initialization (Lines 64-83)
**Status: 🚨 INCOMPLETE**

**TODO:** Initialize these layers IN ORDER:
```python
### YOUR CODE HERE (~9 Lines)
### TODO - Initialize the following variables IN THIS ORDER:
###     self.post_embed_cnn      # Conv1d layer (kernel=2, padding=same)
###     self.encoder            # Bidirectional LSTM
###     self.decoder            # LSTM Cell  
###     self.h_projection       # Linear layer (no bias) - W_h
###     self.c_projection       # Linear layer (no bias) - W_c  
###     self.att_projection     # Linear layer (no bias) - W_attProj
###     self.combined_output_projection # Linear layer (no bias) - W_u
###     self.target_vocab_projection    # Linear layer (no bias) - W_vocab
###     self.dropout           # Dropout layer
```

#### B. Encoder Implementation (Lines 148-180)
**Status: 🚨 INCOMPLETE**

**What to do:**
- Apply source embeddings and CNN
- Run bidirectional LSTM encoder
- Handle variable-length sequences with padding
- Return encoder hidden states and final state

#### C. Decoder Step (Lines 219-250)  
**Status: 🚨 INCOMPLETE**

**What to do:**
- Implement single decoding time step
- Apply target embeddings
- Run LSTM cell with attention context
- Return decoder state and output

#### D. Attention Mechanism (Lines 293-310)
**Status: 🚨 INCOMPLETE**

**What to do:**
- Compute attention scores between decoder state and encoder hidden states
- Apply softmax to get attention weights  
- Return attention scores

#### E. Combined Output (Lines 323-350)
**Status: 🚨 INCOMPLETE**

**What to do:**
- Concatenate decoder output with attention context
- Apply projection and generate vocabulary distribution
- Return log probabilities over target vocabulary

## 🚀 Getting Started

### 1. Environment Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Or use conda environment
conda env create -f env-cpu.yml
conda activate cs224n
```

### 2. Data Preparation
The dataset is already provided:
- **Training:** 200K Chinese-English sentence pairs
- **Development:** Validation set for hyperparameter tuning
- **Test:** Final evaluation set

### 3. Vocabulary Creation
```bash
# Create vocabulary files using SentencePiece
python vocab.py --train-src=zh_en_data/train.zh --train-tgt=zh_en_data/train.en vocab.json
```

### 4. Sanity Checks
**Start here!** Run sanity checks to verify your implementations:

```bash
# Test individual components
python sanity_check.py 1d  # Test model embeddings
python sanity_check.py 1e  # Test encoder  
python sanity_check.py 1f  # Test decoder and attention
```

### 5. Training
```bash
# Train the model
python run.py train \
    --train-src=zh_en_data/train.zh \
    --train-tgt=zh_en_data/train.en \
    --dev-src=zh_en_data/dev.zh \
    --dev-tgt=zh_en_data/dev.en \
    --vocab=vocab.json \
    --cuda
```

### 6. Translation/Inference
```bash
# Translate test sentences
python run.py decode model.bin zh_en_data/test.zh zh_en_data/test.en outputs.txt
```

## 🧪 Development Workflow

### Recommended Order:
1. **Start with `model_embeddings.py`** - Simple 2-line implementation
2. **Run `sanity_check.py 1d`** to verify embeddings
3. **Implement NMT model initialization** in `nmt_model.py`  
4. **Implement encoder** - Run `sanity_check.py 1e`
5. **Implement decoder, attention, and output** - Run `sanity_check.py 1f`
6. **Train on small dataset** first to verify everything works
7. **Full training** on complete dataset

### Debugging Tips:
- Use the provided sanity checks extensively
- Check tensor shapes at each step
- Start with smaller batch sizes for debugging
- Use the `sanity_check_en_es_data/` for quick testing

## 📊 Expected Performance

- **BLEU Score:** Target ~15-20 on test set
- **Training Time:** Several hours on GPU
- **Convergence:** ~10-15 epochs typically

## 🔧 Key Implementation Notes

### Important Details:
- **Padding:** Handle variable-length sequences correctly
- **Attention Masking:** Don't attend to padding tokens
- **Beam Search:** Already implemented for you
- **Subword Tokenization:** Uses SentencePiece (already set up)

### Common Pitfalls:
- Incorrect tensor dimensions in LSTM layers
- Forgetting to mask attention over padding
- Wrong initialization order in model constructor
- Not handling bidirectional LSTM output correctly

## 📚 Resources

- **Assignment Materials:** Check course website for PDF instructions
- **PyTorch Documentation:** Essential for understanding layer APIs
- **Research Paper:** "Effective Approaches to Attention-based Neural Machine Translation" (Luong et al., 2015)

## ⚠️ Academic Integrity

This appears to be a Stanford CS224N assignment. Please follow your course's academic integrity policies:
- Implement the code yourself
- Don't share solutions publicly
- Collaborate only as permitted by your instructor

## 🆘 Getting Help

1. **Start with sanity checks** - they'll guide you to issues
2. **Check tensor shapes** - most bugs are dimension mismatches  
3. **Read PyTorch documentation** for layer specifications
4. **Use course forums** or office hours for conceptual questions

---

**Good luck with your NMT implementation!** 🚀
