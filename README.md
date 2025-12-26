Voice AI – Marathi Automatic Speech Recognition (ASR)
Introduction

This project focuses on building and evaluating a Marathi speech-to-text system using Hugging Face Whisper ASR models. The work explores the limitations of pre-trained speech recognition models on low-resource Indian languages and documents performance gaps through quantitative evaluation and error analysis.

The system is trained and evaluated on the Mozilla Common Voice Marathi dataset, with experiments conducted using both Whisper Small and Whisper Large-v3 models. The project also investigates fine-tuning strategies and highlights infrastructure constraints encountered during training.

A fine-tuned Marathi ASR model is deployed on the Hugging Face Model Hub for public use and evaluation.

Table of Contents

Key Technologies and Skills

Installation

Usage

Features

Model Architecture

Fine-Tuning Strategy

Model Evaluation

Error Analysis

Challenges Faced

Conclusion

References

Contributing

License

Contact

Key Technologies and Skills

Python

PyTorch

Hugging Face Transformers

Hugging Face Datasets

Whisper ASR Models

pandas

librosa

evaluate

jiwer

Installation

Install the required dependencies using the following commands:

pip install --upgrade pip
pip install --upgrade git+https://github.com/huggingface/transformers.git
pip install accelerate datasets transformers soundfile librosa evaluate tensorboard
pip install pandas torch python-Levenshtein jiwer

Usage
from transformers import pipeline

def get_transcription(filename: str):
    if not isinstance(filename, str):
        raise TypeError("Argument 'filename' must be a string.")
    
    asr_pipeline = pipeline(
        "automatic-speech-recognition",
        model="gopiashokan/whisper-small-mr"
    )
    
    transcription = asr_pipeline(filename)
    return transcription

print(get_transcription("path_to_audio_file.wav"))

Features
Data Collection

The project uses the Mozilla Common Voice Marathi dataset, which contains diverse Marathi speech samples recorded by multiple speakers. The dataset includes:

Audio file paths

Sampling rate metadata

Sentence-level transcriptions

This dataset enables training and evaluation on real-world Marathi speech.

Data Preprocessing

Down-sampling: Audio originally recorded at 48kHz is down-sampled to 16kHz to meet Whisper model requirements and reduce computational overhead.

Feature Extraction: Log-Mel spectrograms are extracted using Whisper’s feature extractor.

Text Tokenization: Target Marathi transcriptions are converted into subword tokens for decoder-side training.

Model Architecture

This project is based on Whisper ASR models, specifically:

Whisper Small

Whisper Large-v3

Whisper models follow an encoder-decoder transformer architecture, where the encoder processes audio features and the decoder generates text tokens.

To improve training efficiency, Parameter-Efficient Fine-Tuning (PEFT) techniques such as Low-Rank Adaptation (LoRA) were explored conceptually; however, due to infrastructure constraints, these methods were not fully applied during final training runs.

Fine-Tuning Strategy

Fine-tuning involves adapting pre-trained Whisper models to Marathi speech by updating model parameters using supervised learning on labeled audio-text pairs. Training was performed using:

Seq2SeqTrainingArguments

Seq2SeqTrainer from Hugging Face Transformers

Hyperparameters were tuned to balance model convergence and limited GPU availability.

Model Evaluation

The primary evaluation metric is Word Error Rate (WER), supplemented by text similarity scores to assess transcription quality.

Baseline Results (Before Fine-Tuning)
Model	Average WER	Average Similarity Score
Whisper Large-v3	0.74 (74%)	78.66
Whisper Small	3.38 (338%)	30.48

These results highlight the significant performance gap of pre-trained ASR models when applied to Marathi, a relatively low-resource language.

Error Analysis

Qualitative evaluation revealed several recurring error patterns:

Phonetic Confusion
Similar vowel and consonant sounds in Marathi were frequently misrecognized.

Code-Switching Failures
Marathi–English mixed speech resulted in higher deletion and substitution errors.

Morphological Errors
Verb inflections and postpositions were often truncated or incorrectly substituted.

These findings suggest limited representation of Marathi phonology and morphology in existing pre-trained checkpoints.

Challenges Faced
GPU and Storage Constraints

Training larger models such as Whisper Large-v3 on Google Colab was restricted due to limited GPU memory and storage capacity, leading to frequent crashes and checkpoint failures.

Training Errors

Several runtime issues were encountered during experimentation, including:

IndexError: Invalid key out of bounds

CUDA setup failures despite GPU availability

NotImplementedError: Cannot copy out of meta tensor

Model Complexity vs Training Steps

A trade-off between model size and the number of fine-tuning steps had to be made, which negatively impacted transcription accuracy due to insufficient training iterations.

Conclusion

This project demonstrates that while Whisper Large-v3 provides superior baseline accuracy compared to smaller variants, practical constraints such as GPU memory and training stability limit its usability in low-resource environments.

As a result, Whisper Small was selected for fine-tuning and deployment despite its lower performance. The findings highlight the need for:

Better infrastructure for large-scale ASR training

More representative Indian language datasets

Improved support for code-switched speech

Future work will involve migrating training to cloud platforms such as AWS or Azure to enable larger experiments and more extensive fine-tuning.

References

Mozilla Common Voice 11.0 Dataset

Hugging Face Whisper Models

Hugging Face Transformers Documentation

Word Error Rate (WER) Evaluation Techniques

Contributing

Contributions are welcome. Please open an issue or submit a pull request if you have suggestions or improvements.

License

This project is released under the MIT License.

Contact

Kabir Patil
Computer Science Undergraduate (Data Science & AI/ML)
GitHub: https://github.com/kabirpatil12676
