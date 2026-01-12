# Multilingual Speech-to-Text Engine

A robust, offline-capable Speech-to-Text engine powered by **Faster-Whisper**. It supports multilingual input (100+ languages including Telugu, Hindi, French, etc.) and automatically translates content to English.

## Features
- **Offline**: Runs entirely on your local machine.
- **Privacy-Focused**: No data is sent to the cloud.
- **Multilingual**: Auto-detects input language and translates to English.
- **High Accuracy**: Uses the `large-v3` model with Voice Activity Detection (VAD).

## Installation

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/your-username/multilingual-stt.git
    cd multilingual-stt
    ```

2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

3.  **Download Model**:
    The model files are too large for GitHub (~3GB). 
    - Create a folder named `whisper` in the project root.
    - Download the following files into it from [Hugging Face](https://huggingface.co/Systran/faster-whisper-large-v3/tree/main):
        - `model.bin`
        - `config.json`
        - `vocabulary.json`
        - `tokenizer.json`

## Usage

Run the script with an audio file path:

```bash
python main.py path/to/audio_file.mp3
```

### Example

```bash
python main.py my_speech_in_telugu.mp3
```

**Output**:
```text
[00:00 -> 00:03] Detected language: te (Telugu)
Final Text: "What is your name?"
```

## Configuration
To change the output from English translation to native script transcription, edit `transcriber.py`:

```python
segments, info = self.model.transcribe(
    audio_path,
    task="transcribe", # Change "translate" to "transcribe"
    ...
)
```
