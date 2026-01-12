import logging
import sys
import argparse
import os
from utils import setup_logging, console
from transcriber import Transcriber

def main():
    logger = setup_logging()
    
    parser = argparse.ArgumentParser(description="Multilingual Speech-to-Text Converter")
    parser.add_argument("file", nargs='?', help="Path to the audio file to transcribe")
    args = parser.parse_args()

    # If no file provided, ask user or exit
    audio_path = args.file
    if not audio_path:
        console.print("[bold red]Error:[/bold red] Please provide an audio file path.")
        console.print("Usage: python main.py <path_to_audio_file>")
        # Optional: prompt user input if purely interactive preference
        # audio_path = console.input("Enter path to audio file: ")
        return

    if not os.path.exists(audio_path):
        console.print(f"[bold red]Error:[/bold red] File not found: {audio_path}")
        return

    console.rule("[bold blue]Multilingual Speech-to-Text Engine[/bold blue]")
    logger.info("Initializing system components...")
    
    try:
        # Initialize Core Components
        transcriber = Transcriber(model_size="large-v3", device="cpu", compute_type="int8")
        
        console.print(f"[yellow]Processing {audio_path}...[/yellow]")
        text, lang = transcriber.transcribe(audio_path)
        
        console.rule("[bold green]Final Transcription[/bold green]")
        console.print(f"[bold]Language:[/bold] {lang}")
        console.print(f"[bold]Text:[/bold] {text}")

    except KeyboardInterrupt:
        logger.info("Stopping...")
    except Exception as e:
        logger.critical(f"Fatal error: {e}")

if __name__ == "__main__":
    main()
