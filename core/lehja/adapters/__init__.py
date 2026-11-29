"""Ways in and out of Lehja.

Lehja never needs its own speech-to-text: it takes the audio plus whatever transcript
the host system already has (Wispr Flow, browser dictation, a phone bot's STT). These
adapters cover the case where only audio arrives.
"""
