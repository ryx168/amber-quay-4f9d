#!/usr/bin/env python
"""One narration, one take, in the presenter's cloned voice (the `voice` workflow runs this).

The XO Tours 1-minute ad pipeline used to synthesize its narration on the office PC, which kept
~10 CPU cores busy for 10-30 minutes. This does the same call on a GitHub-hosted runner instead:

    TEXT      the narration (Simplified Chinese; the clone misreads Traditional)
    DURATION  target length in seconds (OmniVoice fits the speech to it)
    TAKE      take number (several takes run in parallel jobs; the caller keeps the best)

Writes out/take<N>.wav (24 kHz mono) and out/take<N>.json:
    {take, seconds, target, syllable_error, heard, synth_seconds}
`syllable_error` is the pinyin distance between TEXT and what Whisper hears in the take
(tts_qa.py), so the caller can choose between takes without listening.

There is NO fallback voice here: without the decrypted reference clip it fails. A designed voice
in place of the presenter's would be a wrong result, not a degraded one.
"""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "voice", "ronnie_ref.wav")
REF_TEXT = os.path.join(HERE, "voice", "ref_text.txt")
OUT = os.path.join(HERE, "out")


def main():
    text = os.environ.get("TEXT", "").strip()
    take = int(os.environ.get("TAKE", "1"))
    try:
        target = float(os.environ.get("DURATION", "0"))
    except ValueError:
        sys.exit("DURATION is not a number")
    han = [c for c in text if "一" <= c <= "鿿"]
    if not 20 <= len(han) <= 400:
        sys.exit("TEXT must hold 20-400 Chinese characters (got %d)" % len(han))
    if not 5 <= target <= 90:
        sys.exit("DURATION must be 5-90 seconds (got %s)" % target)
    if not os.path.exists(REF):
        sys.exit("voice/ronnie_ref.wav is missing: the VOICE_KEY secret did not decrypt it")
    # REF_MODE: none = no transcript passed (the PC pipeline's exact call; OmniVoice transcribes the reference itself),
    # simp / trad = pass the Simplified / Traditional transcript. Measured 2026-12-18 on one 154-character narration:
    # trad gave 24-26% wrong syllables where the PC (no transcript) gave 4%.
    mode = (os.environ.get("REF_MODE") or "none").strip().lower()
    ref_text = None
    if mode in ("simp", "trad"):
        ref_text = open(REF_TEXT.replace(".txt", "_simp.txt") if mode == "simp" else REF_TEXT, encoding="utf-8").read().strip()
    print("reference transcript:", mode, flush=True)

    import soundfile as sf
    import torch
    from omnivoice import OmniVoice
    print("torch", torch.__version__, "threads", torch.get_num_threads(), "| take", take,
          "| %d characters -> %.1f s" % (len(han), target), flush=True)
    t0 = time.time()
    model = OmniVoice.from_pretrained("k2-fsa/OmniVoice")
    print("model loaded in %.0f s" % (time.time() - t0), flush=True)
    t1 = time.time()
    # Same call as the PC pipeline (text + reference + duration); ref_text is the reference's
    # transcript, which spares the runner from transcribing the reference itself.
    kw = {"ref_text": ref_text} if ref_text else {}
    audio = model.generate(text=text, ref_audio=REF, duration=target, **kw)
    synth = time.time() - t1
    os.makedirs(OUT, exist_ok=True)
    wav = os.path.join(OUT, "take%d.wav" % take)
    sf.write(wav, audio[0], 24000)
    seconds = len(audio[0]) / 24000
    print("synthesized %.1f s of speech in %.0f s" % (seconds, synth), flush=True)

    info = {"take": take, "seconds": round(seconds, 2), "target": target,
            "synth_seconds": round(synth), "ref_mode": mode, "syllable_error": None, "heard": None}
    try:  # the check must never cost us a finished take
        import librosa
        from transformers import pipeline
        from tts_qa import score
        pipe = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3-turbo", device=-1)
        a16, _ = librosa.load(wav, sr=16000, mono=True)
        # return_timestamps: the narration is longer than Whisper's 30 s window
        heard = pipe(a16, return_timestamps=True,
                     generate_kwargs={"task": "transcribe", "language": "zh"})["text"].strip()
        info["heard"] = heard
        info["syllable_error"] = round(score(text, heard), 4)
        print("syllable error %.3f | heard: %s" % (info["syllable_error"], heard), flush=True)
    except Exception as e:  # noqa: BLE001
        print("pronunciation check skipped:", repr(e)[:300], flush=True)
    with open(os.path.join(OUT, "take%d.json" % take), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
