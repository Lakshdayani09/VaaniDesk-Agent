"""Records 3 seconds from every microphone entry and shows which one hears you."""
import numpy as np
import sounddevice as sd

for index, device in enumerate(sd.query_devices()):
    if device["max_input_channels"] < 1:
        continue
    api = sd.query_hostapis(device["hostapi"])["name"]
    try:
        rate = int(device["default_samplerate"])
        input(f"\n{index}: {device['name']} [{api}]\n   Press Enter, then keep talking...")
        audio = sd.rec(rate * 3, samplerate=rate, dtype="int16", device=index,
                       channels=min(2, device["max_input_channels"]))
        sd.wait()
        # Skip the first half second and the loudest 1% so clicks don't count.
        level = np.percentile(np.abs(audio[rate // 2:].astype(int)), 99, axis=0).max()
        print(f"   level {int(level)}")
    except Exception as error:
        print("   error:", error)