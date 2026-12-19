import math
import struct
import wave
sample_rate = 44100
duration = 0.8 
frequency = 880

with wave.open("alert.wav","w") as wav_file:
    wav_file.setnchannels(1)
    wav_file.setsampwidth(2)
    wav_file.setframerate(sample_rate)

    for i in range(int (sample_rate*duration)):
        sample = int(32767 *0.5*math.sin(2*math.pi *frequency*i / sample_rate))
        wav_file.writeframes(struct.pack("<h",sample))


print("alert.wav successfully created in project root!")