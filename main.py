import os
import time
import numpy as np
import pyaudio
import subprocess
from collections import deque

try:
    import static_ffmpeg

    static_ffmpeg.add_paths()
except ImportError:
    print("static-ffmpeg не установлен, убедитесь, что ffmpeg есть в PATH")

from audiodecoder import AudioDetector

REFERENCE_FILE = "videoplayback.mp3"
EXE_PATH = (
    r"C:\Program Files (x86)\Steam\steamapps\common\World of Tanks Blitz\wotblitz.exe"
)
THRESHOLD = 0.36
CHECK_INTERVAL = 0.1


def main():
    if not os.path.exists(REFERENCE_FILE):
        print(f"Ошибка: Файл {REFERENCE_FILE} не найден.")
        return

    print("Инициализация детектора...")
    try:
        detector = AudioDetector(REFERENCE_FILE, threshold=THRESHOLD)
    except Exception as e:
        print(f"Ошибка при загрузке аудио: {repr(e)}")
        import traceback

        traceback.print_exc()
        return

    FORMAT = pyaudio.paInt16
    CHANNELS = 1
    RATE = int(detector.sr)
    CHUNK = 1024
    print(f"Частота дискретизации: {RATE}")
    BUFFER_SIZE = int(detector.duration * RATE)

    p = pyaudio.PyAudio()

    try:
        stream = p.open(
            format=FORMAT,
            channels=CHANNELS,
            rate=RATE,
            input=True,
            frames_per_buffer=CHUNK,
        )
    except OSError as e:
        print(f"Не удалось открыть микрофон: {e}")
        print("Проверьте настройки микрофона.")
        return

    print(f"Прослушивание... (Длительность буфера: {detector.duration:.2f}с)")
    print(f"При обнаружении будет запущен: {EXE_PATH}")

    audio_buffer = deque(maxlen=BUFFER_SIZE)
    audio_buffer.extend([0] * BUFFER_SIZE)

    last_check_time = time.time()

    try:
        while True:
            data = stream.read(CHUNK, exception_on_overflow=False)
            samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
            audio_buffer.extend(samples)

            current_time = time.time()
            if current_time - last_check_time >= CHECK_INTERVAL:
                current_audio = np.array(audio_buffer)
                similarity = detector.compare(current_audio, RATE)

                status_bar = f"Similarity: {similarity:.3f} | Threshold: {THRESHOLD}"
                print(f"{status_bar:<50}", end="\r")

                if similarity >= THRESHOLD:
                    print(f"\n\n[!!!] ОБНАРУЖЕНО СОВПАДЕНИЕ! ({similarity:.3f})")
                    print(f"Запуск {EXE_PATH}...")

                    try:
                        subprocess.Popen(EXE_PATH)
                    except Exception as e:
                        print(f"Ошибка при запуске файла: {e}")

                    print("Пауза 5 секунд...")
                    time.sleep(5)
                    audio_buffer.extend([0] * BUFFER_SIZE)

                last_check_time = current_time

    except KeyboardInterrupt:
        print("\nОстановка...")
    finally:
        stream.stop_stream()
        stream.close()
        p.terminate()


if __name__ == "__main__":
    main()
