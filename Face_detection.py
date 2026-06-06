import cv2
import json
import time
from datetime import datetime
import os

# Путь для сохранения логов
LOG_FILE = "detection_log.json"

def load_existing_logs():
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, 'r') as f:
            return json.load(f)
    return []

def save_log_entry(entry):
    logs = load_existing_logs()
    logs.append(entry)
    with open(LOG_FILE, 'w') as f:
        json.dump(logs, f, indent=2)

def main():
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Ошибка: камера не найдена")
        return

    print("=== Система видеоаналитики ООО 'ДССЛ' (финтех-безопасность) ===")
    print("Нажмите 'q' для выхода, 's' для сохранения текущего кадра")

    frame_count = 0
    start_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(60,60))

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, "Face", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

        frame_count += 1
        elapsed = time.time() - start_time
        fps = frame_count / elapsed if elapsed > 0 else 0

        cv2.putText(frame, f"Faces: {len(faces)}  FPS: {fps:.1f}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

        # Логирование при обнаружении лица
        if len(faces) > 0:
            timestamp = datetime.now().isoformat()
            log_entry = {
                "timestamp": timestamp,
                "frame_id": frame_count,
                "faces_detected": len(faces),
                "event_type": "face_detection"
            }
            save_log_entry(log_entry)
            print(f"[{timestamp}] Обнаружено лиц: {len(faces)}")

        cv2.imshow('DSSL FinTech Security', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            filename = f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, frame)
            print(f"Снимок сохранён: {filename}")

    cap.release()
    cv2.destroyAllWindows()

    total_time = time.time() - start_time
    print(f"\n--- Статистика ---")
    print(f"Обработано кадров: {frame_count}")
    print(f"Время работы: {total_time:.1f} сек")
    print(f"Логи сохранены в {LOG_FILE}")

if __name__ == "__main__":
    main()