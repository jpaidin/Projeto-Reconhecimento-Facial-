# Projeto-Reconhecimento-Facial-
import cv2 

import os 

import time 

from datetime import datetime 

 

# CONFIGURAÇÕES 

output_dir = "Imagens" 

person_id = "Jacqueline" 

images_to_capture = 80 

wait_between_frames = 0.3 

min_face_size = (80, 80) 

 

# Cria pasta de saída 

save_path = os.path.join(output_dir, person_id) 

os.makedirs(save_path, exist_ok=True) 

 

# Inicializa detector Haar Cascade 

cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml" 

face_cascade = cv2.CascadeClassifier(cascade_path) 

if face_cascade.empty(): 

    raise RuntimeError("Falha ao carregar o Haar Cascade. Verifique o caminho: " + cascade_path) 

 

# Inicializa webcam 

cap = cv2.VideoCapture(0) 

if not cap.isOpened(): 

    raise RuntimeError("Não foi possível abrir a webcam.") 

 

print("Iniciando captura. Pressione 'q' para parar antecipadamente.") 

 

count = 0 

start_time = time.time() 

 

try: 

    while count < images_to_capture: 

        ret, frame = cap.read() 

        if not ret: 

            print("Erro ao capturar frame da câmera.") 

            break 

 

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) 

        faces = face_cascade.detectMultiScale( 

            gray, 

            scaleFactor=1.1, 

            minNeighbors=5, 

            minSize=min_face_size 

        ) 

 

        if len(faces) > 0: 

            faces = sorted(faces, key=lambda r: r[2]*r[3], reverse=True) 

            (x, y, w, h) = faces[0] 

 

            pad = int(0.2 * w) 

            x1 = max(0, x - pad) 

            y1 = max(0, y - pad) 

            x2 = min(frame.shape[1], x + w + pad) 

            y2 = min(frame.shape[0], y + h + pad) 

 

            face_img = frame[y1:y2, x1:x2] 

            face_img_resized = cv2.resize(face_img, (160, 160)) 

 

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f") 

            filename = f"{person_id}_{count:04d}_{timestamp}.jpg" 

            filepath = os.path.join(save_path, filename) 

            cv2.imwrite(filepath, face_img_resized) 

            count += 1 

 

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2) 

            cv2.putText(frame, f"Capturas: {count}/{images_to_capture}", (10, 30), 

                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2) 

        else: 

            cv2.putText(frame, "Nenhum rosto detectado", (10, 30), 

                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2) 

 

        cv2.imshow("Captura de rosto - pressione 'q' para sair", frame) 

 

        if cv2.waitKey(1) & 0xFF == ord('q'): 

            print("Interrompido pelo usuário.") 

            break 

 

        time.sleep(wait_between_frames) 

 

finally: 

    cap.release() 

    cv2.destroyAllWindows() 

    elapsed = time.time() - start_time 

    print(f"Captura finalizada. {count} imagens salvas em '{save_path}'. Tempo decorrido: {elapsed:.1f}s") 

 

 

 
