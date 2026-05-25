import cv2 
import mediapipe as mp

# 1. Inicializar la cámara
cap = cv2.VideoCapture(0)

# 2. Inicializar el modelo de MediaPipe para manos
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

print("Presiona la tecla 'q' para salir de la pantalla.")

# 3. Bucle principal en tiempo real
while True:
    ret, frame = cap.read()
    if not ret:
        print("No se pudo acceder a la cámara.")
        break

    # OpenCV lee en BGR, pero MediaPipe necesita RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    
    # Procesar la imagen para detectar las manos
    results = hands.process(frame_rgb)

    # Si se detectan manos, dibujar los puntos e interconexiones
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame, 
                hand_landmarks, 
                mp_hands.HAND_CONNECTIONS
            )

    # --- AQUÍ SE CREA Y MUESTRA LA PANTALLITA ---
    cv2.imshow("Reconocimiento de Manos", frame)

    # Condición para cerrar la pantalla si presionas la tecla 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 4. Limpieza de recursos al salir
cap.release()
cv2.destroyAllWindows()