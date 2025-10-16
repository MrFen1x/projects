import os
os.environ['QT_QPA_PLATFORM'] = 'xcb'
import cv2

PATH_LEFT = "calib/90d_calib_left_{number}.png"     # путь, куда будем сохранять снятые кадры
PATH_RIGHT = "calib/90d_calib_right_{number}.png"   #

WIDTH, HEIGHT = 2560, 720   # разрешение стереокамеры
HALF_WIDTH = WIDTH // 2

# Создаем директорию для сохранения, если она не существует
os.makedirs("calib", exist_ok=True)

camera = cv2.VideoCapture(2) 
fourcc = cv2.VideoWriter_fourcc(*'MJPG')
camera.set(cv2.CAP_PROP_FOURCC, fourcc)   # захват камеры
camera.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
camera.set(cv2.CAP_PROP_FPS, 30)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Исправлено: вместо camera.set(1, 6000)

count = 0   # счетчик записанных изображений

while camera.isOpened():
    ret, frame = camera.read()
    if ret:
        imageLeft = frame[:, :HALF_WIDTH, :]    # делим кадр пополам
        imageRight = frame[:, HALF_WIDTH:, :]

        #cv2.imshow("imageLeft", imageLeft)
        #cv2.imshow("imageRight", imageRight)
        #cv2.imshow("frame", frame)
        cv2.imshow("frame", cv2.resize(frame, (1600, 450)))

    key = cv2.waitKey(30)
    if key == ord('q'):     # если нажато Q завершаем работу программы
        break
    elif (key == 0x20) and ret:  # если нажат пробел - сохраняем кадры
        print("Сохранение изображений: ")
        print("Левое: " + PATH_LEFT.format(number=count))
        print("Правое: " + PATH_RIGHT.format(number=count))
        
        # Сохраняем изображения
        success_left = cv2.imwrite(PATH_LEFT.format(number=count), imageLeft)
        success_right = cv2.imwrite(PATH_RIGHT.format(number=count), imageRight)
        
        if success_left and success_right:
            print(f"Изображения успешно сохранены! Номер: {count}")
            count += 1
        else:
            print("Ошибка сохранения изображений!")

camera.release()  # Важно: освобождаем камеру
cv2.destroyAllWindows()