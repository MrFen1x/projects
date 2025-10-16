import cv2
import numpy as np
import json
from datetime import datetime

# === ПАРАМЕТРЫ ===
CAMERA_PARAM = "stereocamera_test_calib_param.json"  # JSON с параметрами калибровки
CAMERA_ID = 2
WIDTH, HEIGHT = 2560, 720
HALF_WIDTH = WIDTH // 2

# === СТЕРЕО-ПАРАМЕТРЫ ===
numDisparities = 160  # должно быть кратно 16
blockSize = 25
minDisparity = 2
textureThreshold = 100
uniquenessRatio = 3
preFilterCap = 31
preFilterSize = 23
speckleRange = 10
speckleWindowSize = 200
disp12MaxDiff = 1

# === ОТКРЫВАЕМ КАМЕРУ ===
camera = cv2.VideoCapture(CAMERA_ID)
fourcc = cv2.VideoWriter_fourcc(*'MJPG')
camera.set(cv2.CAP_PROP_FOURCC, fourcc)
camera.set(cv2.CAP_PROP_FPS, 30)
camera.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)

if not camera.isOpened():
    raise RuntimeError("Не удалось открыть камеру!")

# === СТЕРЕО МОДЕЛЬ ===
stereo = cv2.StereoBM_create(numDisparities=numDisparities, blockSize=blockSize)
stereo.setMinDisparity(minDisparity)
stereo.setTextureThreshold(textureThreshold)
stereo.setUniquenessRatio(uniquenessRatio)
stereo.setSpeckleRange(speckleRange)
stereo.setSpeckleWindowSize(speckleWindowSize)
stereo.setDisp12MaxDiff(disp12MaxDiff)
stereo.setPreFilterCap(preFilterCap)
stereo.setPreFilterSize(preFilterSize)
stereo.setPreFilterType(0)

# === ЗАГРУЖАЕМ КАЛИБРОВКУ ===
with open(CAMERA_PARAM) as fp:
    cp = json.load(fp)
    Kl, Dl, Kr, Dr = np.array(cp["Kl"]), np.array(cp["Dl"]), np.array(cp["Kr"]), np.array(cp["Dr"])
    R, T, imSize = np.array(cp["R"]), np.array(cp["T"]), np.array(cp["imSize"])
    imSize = (imSize // 2).astype(int)  # половина исходного разрешения (т.к. 2560x720 -> 1280x720)
    Kl, Kr = Kl * 0.5, Kr * 0.5
    HALF_WIDTH = imSize[0]

R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(Kl, Dl, Kr, Dr, imSize, R, T)
xmap1, ymap1 = cv2.initUndistortRectifyMap(Kl, Dl, R1, P1, imSize, cv2.CV_32FC1)
xmap2, ymap2 = cv2.initUndistortRectifyMap(Kr, Dr, R2, P2, imSize, cv2.CV_32FC1)

print("Калибровка загружена и карты ремапа рассчитаны.")

# === ОСНОВНОЙ ЦИКЛ ===
while True:
    ret, frame = camera.read()
    if not ret:
        print("Ошибка чтения кадра!")
        break

    # уменьшаем разрешение в 2 раза (1280x720 на камеру)
    frame = cv2.resize(frame, (imSize[0]*2, imSize[1]))

    # делим на левый и правый кадры
    left = frame[:, :HALF_WIDTH, :]
    right = frame[:, HALF_WIDTH:, :]

    # выравнивание (удаление искажений)
    rectL = cv2.remap(left, xmap1, ymap1, cv2.INTER_LINEAR)
    rectR = cv2.remap(right, xmap2, ymap2, cv2.INTER_LINEAR)

    # в серый цвет
    grayL = cv2.cvtColor(rectL, cv2.COLOR_BGR2GRAY)
    grayR = cv2.cvtColor(rectR, cv2.COLOR_BGR2GRAY)

    # === ВРЕМЯ РАСЧЁТА КАРТЫ ===
    t1 = datetime.now()
    disparity = stereo.compute(grayL, grayR).astype(np.float32) / 16.0
    t2 = datetime.now()
    print("Время построения карты: ", t2 - t1)

    # === ПОСТОБРАБОТКА ===
    disparity[disparity < minDisparity] = 0
    disp_norm = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX)
    disp_norm = np.uint8(disp_norm)

    # медианный фильтр
    disp_filtered = cv2.medianBlur(disp_norm, 5)

    # морфологическое закрытие — убирает чёрные дыры
    kernel = np.ones((5, 5), np.uint8)
    disp_closed = cv2.morphologyEx(disp_filtered, cv2.MORPH_CLOSE, kernel)

    # цветная карта глубины
    disp_color = cv2.applyColorMap(disp_closed, cv2.COLORMAP_JET)

    # === ПОКАЗ ===
    cv2.imshow("Left", rectL)
    cv2.imshow("Right", rectR)
    cv2.imshow("Depth Map", disp_color)

    key = cv2.waitKey(1)
    if key == ord('q') or key == 27:  # Q или ESC
        break

camera.release()
cv2.destroyAllWindows()
