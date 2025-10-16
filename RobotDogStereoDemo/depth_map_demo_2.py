import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib

""" Параметры камеры только для примера. Они и соответственно результаты глубины не соответсвуют реальным, т.к.  
изображения были взяты из базы openCV, а там параметры камеры, на которую снимали не указаны. 
Но для понимания принципа работы - пойдет """

f = 1040.0              # фокусное расстояние (в пикселях)
baseline = 85           # расстояние между камерами
numDisparities = 128    # параметры поиска несоответсвий
blockSize = 25          #
scale = 0.8             # соотношение условных единиц глубины с реальными


leftImageRaw = cv2.imread('opencv_samples/aloeL.jpg')      # тестовые изображения
rightImageRaw = cv2.imread('opencv_samples/aloeR.jpg')     #

leftImage = cv2.cvtColor(leftImageRaw, cv2.COLOR_BGR2GRAY)      # переводим в градации серого
rightImage = cv2.cvtColor(rightImageRaw, cv2.COLOR_BGR2GRAY)    #

stereoBM = cv2.StereoBM_create(numDisparities=numDisparities, blockSize=blockSize)
disparityBM = stereoBM.compute(leftImage, rightImage)

stereoSGBM = cv2.StereoSGBM_create(0, numDisparities=numDisparities, blockSize=blockSize)
disparitySGBM = stereoSGBM.compute(leftImage, rightImage)


validPixelsBM = disparityBM > 0
validPixelsSGBM = disparitySGBM > 0

# считаем глубину
depthBM = np.zeros(shape=leftImage.shape).astype("uint8")
depthBM[validPixelsBM] = (f * baseline) / (scale * disparityBM[validPixelsBM])

# подготавливаем ее для красивого вывода в тепловой карте
depthBM = cv2.equalizeHist(depthBM)
colorDepthBM = np.zeros((leftImage.shape[0], leftImage.shape[1], 3), dtype="uint8")
tmp = cv2.applyColorMap(depthBM, cv2.COLORMAP_JET)
colorDepthBM[validPixelsBM] = tmp[validPixelsBM]

# тоже самое но для другого алгоритма
depthSGBM = np.zeros(shape=leftImage.shape).astype("uint8")
depthSGBM[validPixelsSGBM] = (f * baseline) / (scale * disparitySGBM[validPixelsSGBM])

depthSGBM = cv2.equalizeHist(depthSGBM)
colorDepthSGBM = np.zeros((leftImage.shape[0], leftImage.shape[1], 3), dtype="uint8")
tmp = cv2.applyColorMap(depthSGBM, cv2.COLORMAP_JET)
colorDepthSGBM[validPixelsSGBM] = tmp[validPixelsSGBM]


plt.figure(figsize=(16, 9))
plt.subplot(231)
plt.title('left raw')
plt.imshow(cv2.cvtColor(leftImageRaw, cv2.COLOR_BGR2RGB))
plt.subplot(234)
plt.title('right raw')
plt.imshow(cv2.cvtColor(rightImageRaw, cv2.COLOR_BGR2RGB))
plt.subplot(232)
plt.title('BM disparity')
plt.imshow(disparityBM)
plt.subplot(235)
plt.title('SGBM disparity')
plt.imshow(disparitySGBM)
plt.subplot(233)
plt.title('BM depth')
plt.imshow(colorDepthBM)
plt.subplot(236)
plt.title('SGBM depth')
plt.imshow(colorDepthSGBM)
plt.tight_layout()
plt.show()

