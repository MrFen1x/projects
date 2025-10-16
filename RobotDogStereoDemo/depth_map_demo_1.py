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
disparityBM = stereoBM.compute(leftImage, rightImage)   # получаем карту несоответствий

validPixelsBM = disparityBM > 0     # избавляемся от деления на 0
   
# считаем глубину
depthBM = np.zeros(shape=leftImage.shape).astype("uint8")
depthBM[validPixelsBM] = (f * baseline) / (scale * disparityBM[validPixelsBM])


plt.figure(figsize=(16, 9))
plt.title('stereoBM')
plt.imshow(depthBM)
plt.tight_layout()
plt.show()

