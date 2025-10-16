import cv2
import matplotlib.pyplot as plt


leftImageRaw = cv2.imread('opencv_samples/aloeL.jpg')      # тестовые изображения
rightImageRaw = cv2.imread('opencv_samples/aloeR.jpg')     #

leftImage = cv2.cvtColor(leftImageRaw, cv2.COLOR_BGR2GRAY)      # переводим в градации серого
rightImage = cv2.cvtColor(rightImageRaw, cv2.COLOR_BGR2GRAY)    #

stereoBM = cv2.StereoBM_create(numDisparities=144, blockSize=25)
disparityBM = stereoBM.compute(leftImage, rightImage)   # получаем карту несоответствий


plt.figure(figsize=(16, 9))
plt.title('stereoBM')
plt.imshow(disparityBM)
plt.tight_layout()
plt.show()

