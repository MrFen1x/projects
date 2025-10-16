import os
os.environ['DISPLAY'] = ':0' 
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib
import open3d as o3d


""" Параметры камеры только для примера. Они и соответственно результаты глубины не соответсвуют реальным, т.к.  
изображения были взяты из базы openCV, а там параметры камеры, на которую снимали не указаны. 
Но для понимания принципа работы - пойдет """

f = 1040.0              # фокусное расстояние (в пикселях)
baseline = 85           # расстояние между камерами
numDisparities = 160    # параметры поиска несоответсвий
blockSize = 25          #
scale = 0.035           # соотношение условных единиц глубины с реальными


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
depthBM = np.zeros(shape=leftImage.shape).astype("float32")
depthBM[validPixelsBM] = (f * baseline) / (scale * disparityBM[validPixelsBM])

# тоже самое но для другого алгоритма
depthSGBM = np.zeros(shape=leftImage.shape).astype("float32")
depthSGBM[validPixelsSGBM] = (f * baseline) / (scale * disparitySGBM[validPixelsSGBM])


w, h = leftImage.shape[1], leftImage.shape[0]
fx, fy, cx, cy = f, f, w//2, h//2
intrinsic = o3d.camera.PinholeCameraIntrinsic(width=h, height=w, fx=fy, fy=fx, cx=cy, cy=cx)

leftImageRGB = cv2.cvtColor(leftImageRaw, cv2.COLOR_BGR2RGB)

depthImageBM = o3d.geometry.Image(depthBM)
rgbdImageBM = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(leftImageRGB), depthImageBM, convert_rgb_to_intensity=False)
pcdBM = o3d.geometry.PointCloud.create_from_rgbd_image(rgbdImageBM, intrinsic)

depthImageSGBM = o3d.geometry.Image(depthSGBM)
rgbdImageSGBM = o3d.geometry.RGBDImage.create_from_color_and_depth(o3d.geometry.Image(leftImageRGB), depthImageSGBM, convert_rgb_to_intensity=False)
pcdSGBM = o3d.geometry.PointCloud.create_from_rgbd_image(rgbdImageSGBM, intrinsic)


o3d.io.write_point_cloud("pointcloud_bm.ply", pcdBM)
print("Point cloud saved as pointcloud_bm.ply")
#o3d.visualization.draw_geometries([pcdSGBM])
