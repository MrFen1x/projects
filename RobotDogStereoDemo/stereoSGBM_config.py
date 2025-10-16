import numpy as np
import cv2
import json
import matplotlib.pyplot as plt
import matplotlib
from matplotlib.widgets import Slider

leftImage = cv2.imread('opencv_samples/aloeL.jpg')      # тестовые изображения
rightImage = cv2.imread('opencv_samples/aloeR.jpg')      #

numDisparities = 160
blockSize = 11
minDisparity = 2
sbgmP1 = 200            
sbgmP2 = 500            
uniquenessRatio = 3     
preFilterCap = 3        
speckleRange = 10       
speckleWindowSize = 200  
disp12MaxDiff = 1      


stereoSGBM = cv2.StereoSGBM_create(numDisparities=numDisparities, blockSize=blockSize)
stereoSGBM.setMinDisparity(minDisparity)
stereoSGBM.setP1(sbgmP1)
stereoSGBM.setP2(sbgmP2)
stereoSGBM.setUniquenessRatio(uniquenessRatio)
stereoSGBM.setPreFilterCap(preFilterCap)
stereoSGBM.setSpeckleRange(speckleRange)
stereoSGBM.setSpeckleWindowSize(speckleWindowSize)
stereoSGBM.setDisp12MaxDiff(disp12MaxDiff)


disparity = stereoSGBM.compute(leftImage, rightImage)
disparity = disparity / 16.0                                # нормализуем несоответствие 
disparity = (disparity - minDisparity) / numDisparities     #

validPixels = disparity > 0
normDisparity = np.zeros(shape=disparity.shape).astype("uint8")
normDisparity[validPixels] = disparity[validPixels] * 255

colorizedDisparity = np.zeros((normDisparity.shape[0], normDisparity.shape[1], 3), dtype="uint8")
temp = cv2.applyColorMap(normDisparity.astype("uint8"), cv2.COLORMAP_JET)
colorizedDisparity[validPixels] = temp[validPixels]
colorizedDisparity = cv2.cvtColor(colorizedDisparity, cv2.COLOR_BGR2RGB)


fig, ax = plt.subplots(figsize=(17, 6))
plt.title('disparity')
fig.subplots_adjust(left=0.03, right=0.6, top=1.00, bottom=0.00)
dispIm = ax.imshow(colorizedDisparity)

numDisparitiesAxes = plt.axes([0.68, 0.92, 0.28, 0.025])
blockSizeAxes = plt.axes([0.68, 0.87, 0.28, 0.025])
minDisparityAxes = plt.axes([0.68, 0.82, 0.28, 0.025])
P1Axes = plt.axes([0.68, 0.77, 0.28, 0.025])
P2Axes = plt.axes([0.68, 0.72, 0.28, 0.025])
uniquenessRatioAxes = plt.axes([0.68, 0.67, 0.28, 0.025])
preFilterCapAxes = plt.axes([0.68, 0.62, 0.28, 0.025])
speckleRangeAxes = plt.axes([0.68, 0.57, 0.28, 0.025])
speckleWindowSizeAxes = plt.axes([0.68, 0.52, 0.28, 0.025])
disp12MaxDiffAxes = plt.axes([0.68, 0.47, 0.28, 0.025])

numDisparitiesSlider = Slider(numDisparitiesAxes, label='numDisparities', valmin=16, valmax=320, valinit=numDisparities, valstep=16)
blockSizeSlider = Slider(blockSizeAxes, label='blockSize', valmin=5, valmax=255, valinit=blockSize, valstep=1)
minDisparitySlider = Slider(minDisparityAxes, label='minDisparity', valmin=0, valmax=255, valinit=minDisparity, valstep=1)
P1Slider = Slider(P1Axes, label='P1', valmin=0, valmax=1000, valinit=sbgmP1, valstep=1)
P2Slider = Slider(P2Axes, label='P2', valmin=0, valmax=1000, valinit=sbgmP2, valstep=1)
uniquenessRatioSlider = Slider(uniquenessRatioAxes, label='uniquenessRatio', valmin=0, valmax=100, valinit=uniquenessRatio, valstep=1)
preFilterCapSlider = Slider(preFilterCapAxes, label='preFilterCap', valmin=1, valmax=63, valinit=preFilterCap, valstep=1)
speckleRangeSlider = Slider(speckleRangeAxes, label='speckleRange', valmin=0, valmax=31, valinit=speckleRange, valstep=1)
speckleWindowSizeSlider = Slider(speckleWindowSizeAxes, label='speckleWindowSize', valmin=0, valmax=1000, valinit=speckleWindowSize, valstep=1)
disp12MaxDiffSlider = Slider(disp12MaxDiffAxes, label='disp12MaxDiff', valmin=0, valmax=30, valinit=disp12MaxDiff, valstep=1)


def onChange(val):
    global fig, ax, disparity, dispIm
    global numDisparities, blockSize, minDisparity, sbgmP1, sbgmP2, uniquenessRatio, preFilterCap, speckleRange, \
        speckleWindowSize, disp12MaxDiff
    numDisparities = numDisparitiesSlider.val
    blockSize = (blockSizeSlider.val // 2) * 2 + 1
    minDisparity = minDisparitySlider.val
    sbgmP1 = P1Slider.val
    sbgmP2 = P2Slider.val
    uniquenessRatio = uniquenessRatioSlider.val
    preFilterCap = preFilterCapSlider.val
    speckleRange = speckleRangeSlider.val
    speckleWindowSize = speckleWindowSizeSlider.val
    disp12MaxDiff = disp12MaxDiffSlider.val

    stereoSGBM.setNumDisparities(numDisparities)
    stereoSGBM.setBlockSize(blockSize)
    stereoSGBM.setMinDisparity(minDisparity)
    stereoSGBM.setP1(sbgmP1)
    stereoSGBM.setP2(sbgmP2)
    stereoSGBM.setUniquenessRatio(uniquenessRatio)
    stereoSGBM.setPreFilterCap(preFilterCap)
    stereoSGBM.setSpeckleRange(speckleRange)
    stereoSGBM.setSpeckleWindowSize(speckleWindowSize)
    stereoSGBM.setDisp12MaxDiff(disp12MaxDiff)

    disparity = stereoSGBM.compute(leftImage, rightImage)
    disparity = disparity / 16.0                                # нормализуем несоответствие 
    disparity = (disparity - minDisparity) / numDisparities     #

    validPixels = disparity > 0
    normDisparity = np.zeros(shape=disparity.shape).astype("uint8")
    normDisparity[validPixels] = disparity[validPixels] * 255

    colorizedDisparity = np.zeros((normDisparity.shape[0], normDisparity.shape[1], 3), dtype="uint8")
    temp = cv2.applyColorMap(normDisparity.astype("uint8"), cv2.COLORMAP_JET)
    colorizedDisparity[validPixels] = temp[validPixels]
    colorizedDisparity = cv2.cvtColor(colorizedDisparity, cv2.COLOR_BGR2RGB)

    dispIm.set_data(colorizedDisparity)
    #ax.imshow(disparity)


numDisparitiesSlider.on_changed(onChange)
blockSizeSlider.on_changed(onChange)
minDisparitySlider.on_changed(onChange)
P1Slider.on_changed(onChange)
P2Slider.on_changed(onChange)
uniquenessRatioSlider.on_changed(onChange)
preFilterCapSlider.on_changed(onChange)
speckleRangeSlider.on_changed(onChange)
speckleWindowSizeSlider.on_changed(onChange)
disp12MaxDiffSlider.on_changed(onChange)

#plt.tight_layout()
plt.show()


