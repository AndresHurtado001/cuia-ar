import cv2
import numpy as np
import pylinalg as la


def fromOpencvToPygfx(rvec, tvec):
    pose = np.eye(4)
    pose[0:3, 3] = tvec.T
    pose[0:3, 0:3] = cv2.Rodrigues(rvec)[0]
    pose[1:3] *= -1
    pose = np.linalg.inv(pose)
    return pose


def fov(cameraMatrix, ancho, alto):
    if ancho > alto:
        f = cameraMatrix[1, 1]
        fov_rad = 2 * np.arctan(alto / (2 * f))
    else:
        f = cameraMatrix[0, 0]
        fov_rad = 2 * np.arctan(ancho / (2 * f))
    return np.rad2deg(fov_rad)


def rvec_tvec_to_matrix(rvec, tvec):
    pose = np.eye(4)
    pose[0:3, 3] = tvec.flatten()
    pose[0:3, 0:3] = cv2.Rodrigues(rvec)[0]
    return pose
