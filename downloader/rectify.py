import cameratransform as ct
import geopandas as gpd
import matplotlib.pyplot as plt
import os
import re
from PIL import Image
import cv2
import numpy as np


def rectify_image(facade, recording, image, metadata):
    """
    Function to rectify cyclorama's.
    :param facade: Pandas series
    :param recording: Shapely 3d point geometry of the recording
    :param image: image path
    :param metadata: metadata text file path
    """
    # create camera object
    projection = ct.RectilinearProjection(
        view_x_deg=float(metadata["Render-HFov"]),
        view_y_deg=float(metadata["Render-VFov"]),
        center_x_px=float(metadata["Render-Width"]) / 2,
        center_y_px=float(metadata["Render-Height"]) / 2,
        focallength_px=float(metadata["Render-FocalLength"]),
        image=(int(metadata["Render-Width"]), int(metadata["Render-Height"])),
    )
    orientation = ct.SpatialOrientation(
        elevation_m=recording.z,
        tilt_deg=float(metadata["Render-Pitch"]) + 90,
        heading_deg=float(metadata["Render-Yaw"]),
        pos_x_m=recording.x,
        pos_y_m=recording.y,
    )
    camera = ct.Camera(projection, orientation)

    # calculate 3d points of facade
    low = facade["hoogte_maaiveld"]
    high = facade["hoogte_70p"]
    br = (*facade.geometry.coords[0], low)
    bl = (*facade.geometry.coords[1], low)
    tl = (*facade.geometry.coords[1], high)
    tr = (*facade.geometry.coords[0], high)

    # calculate pixels of facade points
    pixels = camera.imageFromSpace([tl, tr, br, bl, tl])
    # calculate bounding box for pixels
    min_y = min([i[1] for i in pixels])
    max_y = max([i[1] for i in pixels])

    # calculate 3d area of facade points
    fac_width = facade.geometry.length
    fac_height = high - low
    aspect = fac_width / fac_height

    im_height = int(max_y - min_y)
    im_width = int(im_height * aspect)

    # calculate average resolution
    resolution_x = fac_width * 100 / im_width
    resolution_y = fac_height * 100 / im_height
    resolution = (resolution_x + resolution_y) / 2

    im = cv2.imread(f"API_responses/{image}")
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    src = np.array([[i[0], i[1]] for i in pixels[:-1]], np.float32)
    dst = np.array(
        [[0, 0], [im_width, 0], [im_width, im_height], [0, im_height]], np.float32
    )

    M = cv2.getPerspectiveTransform(src, dst)
    rectified_image = cv2.warpPerspective(im, M, (im_width, im_height))

    return rectified_image, pixels, resolution


identificatie = "0855100000279665"
partnumber = 0

# Load image
files = os.listdir("API_responses")
format = ".png"
image = [i for i in files if re.search(identificatie, i) and re.search(format, i)][0]
im = Image.open(f"API_responses/{image}")

# load metadata
format = ".txt"
filename = [i for i in files if re.search(identificatie, i) and re.search(format, i)][0]
metadata = {}
with open(f"API_responses/{filename}") as f:
    for line in f:
        key, value = line.strip().split(": ", 1)
        metadata[key] = value

# load recording and facade
recording = gpd.read_file(
    "BB8_selectie_V1.1.gpkg",
    layer="recordings",
    where=f"identificatie = '{identificatie}' AND partnumber = {partnumber}",
)
recording = recording.iloc[0].geometry
facade = gpd.read_file(
    "BB8_selectie_V1.1.gpkg",
    layer="facade_line",
    where=f"identificatie = '{identificatie}' AND partnumber = {partnumber}",
)
facade = facade.iloc[0]

### rectify image ###
rectified_image, pixels, resolution = rectify_image(facade, recording, image, metadata)

plot = True
if plot:
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(im)
    ax[0].plot([i[0] for i in pixels], [i[1] for i in pixels], "r-")
    ax[1].imshow(rectified_image)
    plt.show()
