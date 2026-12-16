"""
Main downloader module for Cyclomedia imagery
"""

import os
import logging
from requests.auth import HTTPBasicAuth
import geopandas as gpd
import pandas as pd

import cameratransform as ct
from owslib.wcs import WebCoverageService
from rasterio.io import MemoryFile
import numpy as np
import time

from PIL import Image

Image.MAX_IMAGE_PIXELS = None


logger = logging.getLogger(__name__)


class CyclomediaDownloader:
    """
    Main class for downloading Cyclomedia Oblique imagery and metadata.
    Cyclorama support will be added in future releases.
    """

    def __init__(
        self,
        username: str,
        password: str,
        obliquefolder: str = "../data/oblique_images",
    ):
        """
        Initialize the Cyclomedia Downloader

        Args:
            username: Username for Cyclomedia services
            password: Password for Cyclomedia services
            obliquefolder: Folder to save oblique images
        """

        self.username = username
        self.password = password
        self.search_radius = 800  # metres around the building for the fallback query
        self.max_features = 5000  # maximum number of recordings per WFS query
        self.last_candidates = (
            None  # all scored recordings of the last get_oblique_recordings call
        )
        self.auth = HTTPBasicAuth(username, password)

        # check if obliquefolder exists, if not create it
        if not os.path.exists(obliquefolder):
            os.makedirs(obliquefolder)
        if not os.path.exists(obliquefolder + "/tiles"):
            os.makedirs(obliquefolder + "/tiles")
        self.oblique_tile_dir = obliquefolder + "/tiles"
        if not os.path.exists(obliquefolder + "/cutouts"):
            os.makedirs(obliquefolder + "/cutouts")
        self.oblique_cutout_dir = obliquefolder + "/cutouts"
        if not os.path.exists(obliquefolder + "/oblique_metadata.gpkg"):
            from shapely.geometry import Point, Polygon

            # Create empty recording layer with schema
            recording_gdf = gpd.GeoDataFrame(
                {"imageId": []},
                geometry=gpd.GeoSeries([], crs="EPSG:28992"),
                crs="EPSG:28992",
            )
            recording_gdf.to_file(
                obliquefolder + "/oblique_metadata.gpkg",
                layer="recording",
                driver="GPKG",
            )

            # Create empty footprint layer with schema
            footprint_gdf = gpd.GeoDataFrame(
                {"imageId": []},
                geometry=gpd.GeoSeries([], crs="EPSG:28992"),
                crs="EPSG:28992",
            )
            footprint_gdf.to_file(
                obliquefolder + "/oblique_metadata.gpkg",
                layer="footprint",
                driver="GPKG",
            )

        self.oblique_metadata = obliquefolder + "/oblique_metadata.gpkg"

        logger.info("CyclomediaDownloader initialized")

    def check_oblique_tile(self, image_id: str) -> bool:
        """
        Check if an oblique image exists and if metadata is available

        Args:
            image_id: ID of the oblique image to check
        Returns:
            True if image exists, False otherwise
        """

        # check if image exists in tile directory
        import os

        tile_path = f"{self.oblique_tile_dir}/{image_id}.jpeg"
        if not os.path.exists(tile_path):
            return False
        # een eerdere download miste tiles: opnieuw proberen
        if os.path.exists(f"{self.oblique_tile_dir}/{image_id}_missing.json"):
            return False

        # check if image metadata exists in metadata file
        if not os.path.exists(self.oblique_metadata):
            return False

        import geopandas as gpd

        recording = gpd.read_file(
            self.oblique_metadata, layer="recording", where=f"imageId='{image_id}'"
        )
        if recording.empty:
            return False
        footprint = gpd.read_file(
            self.oblique_metadata, layer="footprint", where=f"imageId='{image_id}'"
        )
        if footprint.empty:
            return False

        return True

    def _transform_coords_format(self, geometry):
        from pyproj import Transformer
        from shapely.ops import transform

        transformer = Transformer.from_crs("EPSG:4326", "EPSG:28992", always_xy=True)
        return transform(transformer.transform, geometry)

    @staticmethod
    def _camera_from_row(row) -> ct.Camera:
        """Builds the cameratransform camera for one ObliqueImage metadata row.

        Cyclomedia's ``roll`` is not a rotation around the optical axis (which is
        what ``roll_deg`` in cameratransform means). Checked against the footprint
        corners Cyclomedia returns per recording: their roll shifts the image
        horizontally by ``f * tan(roll)``. ``dV`` is measured with the image
        y-axis pointing up, so it is subtracted. With this model the footprint
        corners land within a few pixels of the image corners (2020-2026).

        Args:
            row: Metadata row with f, width, height, dU, dV, k1, k2,
                recordingHeight, pitch, roll, heading and a point geometry.

        Returns:
            The camera that maps RD New + NAP coordinates to image pixels.
        """
        width = int(row["width"])
        height = int(row["height"])
        f = float(row["f"])
        roll = np.radians(float(row["roll"]))
        projection = ct.RectilinearProjection(
            focallength_px=f,
            image_width_px=width,
            image_height_px=height,
            center_x_px=width / 2 + float(row["dU"]) + f * np.tan(roll),
            center_y_px=height / 2 - float(row["dV"]),
        )
        distortion = ct.BrownLensDistortion(k1=float(row["k1"]), k2=float(row["k2"]))
        orientation = ct.SpatialOrientation(
            elevation_m=float(row["recordingHeight"]),
            tilt_deg=float(row["pitch"]),
            roll_deg=0.0,
            heading_deg=float(row["heading"]),
            pos_x_m=row.geometry.x,
            pos_y_m=row.geometry.y,
        )
        return ct.Camera(projection, orientation, distortion)

    def _get_height_range(self, geometry) -> tuple[float, float]:
        """Returns (ground, roof) height in metres NAP from the AHN DSM within the geometry's bounds."""
        wcs = WebCoverageService(
            "https://service.pdok.nl/rws/ahn/wcs/v1_0", version="1.0.0"
        )
        response = wcs.getCoverage(
            identifier="dsm_05m",
            bbox=geometry.bounds,
            format="image/tiff",
            crs="EPSG:28992",
            resx=0.5,
            resy=0.5,
        )
        with MemoryFile(response.read()) as memfile, memfile.open() as dataset:
            dsm = dataset.read(1).astype(float)
            if dataset.nodata is not None:
                dsm[dsm == dataset.nodata] = np.nan
        return float(np.nanmin(dsm)), float(np.nanmax(dsm))

    def download_oblique_tile(
        self, image_id: str, max_attempts: int = 4, max_workers: int = 16
    ) -> str | bool:
        """
        Downloads an oblique image by its ID.

        Every tile is pasted at its own (x, y) position, so a failed tile can never shift
        the other tiles. Failed tiles are retried; tiles that still fail stay black and are
        listed in {image_id}_missing.json, so a next call only retries those tiles.

        Args:
            image_id: ID of the oblique image to download
            max_attempts: Number of attempts per tile
            max_workers: Number of parallel downloads
        Returns:
            Path of downloaded image or False if no tile could be downloaded
        """
        import io
        import json
        import time
        import requests
        from concurrent.futures import ThreadPoolExecutor, as_completed

        gdf = gpd.read_file(
            self.oblique_metadata, layer="recording", where=f"imageId='{image_id}'"
        )
        if gdf.empty:
            logger.error(
                f"No metadata for image {image_id}, run get_oblique_recordings first"
            )
            return False
        row = gdf.iloc[0]
        zoom_level = int(row["zoomlevels"])
        width, height = int(row["width"]), int(row["height"])
        x_range = int(np.ceil(width / 512))
        y_range = int(np.ceil(height / 512))

        image_path = f"{self.oblique_tile_dir}/{image_id}.jpeg"
        missing_path = f"{self.oblique_tile_dir}/{image_id}_missing.json"

        # Only retry missing tiles of an earlier, incomplete download
        full_image = Image.new("RGB", (x_range * 512, y_range * 512))  # black = empty
        if os.path.exists(image_path) and os.path.exists(missing_path):
            with open(missing_path) as f:
                tile_coords = [tuple(t) for t in json.load(f)]
            full_image.paste(Image.open(image_path).convert("RGB"), (0, 0))
            logger.info(f"Retrying {len(tile_coords)} missing tiles for {image_id}")
        else:
            tile_coords = [(x, y) for x in range(x_range) for y in range(y_range)]

        def download_tile(x, y):
            """Download a single tile, retrying with a growing pause."""
            url = f"https://atlasapi.cyclomedia.com/image/oblique/tiles/Tiles/{image_id}/{zoom_level}/{x}/{y}"
            for attempt in range(1, max_attempts + 1):
                try:
                    response = requests.get(url, auth=self.auth, timeout=60)
                    if response.status_code == 200:
                        return x, y, response.content
                    logger.warning(
                        f"Tile {x},{y} of {image_id}: status {response.status_code} "
                        f"(attempt {attempt}/{max_attempts})"
                    )
                    if response.status_code in (401, 403):
                        break  # no access: retrying will not help
                except Exception as e:
                    logger.warning(
                        f"Tile {x},{y} of {image_id}: {e} (attempt {attempt}/{max_attempts})"
                    )
                if attempt < max_attempts:
                    time.sleep(2 ** (attempt - 1))  # 1, 2, 4 seconds
            return x, y, None

        failed = []
        n_ok = 0
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(download_tile, x, y) for x, y in tile_coords]
            for future in as_completed(futures):
                x, y, content = future.result()
                if content is None:
                    failed.append((x, y))
                    continue
                try:
                    tile_image = Image.open(io.BytesIO(content)).convert("RGB")
                except Exception as e:
                    logger.warning(
                        f"Tile {x},{y} of {image_id} is not a valid image: {e}"
                    )
                    failed.append((x, y))
                    continue
                full_image.paste(
                    tile_image, (x * 512, y * 512)
                )  # fixed position per tile
                n_ok += 1

        if n_ok == 0 and not os.path.exists(image_path):
            logger.error(f"No tiles downloaded for image {image_id}")
            return False

        full_image = full_image.crop((0, 0, width, height))
        full_image.save(image_path, "JPEG", quality=100)

        if failed:
            with open(missing_path, "w") as f:
                json.dump(sorted(failed), f)
            logger.warning(
                f"{len(failed)} tile(s) of {image_id} still missing (left black): {sorted(failed)}"
            )
        elif os.path.exists(missing_path):
            os.remove(missing_path)

        return image_path

    def get_oblique_recordings(
        self, geometry
    ) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
        """
        Fetches the best oblique for a given geometry

        Args:
            geometry: Geometry to fetch recordings for, must be in EPSG:28992

        Returns:
            Tuple of (recording_gdf, footprint_gdf)
            - recording_gdf: GeoDataFrame with recording location and attributes
            - footprint_gdf: GeoDataFrame with imageId and footprint polygon
        """
        from xml.etree import ElementTree as ET
        from shapely.geometry import Point, Polygon
        import requests

        # check if geometry is either a (multi) point or a polygon
        if geometry.geom_type not in ["Point", "MultiPoint", "Polygon", "MultiPolygon"]:
            raise ValueError(
                "Geometry must be a Point, MultiPoint, Polygon, or MultiPolygon"
            )
        # convert geometry to weighted centroid if polygon or multipoint
        if geometry.geom_type in ["Polygon", "MultiPolygon", "MultiPoint"]:
            centroid = geometry.centroid
        else:
            centroid = geometry

        # Cyclomedia WFS endpoint
        wfs = "https://atlasapi.cyclomedia.com/api/recording/wfs"

        # Define namespaces
        ns = {
            "gml": "http://www.opengis.net/gml",
            "atlas": "http://www.cyclomedia.com/atlas",
        }

        def _query(bbox_xml: str) -> list:
            """Runs one WFS query and returns the ObliqueImage features (empty list on a WFS error)."""
            params = {
                "service": "WFS",
                "version": "1.1.0",
                "request": "GetFeature",
                "typename": "atlas:ObliqueImage",
                "srsname": "EPSG:28992",
                "maxFeatures": str(self.max_features),
                "filter": f"<Filter><And>{bbox_xml}<PropertyIsNull><PropertyName>expiredAt</PropertyName></PropertyIsNull></And></Filter>",
            }
            response = requests.get(wfs, auth=self.auth, params=params, timeout=90)
            response.raise_for_status()
            root = ET.fromstring(response.content)
            if "ExceptionReport" in root.tag:
                logger.warning(
                    f"WFS error: {ET.tostring(root, encoding='unicode')[:300]}"
                )
                return []
            found = root.findall(".//atlas:ObliqueImage", ns)
            if len(found) >= self.max_features:
                logger.warning(
                    f"WFS returned {len(found)} features (the maximum): some recordings may be missing"
                )
            return found

        def _envelope(minx, miny, maxx, maxy) -> str:
            return (
                f"<gml:Envelope srsName='EPSG:28992'><gml:lowerCorner>{minx} {miny}</gml:lowerCorner>"
                f"<gml:upperCorner>{maxx} {maxy}</gml:upperCorner></gml:Envelope>"
            )

        # 1. All images whose ground footprint overlaps the building itself
        features = _query(
            f"<BBOX><PropertyName>footprint</PropertyName>{_envelope(*geometry.buffer(5).bounds)}</BBOX>"
        )
        print(f"Footprint query: {len(features)} recordings")

        # 2. Fallback: a large box, so that any image that could show the building is found,
        #    whether the server filters on camera position or on footprint centre
        if not features:
            features = _query(
                f"<BBOX>{_envelope(*centroid.buffer(self.search_radius).bounds)}</BBOX>"
            )
            print(
                f"Fallback query ({self.search_radius} m): {len(features)} recordings"
            )

        if not features:
            logger.warning("No recordings found for this geometry")
            empty = gpd.GeoDataFrame(
                {"imageId": []},
                geometry=gpd.GeoSeries([], crs="EPSG:28992"),
                crs="EPSG:28992",
            )
            return empty, empty.copy()

        # Extract features
        recording_features = []
        footprint_features = []

        for feature in features:
            # Recording location (camera position) - 2D point
            rec_pos = feature.find(".//atlas:recordingLocation/gml:Point/gml:pos", ns)
            if rec_pos is not None:
                coords = list(map(float, rec_pos.text.split()))
                recording_point = Point(coords[0], coords[1])
            else:
                recording_point = None

            # Footprint centre - 2D point
            centre_pos = feature.find(".//atlas:footprintCentre/gml:Point/gml:pos", ns)
            if centre_pos is not None:
                coords = list(map(float, centre_pos.text.split()))
                centre_point = Point(coords[0], coords[1])
            else:
                centre_point = None

            # Footprint polygon - 3D polygon
            footprint_coords = feature.find(".//atlas:footprint//gml:posList", ns)
            if footprint_coords is not None:
                coords_list = list(map(float, footprint_coords.text.split()))
                footprint = Polygon(
                    [
                        (coords_list[i], coords_list[i + 1], coords_list[i + 2])
                        for i in range(0, len(coords_list), 3)
                    ]
                )
            else:
                footprint = None

            # Extract imageId and other attributes
            image_id = None
            recording_data = {
                "geometry": recording_point,
                "footprintCentre": centre_point,
            }

            # Add all other atlas: attributes
            for child in feature:
                tag = child.tag.replace("{http://www.cyclomedia.com/atlas}", "")
                if tag not in ["recordingLocation", "footprintCentre", "footprint"]:
                    if len(child) == 0:
                        recording_data[tag] = child.text
                        if tag == "imageId":
                            image_id = child.text
                    if child.attrib:
                        for attr, val in child.attrib.items():
                            recording_data[f"{tag}_{attr.split('}')[-1]}"] = val

            recording_features.append(recording_data)

            # Create footprint entry
            if footprint is not None and image_id is not None:
                footprint_features.append({"imageId": image_id, "geometry": footprint})

        # Create GeoDataFrames
        recording_gdf = gpd.GeoDataFrame(recording_features, crs="EPSG:28992")
        # add z value of recording point from recordingHeight attribute
        recording_gdf["geometry"] = recording_gdf.apply(
            lambda row: (
                Point(row.geometry.x, row.geometry.y, float(row["recordingHeight"]))
                if row.geometry is not None
                else None
            ),
            axis=1,
        )
        footprint_gdf = gpd.GeoDataFrame(footprint_features, crs="EPSG:28992")
        print(f"Total recordings: {len(recording_gdf)}")
        # filter recordings
        # all years are kept: the selection below prefers the most recent year
        recording_gdf = recording_gdf[
            (recording_gdf["pitch"].astype(float) > 40)
            & (recording_gdf["viewDirection"].isin(["N", "E", "S", "W"]))
        ].copy()
        print(f"Total recordings: {len(recording_gdf)}")
        # print(recording_gdf[["year", "zoomlevels", "viewDirection"]].drop_duplicates())
        # recording_gdf = recording_gdf[
        #     (recording_gdf["zoomlevels"] == "6")
        # ]
        print(f"Total recordings: {len(recording_gdf)}")

        def _build_camera(row) -> ct.Camera:
            """Builds the cameratransform camera for one recording row."""
            return self._camera_from_row(row)

        def _get_height_range(geometry) -> tuple[float, float]:
            """Returns (ground, roof) height in metres NAP from the AHN DSM within the geometry's bounds."""
            wcs = WebCoverageService(
                "https://service.pdok.nl/rws/ahn/wcs/v1_0", version="1.0.0"
            )
            response = wcs.getCoverage(
                identifier="dsm_05m",
                bbox=geometry.bounds,
                format="image/tiff",
                crs="EPSG:28992",
                resx=0.5,
                resy=0.5,
            )
            with MemoryFile(response.read()) as memfile, memfile.open() as dataset:
                dsm = dataset.read(1).astype(float)
                if dataset.nodata is not None:
                    dsm[dsm == dataset.nodata] = np.nan
            return float(np.nanmin(dsm)), float(np.nanmax(dsm))

        def _building_fully_visible(
            row,
            geometry,
            low: float,
            high: float,
            margin_px: int = 50,
        ) -> float:
            """
            Calculates the percentage of sampled building points outside
            the image frame, including the specified margin.

            Args:
                row: Recording metadata.
                geometry: Building footprint (Polygon or MultiPolygon).
                low: Ground elevation in metres NAP.
                high: Roof elevation in metres NAP.
                margin_px: Required margin from image edges in pixels.
                resolution: Horizontal sampling distance in metres.
                vertical_resolution: Vertical sampling distance in metres.

            Returns:
                Percentage of sampled building points outside the image (0-100).
            """
            import numpy as np
            from shapely.geometry import Point

            if not (np.isfinite(low) and np.isfinite(high)):
                return 100.0  # no height information: treat as not visible

            # Generate horizontal sample points inside the building footprint
            minx, miny, maxx, maxy = geometry.bounds

            cuts = 10
            x_coords = np.linspace(minx, maxx, cuts + 1)
            y_coords = np.linspace(miny, maxy, cuts + 1)

            xx, yy = np.meshgrid(x_coords, y_coords)

            sample_points = [
                (x, y)
                for x, y in zip(xx.ravel(), yy.ravel())
                if geometry.covers(Point(x, y))
            ]

            if not sample_points:
                return 100.0

            sample_points = np.asarray(sample_points)

            # Generate vertical sample levels
            z_levels = np.linspace(low, high, cuts + 1)

            # Generate 3D points throughout the building volume
            xy_repeated = np.tile(sample_points, (len(z_levels), 1))
            z_repeated = np.repeat(z_levels, len(sample_points))

            points_3d = np.column_stack((xy_repeated, z_repeated))

            # Project into image coordinates
            pixels = _build_camera(row).imageFromSpace(points_3d)

            w = int(row["width"])
            h = int(row["height"])

            # Identify invalid projections
            invalid = ~np.isfinite(pixels).all(axis=1)

            # Identify points outside image boundaries including margin
            outside = (
                (pixels[:, 0] < margin_px)
                | (pixels[:, 0] >= w - margin_px)
                | (pixels[:, 1] < margin_px)
                | (pixels[:, 1] >= h - margin_px)
            )

            outside |= invalid

            return float(outside.sum() / len(pixels) * 100)

        heights = _get_height_range(geometry)

        recording_gdf["outside_percentage"] = [
            _building_fully_visible(
                row,
                geometry,
                heights[0],
                heights[1],
                margin_px=50,
            )
            for _, row in recording_gdf.iterrows()
        ]

        # filter footprints on contains geometry
        # footprint_gdf = footprint_gdf[
        #     footprint_gdf.geometry.apply(lambda x: x.contains(geometry))
        # ]

        # inner join recordings and footprints on imageId
        recording_gdf = recording_gdf[
            recording_gdf["imageId"].isin(footprint_gdf["imageId"])
        ]

        # calculate 3d euclidian distance from recording point to geometry centroid
        recording_gdf["distance"] = [
            (
                row.geometry.distance(centroid)
                if row.geometry is not None
                else float("inf")
            )
            for _, row in recording_gdf.iterrows()
        ]

        # Selection per view direction:
        #   1. lowest outside_percentage (0 = whole building in view)
        #   2. most recent year
        #   3. zoom level 6 (works best and keeps the data consistent)
        #   4. closest camera
        recording_gdf = recording_gdf.copy()
        recording_gdf["_year"] = pd.to_numeric(
            recording_gdf["year"], errors="coerce"
        ).fillna(0)
        recording_gdf["_zoom"] = pd.to_numeric(
            recording_gdf["zoomlevels"], errors="coerce"
        )
        recording_gdf["_not_zoom6"] = (recording_gdf["_zoom"] != 6).astype(int)
        recording_gdf = recording_gdf.sort_values(
            ["outside_percentage", "_year", "_not_zoom6", "distance"],
            ascending=[True, False, True, True],
        )
        for direction in ["N", "E", "S", "W"]:
            options = recording_gdf[recording_gdf["viewDirection"] == direction]
            if options.empty:
                print(f"{direction}: no recordings")
            else:
                best = options.iloc[0]
                print(
                    f"{direction}: outside {round(best['outside_percentage'], 2)}% "
                    f"(year {int(best['_year'])}, zoom {best['zoomlevels']}, {len(options)} options)"
                )
        self.last_candidates = recording_gdf.drop(
            columns=["_year", "_zoom", "_not_zoom6"]
        ).copy()

        # print(self.last_candidates)
        recording_gdf = recording_gdf.drop_duplicates(
            subset="viewDirection", keep="first"
        ).drop(columns=["_year", "_zoom", "_not_zoom6"])
        print(f"Total recordings: {len(recording_gdf)}")

        footprint_gdf = footprint_gdf[
            footprint_gdf["imageId"].isin(recording_gdf["imageId"])
        ]

        # upsert footprint_gdf to self.oblique_metadata
        existing_metadata = gpd.read_file(self.oblique_metadata, layer="footprint")
        combined_metadata = gpd.GeoDataFrame(
            pd.concat([existing_metadata, footprint_gdf], ignore_index=True)
        )
        combined_metadata = combined_metadata.drop_duplicates(subset=["imageId"])
        combined_metadata.to_file(
            self.oblique_metadata, layer="footprint", driver="GPKG"
        )

        # upsert recording_gdf to self.oblique_metadata
        existing_recordings = gpd.read_file(self.oblique_metadata, layer="recording")
        combined_recordings = gpd.GeoDataFrame(
            pd.concat([existing_recordings, recording_gdf], ignore_index=True)
        )
        combined_recordings = combined_recordings.drop_duplicates(subset=["imageId"])
        combined_recordings.to_file(
            self.oblique_metadata, layer="recording", driver="GPKG"
        )

        return recording_gdf, footprint_gdf

    def crop_from_oblique(self, geometry, imageid, name, plot=False) -> Image.Image:
        """Crop a geometry from an oblique image.

        Args:
            geometry (shapely.geometry.Polygon): The geometry to crop.
            imageid (str): The image ID of the oblique image.
        Returns:
            np.ndarray: The pixel coordinates of the geometry in the image.
        """
        # import cameratransform as ct
        # from owslib.wcs import WebCoverageService
        # from rasterio.io import MemoryFile
        # import numpy as np

        # load metadata for imageid
        gdf = gpd.read_file(
            self.oblique_metadata, layer="recording", where=f"imageId='{imageid}'"
        )
        print(gdf["viewDirection"])
        if gdf.empty:
            raise ValueError(
                f"No metadata found for image ID {imageid}, download it first."
            )
        row = gdf.iloc[0]
        camera = self._camera_from_row(row)

        minx, miny, maxx, maxy = geometry.bounds
        bbox = (minx, miny, maxx, maxy)
        # Connect to AHN WCS
        wcs = WebCoverageService(
            "https://service.pdok.nl/rws/ahn/wcs/v1_0", version="1.0.0"
        )

        # Request DSM coverage
        response = wcs.getCoverage(
            identifier="dsm_05m",
            bbox=bbox,
            format="image/tiff",
            crs="EPSG:28992",
            resx=0.5,
            resy=0.5,
        )

        # Read the response content first
        content = response.read()

        # Read and analyze
        with MemoryFile(content) as memfile:
            with memfile.open() as dataset:
                dsm_data = dataset.read(1)

                # Remove nodata values
                if dataset.nodata is not None:
                    dsm_data = np.where(dsm_data == dataset.nodata, np.nan, dsm_data)

                high = np.nanmax(dsm_data)
                low = np.nanmin(dsm_data)

        # Define coords with top at back edge and bottom at front edge for each view direction
        all_corners = [
            (minx, miny, low),
            (maxx, miny, low),
            (maxx, maxy, low),
            (minx, maxy, low),  # Bottom corners
            (minx, miny, high),
            (maxx, miny, high),
            (maxx, maxy, high),
            (minx, maxy, high),  # Top corners
        ]

        pixels = camera.imageFromSpace(np.array(all_corners, dtype=float))

        # Get the bounding box that encompasses all visible corners and extend by 100 pixels if possible
        min_px_x = max(int(np.nanmin(pixels[:, 0])), 0)
        max_px_x = min(int(np.nanmax(pixels[:, 0])), int(row["width"]))
        min_px_y = max(int(np.nanmin(pixels[:, 1])), 0)
        max_px_y = min(int(np.nanmax(pixels[:, 1])), int(row["height"]))

        # load oblique image and crop
        from PIL import Image

        oblique_path = f"{self.oblique_tile_dir}/{imageid}.jpeg"
        if not os.path.exists(oblique_path):
            raise ValueError(f"Oblique image {imageid} not found, download it first.")

        for i in range(60):

            try:
                with Image.open(oblique_path) as oblique_image:
                    cropped_image = oblique_image.crop(
                        (min_px_x, min_px_y, max_px_x, max_px_y)
                    )
                break

            except OSError as e:
                print(
                    f"load errored {i} time(s)"
                )  # unsure if this works, error was not replicatable
                time.sleep(1000)
        oblique_image = Image.open(oblique_path)
        if min_px_x > max_px_x or min_px_y > max_px_y:
            logger.warning(
                f"Crop boundaries are not correct. min_px_x:{min_px_x} > max_px_x:{max_px_x} || min_px_y:{min_px_y} > max_px_y:{max_px_y}"
            )
            return

        cropped_image = oblique_image.crop((min_px_x, min_px_y, max_px_x, max_px_y))

        if plot:  # plot cropped image with geometry points overlaid
            import matplotlib.pyplot as plt
            from shapely.geometry import Polygon, MultiPolygon

            fig, ax = plt.subplots(figsize=(10, 10))
            ax.imshow(cropped_image)

            # Get exterior coordinates
            polygons = [geometry] if geometry.geom_type == "Polygon" else geometry.geoms

            coords = np.concatenate(
                [np.asarray(polygon.exterior.coords) for polygon in polygons]
            )

            geom_pixels_low = camera.imageFromSpace(
                np.column_stack((coords[:, 0], coords[:, 1], np.full(len(coords), low)))
            )

            # # Get exterior coordinates
            # if type(geometry) == Polygon:
            #     xx, yy = geometry.exterior.coords.xy
            # elif type(geometry) == MultiPolygon:
            #     xx, yy = [], []
            #     for polygon in geometry.geoms:
            #         pxx, pyy = polygon.exterior.coords.xy
            #         xx.append(pxx)
            #         yy.append(pyy)
            # else:
            #     TypeError(
            #         f"Geometry must be of type Polygon or MultiPolygon, not {type(geometry)}"
            #     )

            # # Plot bottom edges (at low elevation)
            # geom_pixels_low = camera.imageFromSpace(
            #     np.array(list(zip(xx, yy, [low] * len(xx))), dtype=float)
            # )
            ax.plot(
                geom_pixels_low[:, 0] - min_px_x,
                geom_pixels_low[:, 1] - min_px_y,
                color="red",
                alpha=0.5,
                label="Bottom",
            )

            # Plot top edges (at high elevation)
            geom_pixels_high = camera.imageFromSpace(
                np.column_stack(
                    (coords[:, 0], coords[:, 1], np.full(len(coords), high))
                )
            )

            ax.plot(
                geom_pixels_high[:, 0] - min_px_x,
                geom_pixels_high[:, 1] - min_px_y,
                color="blue",
                alpha=0.5,
                label="Top",
            )

            # Plot vertical edges connecting bottom to top
            for i in range(len(coords) - 1):
                vertical_edge = camera.imageFromSpace(
                    np.array(
                        [
                            [coords[i, 0], coords[i, 1], low],
                            [coords[i, 0], coords[i, 1], high],
                        ],
                        dtype=float,
                    )
                )

                ax.plot(
                    vertical_edge[:, 0] - min_px_x,
                    vertical_edge[:, 1] - min_px_y,
                    color="green",
                    alpha=0.3,
                )

            # # Plot top edges (at high elevation)
            # geom_pixels_high = camera.imageFromSpace(
            #     np.array(list(zip(coo, yy, [high] * len(xx))), dtype=float)
            # )
            # ax.plot(
            #     geom_pixels_high[:, 0] - min_px_x,
            #     geom_pixels_high[:, 1] - min_px_y,
            #     color="blue",
            #     alpha=0.5,
            #     label="Top",
            # )

            # # Plot vertical edges connecting bottom to top
            # for i in range(len(xx) - 1):  # Exclude last point as it's same as first
            #     vertical_edge = camera.imageFromSpace(
            #         np.array([[xx[i], yy[i], low], [xx[i], yy[i], high]], dtype=float)
            #     )
            #     ax.plot(
            #         vertical_edge[:, 0] - min_px_x,
            #         vertical_edge[:, 1] - min_px_y,
            #         color="green",
            #         alpha=0.3,
            #     )

            ax.legend()
            plt.show()

        cropped_image.save(
            f"{self.oblique_cutout_dir}/{name}_{row['viewDirection']}.jpeg",
            "JPEG",
            quality=100,
        )
        return cropped_image
