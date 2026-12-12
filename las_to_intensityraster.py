'''Script to Extract LiDAR Intensity Raster'''

import laspy
import numpy as np
import rasterio
from rasterio.transform import from_origin


def laz_to_intensity_geotiff(
    laz_path,
    output_tif="intensity.tif",
    resolution=0.25,
    agg="mean",
    nodata_val=-9999.0,
    crs_override=None,
):
    """
    Reads a .laz/.las file and exports a georeferenced intensity GeoTIFF (.tif).

    Parameters:
        laz_path (str): Path to input .laz or .las file.
        output_tif (str): Path for output .tif file.
        resolution (float): Pixel size in the point cloud's coordinate units (e.g., meters).
        agg (str): Aggregation method per pixel: 'mean' or 'max'.
        nodata_val (float): Value assigned to empty pixels with no LiDAR returns.
        crs_override (str): Optional EPSG string (e.g., 'EPSG:28992') if LAZ header lacks CRS.
    """
    # 1. Read LAZ file and extract coordinates + intensity
    las = laspy.read(laz_path)
    x = np.asarray(las.x)
    y = np.asarray(las.y)
    intensity = np.asarray(las.intensity, dtype=np.float32)

    # Extract CRS from LAZ header (requires pyproj/laspy CRS support)
    crs = crs_override
    if crs is None:
        try:
            parsed_crs = las.header.parse_crs()
            if parsed_crs is not None:
                crs = parsed_crs.to_wkt()
        except Exception:
            crs = None

    # 2. Define grid bounds snapped cleanly to resolution
    x_min = np.floor(x.min() / resolution) * resolution
    y_max = np.ceil(y.max() / resolution) * resolution
    x_max = np.ceil(x.max() / resolution) * resolution
    y_min = np.floor(y.min() / resolution) * resolution

    cols = int(np.round((x_max - x_min) / resolution))
    rows = int(np.round((y_max - y_min) / resolution))

    # Compute 0-based pixel indices (row 0 = top / y_max)
    col_idx = np.clip(
        np.floor((x - x_min) / resolution).astype(np.int64), 0, cols - 1
    )
    row_idx = np.clip(
        np.floor((y_max - y) / resolution).astype(np.int64), 0, rows - 1
    )

    # 3. Aggregate intensity per pixel
    grid = np.full((rows, cols), nodata_val, dtype=np.float32)

    if agg == "mean":
        intensity_sum = np.zeros((rows, cols), dtype=np.float64)
        counts = np.zeros((rows, cols), dtype=np.int64)
        np.add.at(intensity_sum, (row_idx, col_idx), intensity)
        np.add.at(counts, (row_idx, col_idx), 1)

        valid = counts > 0
        grid[valid] = (intensity_sum[valid] / counts[valid]).astype(np.float32)

    elif agg == "max":
        temp = np.full((rows, cols), -np.inf, dtype=np.float32)
        np.maximum.at(temp, (row_idx, col_idx), intensity)
        valid = np.isfinite(temp)
        grid[valid] = temp[valid]

    else:
        raise ValueError("agg must be 'mean' or 'max'")

    # 4. Build affine geotransform (top-left corner + pixel size)
    transform = from_origin(x_min, y_max, resolution, resolution)

    # 5. Write compressed GeoTIFF
    with rasterio.open(
        output_tif,
        "w",
        driver="GTiff",
        height=rows,
        width=cols,
        count=1,
        dtype=np.float32,
        crs=crs,
        transform=transform,
        nodata=nodata_val,
        compress="deflate",
        tiled=True,
    ) as dst:
        dst.write(grid, 1)

    print(
        f"Saved {output_tif} | Shape: {cols}x{rows} px | CRS detected: {crs is not None}"
    )


if __name__ == "__main__":
    laz_to_intensity_geotiff(
        "AHN6_2026_C_182000_579000.LAZ",
        output_tif="AHN6_2026_C_182000_579000_intensity.tif",
        resolution=0.5,
        agg="mean",
        crs_override="EPSG:28992"  # Uncomment to force a specific CRS if missing in header
    )