from fredtools._typing import *
from fredtools import getLogger
_logger = getLogger(__name__)


def mapStructToImg(img: SITKImage, RSfileName: PathLike, structName: str, binaryMask: bool = False, areaFraction: Annotated[float, Field(strict=True, ge=0, le=1)] = 0.5, displayInfo: bool = False) -> SITKImage:
    """Map structure to image and create a mask.

    The function reads a `structName` structure from the RS dicom file and maps it to
    the frame of reference of `img` defined as a SimpleITK image object. The created
    mask is an image with the same frame of reference (origin, spacing, direction
    and size) as the `img` with values larger than 0 for voxels inside the contour
    and values 0 outside. In primary usage, the function produces floating masks, i.e., the value
    of each voxel describes its fractional occupancy by the structure.
    It is assumed that the image is 3D and has a diagonal direction, which means that
    the axes describe X, Y and Z directions, respectively, each of them possibly reversed
    (for instance a CT of a patient in the prone position). The frame of reference of
    the `img` is not specified, in particular, the Z-spacing does not have to be
    the same as the structure Z-spacing.

    Parameters
    ----------
    img : SimpleITK Image
        Object of a SimpleITK 3D image.
    RSfileName : string
        Path String to dicom file with structures (RS file).
    structName : string
        Name of the structure to be mapped.
    binaryMask : bool, optional
        Determine binary mask production using `areaFraction` parameter. (def. False)
    areaFraction : scalar, optional
        Fraction of pixel area occupancy to calculate binary mask.
        Used only if binaryMask==True. (def. 0.5)
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK Image
        An object of a SimpleITK image describing a floating or binary mask.

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK 3D image object.
    ValueError
        If the RS file is not a proper dicom describing structures,
        if the image direction is not diagonal (the axes are not aligned
        with the X, Y and Z directions), if `areaFraction` is not a scalar
        in the range 0-1, if the structure cannot be found in the RS file,
        or if not all Z (depth) positions in a contour are the same.
    RuntimeError
        If the contour depths have no common step of at least 0.1 mm,
        if not all contour depths are represented in the created mask,
        or if the resulting floating or binary mask is incorrect.

    See Also
    --------
        cropImgToMask : crop image to mask boundary.
        getDVHMask : calculate DVH for the mask.

    Notes
    -----
    1. the functionality of ``gatetools`` package has been tested, but it turned
    out that it does not consider holes and detached structures. Therefore, a new
    approach has been implemented

    2. The mapping is done for each contour separately. If more than one contour is defined at depth, then 
    the contours are summed with XOR operation, utilising the shapely library. The mapping of each contour is 
    done in 2D, meaning slice by slice. The resulting image has  the voxel size and shape the same as 
    the input `img` in X and Y directions. The voxel size in the Z direction is the largest step which
    divides all the distances between consecutive contours, i.e. the contour slice distance for regularly
    contoured structures, taking into account gaps, holes and detached contours. Contours drawn at depths
    which are not multiples of the smallest contour distance (e.g. a few marks on arbitrary slices) are
    mapped as slabs of that step thickness at their own depths, with gaps in between. The distances are
    taken with a precision of 0.001 mm and a step smaller than 0.1 mm raises a RuntimeError. If all the contours
    lie at a single depth, no contour slice distance exists and the voxel size in the Z direction is taken
    from the input `img`, i.e. the structure is one image slice thick. The shape of
    the image in the Z direction is equal to the contour boundings in the Z direction, enlarged
    by one empty slice at each end, so that the mask fades to zero over one contour step beyond
    the first and the last contour. Such image mask is then resampled to the frame of reference of
    the input `img`. In fact, the resampling is applied only to the Z direction, because the frame of 
    reference of X and Y directions are the same as the input `img`.

    3. The mapping is done slice by slice along the image Z axis, therefore the image direction must be
    diagonal, i.e. the image axes must be aligned with the X, Y and Z directions. Any of the axes may be
    reversed (e.g. the X and Y axes of a CT of a patient in the prone position): the intermediate mask is
    created in the frame of reference of the input `img`, including its direction, and the result is the
    same as for the image expressed with the identity direction. An image with an oblique (non-diagonal)
    direction raises a ValueError.
    """
    import fredtools as ft
    import numpy as np
    import SimpleITK as sitk
    import shapely as sph
    from multiprocessing import Pool

    if not ft._imgTypeChecker.isSITK3D(img, raiseError=True):
        raise ValueError(f"The image is a SimpleITK image of dimension {img.GetDimension()}. Only mapping ROI to 3D images are supported now.")

    if not ft.ImgIO.dicom_io._isDicomRS(RSfileName):
        raise ValueError(f"The file {RSfileName} is not a proper dicom describing structures.")

    # the mapping is done slice by slice along the image Z axis, so the image axes must be aligned with the X, Y and Z directions (any of them may be reversed)
    imgDirection = ft.ImgAnalyse.imgAnalyse._getDirectionArray(img)
    if not np.allclose(np.abs(imgDirection), np.identity(img.GetDimension())):
        error = ValueError(f"The image direction {img.GetDirection()} is not diagonal. Only images with the axes aligned with the X, Y and Z directions (possibly reversed) are supported.")
        _logger.error(error)
        raise error
    if not ft.ImgAnalyse.imgAnalyse._isDirectionIdentity(img):
        _logger.debug(f"The image direction {img.GetDirection()} is not identity. The structure is mapped in the frame of reference of the image, including the reversed axes.")

    # set the number of CPUs to be used
    CPUNo = ft.getCPUNo(ft.CPUNO)

    # check if fraction area is correct
    if binaryMask:
        if not isinstance(areaFraction, float) or areaFraction < 0 or areaFraction > 1:
            error = ValueError(f"The parameter 'areaFraction' must be a scalar larger or equal to 0 and less or equal to 1.")
            _logger.error(error)
            raise error

    # check if the structName is in the RS dicom
    if not structName in ft.getRSInfo(RSfileName).ROIName.tolist():
        error = ValueError(f"The structure '{structName}' can not be found in the dicom RS file {RSfileName}")
        _logger.error(error)
        raise error

    _logger.debug(f"Mapping structure '{structName}' to the image.")

    # get structure contour and structure info
    StructureContours, StructInfo = ft.ImgIO.dicom_io._getStructureContoursByName(RSfileName, structName)

    # check if the StructureContours is empty and return an empty mask (filled with 0) if true
    if len(StructureContours) == 0:
        # make an empty mask (filled with 0)
        imgMask = sitk.Cast(img, sitk.sitkUInt8)
        imgMask *= 0
        # set additional metadata
        imgMask.SetMetaData("ROIColor", str(StructInfo["Color"]))
        imgMask.SetMetaData("ROIName", StructInfo["Name"])
        imgMask.SetMetaData("ROINumber", str(StructInfo["Number"]))
        imgMask.SetMetaData("ROIGenerationAlgorithm", StructInfo["GenerationAlgorithm"])
        imgMask.SetMetaData("ROIType", StructInfo["Type"])

        if displayInfo:
            _logger.warning("No 'StructureContours' was defined for this structure and an empty mask was returned.")
            logStr = ["Mapping structure name (type): '{:s}' ({:s})".format(StructInfo["Name"], StructInfo["Type"]),
                      "Structure volume: {:.3f} cm3".format(ft.arr(imgMask).sum() * np.prod(np.array(imgMask.GetSpacing())) / 1e3)]
            _logger.info("\n\t".join(logStr) + "\n\t" + ft.ImgAnalyse.imgInfo._displayImageInfo(imgMask))

        return imgMask

    # add the first point at the end of the contour for each contour (to make sure that the contour is closed)
    StructureContours = [np.append(StructureContour, np.expand_dims(StructureContour[0], axis=0), axis=0) for StructureContour in StructureContours]

    # check if all Z positions are the same for each contour
    for StructureContour in StructureContours:
        if not len(np.unique(StructureContour[:, 2])) == 1:
            error = ValueError(f"Not all Z (depth) position in contour are the same.")
            _logger.error(error)
            raise error

    # check if all contour vertices are defined inside the image extent
    StructureContoursExtent = np.stack((np.min(np.concatenate(StructureContours, axis=0), axis=0), np.max(np.concatenate(StructureContours, axis=0), axis=0)))
    if not all(tuple([ft.isPointInside(img, StructureContoursExtent)])):
        _logger.debug(f"Some vertices of the structure '{structName}' are defined outside the image extent.\n" +
                      f"The image extent is {ft.getExtent(img)}\n" +
                      f"and the contour extent is {StructureContoursExtent.T.tolist()}.")

    # sort structure contours by Z position
    StructureContours.sort(key=lambda StructureContour: StructureContour[0, 2])

    # get depth for each contour
    StructureContoursDepths = np.array([StructureContour[0, 2] for StructureContour in StructureContours])

    # convert all structure contours to shapely polygons
    """
    note: the shapely polygons are created with the assumption that the contour is closed
    note: the conversion is done to a simple shapely polygon with possible interiors (holes) or to a MultiPolygon 
    when more detached contours exist on the same depth.
    """
    StructurePolygons = []
    StructurePolygonsDepths = np.array([])
    for StructureContoursDepth in np.unique(StructureContoursDepths):

        # get list of indices for given depth
        StructureContoursDepthsIdx = np.where(StructureContoursDepths == StructureContoursDepth)[0]

        # create a list of shapely polygons for each structure contour at a given depth
        StructurePolygonList = [sph.Polygon(StructureContours[StructureContoursDepthIdx]) for StructureContoursDepthIdx in StructureContoursDepthsIdx]

        # make the union of all polygons with XOR
        """
        If the StructurePolygon is a Polygon, it means that there is a single exterior (filling) and can be multiple interiors (holes). The Polygon is converted to more general MultiPolygon then.
        If the StructurePolygon is already a MultiPolygon, it means that there can be multiple exteriors (filling) with multiple interiors (holes) each.
        """
        StructurePolygonMultiPolygon = sph.symmetric_difference_all(StructurePolygonList)
        if isinstance(StructurePolygonMultiPolygon, sph.Polygon):
            StructurePolygons.append(StructurePolygonMultiPolygon)
            StructurePolygonsDepths = np.append(StructurePolygonsDepths, StructureContoursDepth)
        elif isinstance(StructurePolygonMultiPolygon, sph.MultiPolygon):
            for StructurePolygon in StructurePolygonMultiPolygon.geoms:
                StructurePolygons.append(StructurePolygon)
                StructurePolygonsDepths = np.append(StructurePolygonsDepths, StructureContoursDepth)
        else:
            _logger.warning(f"The contour at depth {StructureContoursDepth} for the structure '{structName}' is cannot be properly mapped to polygon nor multipolygon, but was mapped to {type(StructurePolygonMultiPolygon)} instead.")

    # get contour spacing in Z direction as the largest step which divides all the distances between consecutive contours.
    """
    note: distance 0 means that detached contours exist in the structure
    note: more than a single distance (excluding 0) means that a gap exists in the structure
    note: the step is the minimum distance for regularly contoured structures; it is smaller only when some contours lie
          at depths which are not multiples of the minimum distance (e.g. a few marks drawn on arbitrary slices),
          so that each contour is mapped as a slab of the step thickness at its own depth, with gaps in between
    note: the distances are taken with a precision of 0.001 mm; a step smaller than 0.1 mm means that the depths are irregular
    """
    StructureDistancesZ = np.round(np.diff(StructurePolygonsDepths), decimals=3)
    StructureDistancesZ = StructureDistancesZ[StructureDistancesZ > 0]
    singleDepth = StructureDistancesZ.size == 0
    if singleDepth:
        # all the contours lie at a single depth, so no contour spacing exists: the structure is taken to be one image slice thick
        StructureSpacingZ = float(img.GetSpacing()[2])
        _logger.debug(f"The structure '{structName}' is defined at a single depth. The image Z spacing of {StructureSpacingZ} mm was used as the structure thickness.")
    else:
        StructureSpacingZ = float(np.gcd.reduce(np.round(StructureDistancesZ * 1000).astype(int))) / 1000
        if StructureSpacingZ < 0.1:
            error = RuntimeError(f"The depths of the contours of the structure '{structName}' do not lie on a common grid: the distances between consecutive contours {np.unique(StructureDistancesZ).tolist()} mm have a common step of {StructureSpacingZ} mm, smaller than 0.1 mm.")
            _logger.error(error)
            raise error
        if StructureSpacingZ < np.min(StructureDistancesZ):
            _logger.debug(f"The distances between consecutive contours of the structure '{structName}' ({np.unique(StructureDistancesZ).tolist()} mm) are not multiples of the minimum distance. The common step of {StructureSpacingZ} mm was used as the structure slice thickness.")

    # prepare an empty mask
    """
    note: the mask size in Z direction is the number of steps between the lowest and the highest contour depth enlarged by three slices:
          the slice of the highest contour and one empty slice at each end, so that the mask fades to zero over one step beyond
          the first and the last contour (a structure at a single depth gets one empty slice below and one above)
    note: the mask size in XY direction is the same as the image size
    note: the mask origin in Z direction is set to the minimum depth of the structure minus the spacing (to include additional slice),
          or to the maximum depth plus the spacing if the image Z axis is reversed, so that the mask grows along the image Z axis
    note: the mask origin and direction in XY direction are the same as the image origin and direction, so that the mask
          covers exactly the image extent also for reversed axes (e.g. a CT of a patient in the prone position)
    """
    imgMaskOriginZ = StructurePolygonsDepths.min() - StructureSpacingZ if imgDirection[2, 2] > 0 else StructurePolygonsDepths.max() + StructureSpacingZ
    imgMaskBase = ft.createImg(size=[img.GetSize()[0], img.GetSize()[1], int(np.ceil(((StructurePolygonsDepths.max() - StructurePolygonsDepths.min())/StructureSpacingZ))+3)],
                               origin=[img.GetOrigin()[0], img.GetOrigin()[1], imgMaskOriginZ],
                               spacing=[img.GetSpacing()[0], img.GetSpacing()[1], StructureSpacingZ],
                               centered=False)
    imgMaskBase.SetDirection(img.GetDirection())
    imgMaskBase = sitk.Cast(imgMaskBase, sitk.sitkFloat64)

    # verify if all contour depths are present in the mask depths (with the precision of the contour distances)
    imgMaskBaseDepths = np.asarray(ft.getVoxelCenters(imgMaskBase)[2])
    if not np.all(np.min(np.abs(np.asarray(StructurePolygonsDepths)[:, np.newaxis] - imgMaskBaseDepths[np.newaxis, :]), axis=1) < 1e-3):
        error = RuntimeError(f"Not all depths defined in contour are represented in the created mask.")
        _logger.debug(str(error) + f" Structure depths: {StructurePolygonsDepths}, Mask depths: {imgMaskBaseDepths}")
        raise error

    # Crop the structure polygons to fit in the image mask
    imgMaskExtent = ft.getExtent(imgMaskBase)
    imgMaskSlicePolygon = sph.Polygon.from_bounds(xmin=imgMaskExtent[0][0], xmax=imgMaskExtent[0][1], ymin=imgMaskExtent[1][0], ymax=imgMaskExtent[1][1])
    for StructurePolygonIdx, StructurePolygon in enumerate(StructurePolygons):
        if not imgMaskSlicePolygon.contains(StructurePolygon):
            StructurePolygons[StructurePolygonIdx] = imgMaskSlicePolygon.intersection(StructurePolygon)

    # remove the structure polygons lying completely outside the image mask (empty or with no area after cropping)
    StructurePolygonsOutsideNo = sum(StructurePolygon.area == 0 for StructurePolygon in StructurePolygons)
    if StructurePolygonsOutsideNo:
        StructurePolygons = [StructurePolygon for StructurePolygon in StructurePolygons if StructurePolygon.area > 0]
        _logger.debug(f"{StructurePolygonsOutsideNo} contour(s) of the structure '{structName}' lie completely outside the image extent and were not mapped.")

    # convert all structure Polygons from the physical to pixel coordinates
    StructurePolygonsPx = sph.transform(StructurePolygons, lambda point: np.array(ft.transformPhysicalPointToContinuousIndex(imgMaskBase, point)), include_z=True)

    # map all structure contours to structure arrays using multiprocessing
    """
    The 2D arrays are of various sizes depending on the structure contour bounding box. 
    The 2D arrays are in floating numbers in the range 0-1, showing the voxel occupancy by the structure contour.
    """
    with Pool(CPUNo) as p:
        StructureArrays = p.map(_getStructureArray, StructurePolygonsPx)

    # correct each structure contour array for the size
    imgMaskSize = imgMaskBase.GetSize()
    for StructureArrayIdx, StructureArray in enumerate(StructureArrays):
        StructureArray = StructureArray[0: imgMaskSize[1], 0: imgMaskSize[0]]  # clip array to given shape if needed
        StructureArray = np.pad(StructureArray, ((0, imgMaskSize[1] - StructureArray.shape[0]), (0, imgMaskSize[0] - StructureArray.shape[1])))  # pad array to given shape if needed
        StructureArrays[StructureArrayIdx] = StructureArray

    # merge the structure contours arrays into a single mask
    arrMask = sitk.GetArrayFromImage(imgMaskBase)
    for StructureArray, StructurePolygonPx in zip(StructureArrays, StructurePolygonsPx):
        maskDepthIdx = int(np.round(sph.get_coordinates(StructurePolygonPx, include_z=True)[0, 2]))

        arrMask[maskDepthIdx, :, :] += StructureArray

    imgMask = sitk.GetImageFromArray(arrMask)
    imgMask.CopyInformation(imgMaskBase)

    # interpolate mask to input image
    imgMask = sitk.Resample(imgMask, img, interpolator=ft._helper.setSITKInterpolator(interpolation="linear"))

    # prepare binary mask if requested, with fraction area threshold
    if binaryMask:
        try:
            imgMask = ft.floatingToBinaryMask(imgMask, threshold=areaFraction)
        except TypeError:
            error = RuntimeError("The structure was mapped but the binary mask is incorrect.")
            _logger.error(error)
            _logger.debug(ft.ImgAnalyse.imgInfo._displayImageInfo(imgMask))
            raise error
    else:
        imgMask = sitk.Cast(imgMask, sitk.sitkFloat64)
        # make sure the image is a floating mask
        try:
            ft._imgTypeChecker.isSITK_maskFloating(imgMask, raiseError=True)
        except TypeError:
            error = RuntimeError("The structure was mapped but the floating mask is incorrect.")
            _logger.error(error)
            _logger.debug(ft.ImgAnalyse.imgInfo._displayImageInfo(imgMask))
            raise error

    # set additional metadata
    imgMask.SetMetaData("ROIColor", str(StructInfo["Color"]))
    imgMask.SetMetaData("ROIName", StructInfo["Name"])
    imgMask.SetMetaData("ROINumber", str(StructInfo["Number"]))
    imgMask.SetMetaData("ROIGenerationAlgorithm", StructInfo["GenerationAlgorithm"])
    imgMask.SetMetaData("ROIType", StructInfo["Type"])

    if displayInfo:
        logStr = ["Mapping structure name (type): '{:s}' ({:s})".format(StructInfo["Name"], StructInfo["Type"]),
                  "Structure volume: {:.3f} cm³".format(ft.arr(imgMask).sum() * np.prod(np.array(imgMask.GetSpacing())) / 1e3)]
        _logger.info("\n\t".join(logStr) + "\n\t" + ft.ImgAnalyse.imgInfo._displayImageInfo(imgMask))

    return imgMask


def _getLineSegmentPixels(lineSegmentStart: NDArray, lineSegmentEnd: NDArray) -> NDArray:
    """
    Uses Xiaolin Wu's line algorithm to interpolate all of the pixels along a
    straight line segment, given two points lineSegmentStart and lineSegmentEnd.
    See also: http://en.wikipedia.org/wiki/Xiaolin_Wu's_line_algorithm
    """
    import numpy as np

    lineSegment = np.stack((lineSegmentStart, lineSegmentEnd))
    dxy = np.diff(lineSegment.T)[:, 0]
    steep = np.abs(dxy[0]) < np.abs(dxy[1])

    if steep:
        lineSegment = lineSegment[:, ::-1]
        dxy = dxy[::-1]
    if not (lineSegment[1, 0] - lineSegment[0, 0]) > 0:
        lineSegment = lineSegment[::-1, :]

    if dxy[0] == 0:  # the dxy[0]==0 when the starting and ending points of a segment line are the same
        gradient = 0
    else:
        gradient = dxy[1] / dxy[0]

    # handle the first and the last endpoint
    xyend = np.array((np.round(lineSegment[0, 0]), lineSegment[0, 1] + gradient * (np.round(lineSegment[0, 0]) - lineSegment[0, 0])))
    xends = np.round(lineSegment[:, 0])
    yends = lineSegment[:, 1] + gradient * (xends - lineSegment[:, 0])
    xycoordsEnds = np.array(((xends[0], yends[0]), (xends[1], yends[1]), (xends[0], yends[0] + 1), (xends[1], yends[1] + 1)), dtype=int)

    # main loop
    xycoordsInside = np.empty((0, 2), dtype=int)

    intery = xyend[1] + gradient
    for px in range(xycoordsEnds[0, 0] + 1, xycoordsEnds[1, 0]):
        xycoordsInside = np.append(xycoordsInside, np.array([[px, int(intery)]]), axis=0)
        xycoordsInside = np.append(xycoordsInside, np.array([[px, int(intery) + 1]]), axis=0)
        intery = intery + gradient

    # merge inside and start/end pixels
    xycoords = np.concatenate((xycoordsEnds, xycoordsInside))

    if steep:
        xycoords = xycoords[:, ::-1]

    return xycoords


def _getStructureContourBorderPixels(StructureContourPx: NDArray) -> NDArray:
    """
    Calculates all pixels along a polygon.
    """
    import numpy as np

    StructureContourBorderPixels = np.empty((0, 2), dtype=int)
    for lineSegmentIdx in range(len(StructureContourPx) - 1):
        StructureContourBorderPixels = np.append(StructureContourBorderPixels, _getLineSegmentPixels(StructureContourPx[lineSegmentIdx], StructureContourPx[lineSegmentIdx + 1]), axis=0)

    # remove duplicated pixels
    StructureContourBorderPixels = np.unique(StructureContourBorderPixels, axis=0)
    return StructureContourBorderPixels


def _getStructureArray(StructurePolygonPx: ShapePolygon) -> NDArray:
    """
    Maps a structure polygon given in pixel coordinates (continuous indices) to a 2D array of the pixel occupancy:
    1 for the pixels lying completely inside the polygon, the area of the pixel inside the polygon for the pixels
    crossed by the contour, and 0 outside, so that the sum of the array is the polygon area.
    """
    import shapely as sph

    # get a list of pixels at the contour exterior
    StructureContourBorderPixels = _getStructureContourBorderPixels(np.array(StructurePolygonPx.exterior.xy).T)
    if len(StructurePolygonPx.interiors) != 0:
        for StructureContoursPxPolygonInterior in StructurePolygonPx.interiors:
            StructureContourBorderPixels = np.append(StructureContourBorderPixels, _getStructureContourBorderPixels(np.array(StructureContoursPxPolygonInterior.xy).T), axis=0)

    # convert the contour and contour pixels to polygons
    StructureContourBorderPixelsPolygons = [sph.Polygon(StructureContourBorderPixel + np.array([[-0.5, -0.5], [-0.5, 0.5], [0.5, 0.5], [0.5, -0.5]])) for StructureContourBorderPixel in StructureContourBorderPixels]

    # remove remaining pixels at the contour border that do not intersect with the contour
    StructureContourBorderPixelsPolygonsIntersects = [StructureContourBorderPixelsPlygon.intersects(StructurePolygonPx.boundary) for StructureContourBorderPixelsPlygon in StructureContourBorderPixelsPolygons]
    StructureContourBorderPixels = StructureContourBorderPixels[StructureContourBorderPixelsPolygonsIntersects]
    StructureContourBorderPixelsPolygons: list = np.array(StructureContourBorderPixelsPolygons)[StructureContourBorderPixelsPolygonsIntersects].tolist()

    # generate contour slice
    arr = np.zeros(StructureContourBorderPixels.max(axis=0)[::-1] + 1, dtype="float")

    # fill pixels inside the contour
    """
    note: the pixels with the center inside the polygon are set to 1; the pixels crossed by the contour are set below to the
          area inside the polygon, so the remaining ones lie completely inside. Unlike a flood fill from a single point,
          this fills all the inside, also when the pixels crossed by the contour split it into separate regions
          (e.g. thin parts of the polygon or a polygon with a hole) or when the starting point is a pixel crossed by the contour.
    """
    pixelsY, pixelsX = np.indices(arr.shape)
    arr[sph.contains_xy(StructurePolygonPx, pixelsX, pixelsY)] = 1

    # calculate the contour pixels area inside the contour
    StructureContourBorderPixelsArea = [StructureContourBorderPixelsPolygon.intersection(StructurePolygonPx).area for StructureContourBorderPixelsPolygon in StructureContourBorderPixelsPolygons]

    # set contour pixels with the area inside the contour
    arr[StructureContourBorderPixels[:, 1], StructureContourBorderPixels[:, 0]] = StructureContourBorderPixelsArea

    return arr


def floatingToBinaryMask(imgMask: SITKImage, threshold: Annotated[float, Field(strict=True, ge=0, le=1)] = 0.5, thresholdEqual: bool = False, displayInfo: bool = False) -> SITKImage:
    """Convert floating mask to binary mask.

    The function converts an image defined as an instance of a SimpleITK
    image object describing a floating mask to a binary mask image, based on
    a given threshold.

    Parameters
    ----------
    imgMask : SimpleITK Image
        An object of a SimpleITK image describing a floating mask.
    threshold : scalar, optional
        The threshold to calculate the binary mask. (def. 0.5)
    thresholdEqual : bool, optional
        Determines whether voxels with values equal to the `threshold` are included
        in the binary mask: if True, a greater-than-or-equal comparison is used and
        the `threshold` must be larger than 0; if False, a greater-than comparison
        is used. (def. False)
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK Image
        An object of a SimpleITK image describing a binary mask (0/1 values).

    Raises
    ------
    TypeError
        If `imgMask` is not an instance of a SimpleITK image object
        describing a floating mask, or if `threshold` is not a scalar.
    ValueError
        If `threshold` is not in the range 0-1 (the range excludes 0
        when `thresholdEqual` is True).
    RuntimeError
        If the resulting binary mask is incorrect.

    See Also
    --------
        mapStructToImg : mapping a structure to an image to create a mask.
    """
    import fredtools as ft
    import SimpleITK as sitk
    import numpy as np

    ft._imgTypeChecker.isSITK_maskFloating(imgMask, raiseError=True)

    # check if the threshold is correct
    if not isinstance(threshold, Numeric):
        error = TypeError(f"The parameter 'threshold' must be a scalar.")
        _logger.error(error)
        raise error

    if thresholdEqual:
        if threshold <= 0 or threshold > 1:
            error = ValueError(f"If thresholdEqual=True, then the parameter 'threshold' must be a scalar larger than 0 and less or equal to 1.")
            _logger.error(error)
            raise error
    else:
        if threshold < 0 or threshold > 1:
            error = ValueError(f"If thresholdEqual=False, then the parameter 'threshold' must be a scalar larger or equal to 0 and less or equal to 1.")
            _logger.error(error)
            raise error

    if thresholdEqual:
        imgMaskBinary = imgMask >= threshold
    else:
        imgMaskBinary = imgMask > threshold

    imgMaskBinary = ft._helper.copyImgMetaData(imgMask, imgMaskBinary)

    # make sure the image is a binary mask
    try:
        ft._imgTypeChecker.isSITK_maskBinary(imgMaskBinary, raiseError=True)
    except TypeError:
        error = RuntimeError("The input image is a floating mask but the binary mask is incorrect.")
        _logger.error(error)
        raise error

    if displayInfo:
        _logger.info(ft.ImgAnalyse.imgInfo._displayImageInfo(imgMaskBinary))

    return imgMaskBinary


def cropImgToMask(img: SITKImage, imgMask: SITKImage, displayInfo: bool = False) -> SITKImage:
    """Crop image to mask boundary.

    The function calculates the boundaries of the `imgMask` defined
    as an instance of a SimpleITK image object describing a binary or floating mask
    and crops the `img` defined as an instance of a SimpleITK image object to
    these boundaries. The boundaries mean here the most extreme positions of
    positive values (1 for binary mask and above 0 for floating mask) of
    the mask in each direction. The function exploits the SimpleITK.Crop routine.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    imgMask : SimpleITK Image
        An object of a SimpleITK image describing a mask.
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK Image
        An object of a SimpleITK image.

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image object, or if
        `imgMask` is not an instance of a SimpleITK image object describing a mask.
    ValueError
        If the frames of reference of `img` and `imgMask` are not the same.

    See Also
    --------
        mapStructToImg : mapping a structure to an image to create a mask.
    """
    import numpy as np
    import SimpleITK as sitk
    import fredtools as ft
    import copy

    ft._imgTypeChecker.isSITK(img, raiseError=True)
    ft._imgTypeChecker.isSITK_mask(imgMask, raiseError=True)

    # check FoR of the image and the mask
    if not ft.compareImgFoR(img, imgMask):
        error = ValueError(f"FoR of the 'img' {img.GetSize()} must be the same as the FoR of the 'imgMask' {imgMask.GetSize()}.")
        _logger.error(error)
        raise error

    # convert the floating mask to binary with a minimum threshold larger than 0
    if ft._imgTypeChecker.isSITK_maskFloating(imgMask):
        imgMask = floatingToBinaryMask(imgMask, threshold=0, thresholdEqual=False)

    labelStatistics = sitk.LabelStatisticsImageFilter()
    labelStatistics.Execute(imgMask, imgMask)
    boundingBox = labelStatistics.GetBoundingBox(1)  # [xmin, xmax, ymin, ymax, zmin, zmax]
    lowerBoundaryCropSize = boundingBox[0::2]
    upperBoundaryCropSize = np.array(img.GetSize()) - np.array(boundingBox[1::2]) - 1
    imgCrop = sitk.Crop(img, lowerBoundaryCropSize=lowerBoundaryCropSize, upperBoundaryCropSize=[int(i) for i in upperBoundaryCropSize])

    if displayInfo:
        _logger.info(ft.ImgAnalyse.imgInfo._displayImageInfo(imgCrop))

    return imgCrop


def setValueMask(img: SITKImage, imgMask: SITKImage, value: Numeric, outside: bool = True, displayInfo: bool = False) -> SITKImage:
    """Set value inside/outside mask.

    The function sets the values of the `img` defined as an instance of
    a SimpleITK object that are inside or outside a binary or floating mask
    described by the `imgMask`, defined as an instance of a SimpleITK object
    describing a mask. The inside of the mask is defined for voxels with 1 for the binary mask
    and above 0 for the floating mask. The function is a simple wrapper for the SimpleITK.Mask routine.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    imgMask : SimpleITK Image
        An object of a SimpleITK image describing a mask.
    value : scalar
        value to be set (the type will be mapped to the type of `img`).
    outside : bool, optional
        Determine if the values should be set outside the mask
        (where mask values are equal to 0) or inside the mask
        (where mask values are above 0) (def. True meaning
        outside the mask)
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK Image
        An object of a SimpleITK image.

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image object, or if
        `imgMask` is not an instance of a SimpleITK image object describing a mask.
    ValueError
        If the frames of reference of `img` and `imgMask` are not the same.

    See Also
    --------
        mapStructToImg : mapping a structure to an image to create a mask.
    """
    import SimpleITK as sitk
    import fredtools as ft

    ft._imgTypeChecker.isSITK(img, raiseError=True)
    ft._imgTypeChecker.isSITK_mask(imgMask, raiseError=True)

    # check FoR of the image and the mask
    if not ft.compareImgFoR(img, imgMask):
        raise ValueError(f"FoR of the 'img' {img.GetSize()} must be the same as the FoR of the 'imgMask' {imgMask.GetSize()}.")

    # convert the floating mask to binary with a minimum threshold larger than 0
    if ft._imgTypeChecker.isSITK_maskFloating(imgMask):
        imgMask = floatingToBinaryMask(imgMask, threshold=0, thresholdEqual=False)

    if outside:
        maskingValue = 0
    else:
        maskingValue = 1

    imgMasked = sitk.Mask(img, imgMask, outsideValue=value, maskingValue=maskingValue)  # type: ignore

    if displayInfo:
        _logger.info(ft.ImgAnalyse.imgInfo._displayImageInfo(imgMasked))

    return imgMasked


def setNaNImg(img: SITKImage, value: Numeric = 0, displayInfo: bool = False) -> SITKImage:
    """Replace NaN values in the image.

    The function replaces NaN values in the image defined as an instance of a SimpleITK
    image object with a specified value. The function exploits the numpy.isnan routine.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    value : scalar, optional
        Value to replace NaN values. (def. 0)
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK Image
        An object of a SimpleITK image.

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image object.
    """
    import SimpleITK as sitk
    import fredtools as ft

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    # Create a mask of NaN values
    imgMaskNaN = sitk.GetImageFromArray(np.isnan(sitk.GetArrayViewFromImage(img)).astype(np.uint8))
    imgMaskNaN.CopyInformation(img)

    img = ft.setValueMask(img, imgMaskNaN, value=value, outside=False)

    if displayInfo:
        _logger.info(ft.ImgAnalyse.imgInfo._displayImageInfo(img))

    return img


def resampleImg(img: SITKImage, spacing: Iterable, interpolation: Literal['linear', 'nearest', 'spline'] = "linear", splineOrder: Annotated[int, Field(strict=True, ge=1, le=5)] = 3, displayInfo: bool = False) -> SITKImage:
    """Resample image to other voxel spacing.

    The function resamples an image defined as an instance of a
    SimpleITK image object to different voxel spacing using
    a specified interpolation method. The assumption is that
    the 'low extent' is not changed, i.e. the coordinates of
    the corner of the first voxel are preserved. The size of
    the interpolated image is calculated to fit all the voxels' centers
    in the original image extent. The voxels of the resampled image
    falling outside the original image extent are filled with the minimum
    value of the input image. The function exploits the
    SimpleITK.Resample routine.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    spacing : array_like
        New spacing in each direction. The length should be the same as the `img`
        dimension or as the number of axes of the `img` with the size different than one.
    interpolation : {'linear', 'nearest', 'spline'}, optional
        Determine the interpolation method. With 'nearest', a position lying
        exactly halfway between two voxels takes the voxel with the higher index,
        the same on every platform. 'spline' is a B-spline interpolation passing
        through the voxel values, which can overshoot near sharp edges. (def. 'linear')
    splineOrder : int, optional
        Order of spline interpolation. Must be in the range 1-5. (def. 3)
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK Image
        An object of a SimpleITK image.

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image object.
    ValueError
        If `img` describes a single point, or if the shape of `spacing`
        does not match the dimension of `img` or the number of its
        axes of size different than one.
    """
    import SimpleITK as sitk
    import numpy as np
    import fredtools as ft

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    if ft._imgTypeChecker.isSITK_point(img):
        error = ValueError(f"The 'img' is an instance of SimpleITK image but describes a single point (size of 'img' is {img.GetSize()}). Interpolation cannot be performed on images describing a single point.")
        _logger.error(error)
        raise error

    # convert spacing to numpy
    spacing = np.array(spacing)

    # check if point dimension matches the img dim.
    if (spacing.size != img.GetDimension()) and spacing.size != len(ft.ImgAnalyse.imgAnalyse._getAxesNumberNotUnity(img)):
        error = ValueError(f"Shape of 'spacing' is {spacing} but must match the dimension of 'img' {img.GetDimension()} or number of nonunity axes {len(ft.ImgAnalyse.imgAnalyse._getAxesNumberNotUnity(img))}.")
        _logger.error(error)
        raise error
    if spacing.size == len(ft.ImgAnalyse.imgAnalyse._getAxesNumberNotUnity(img)):
        spacingCorr = np.array(img.GetSpacing())
        spacingCorr[np.array(ft.ImgAnalyse.imgAnalyse._getAxesNumberNotUnity(img))] = spacing
    else:
        spacingCorr = spacing

    # set interpolator
    interpolator = ft._helper.setSITKInterpolator(interpolation=interpolation, splineOrder=splineOrder)

    # correct spacing according to image direction
    spacingCorr = np.dot(ft.ImgAnalyse.imgAnalyse._getDirectionArray(img).T, spacingCorr)

    # calculate new size
    newSize = np.array(ft.getSize(img)) / np.abs(spacingCorr)
    # assure that the centers of the most external voxels are inside the original image extent
    newSize = [np.round(newSizeSingle) if np.mod(newSizeSingle, newSizeSingle.astype("int")) != 0.5 else np.floor(newSizeSingle) for newSizeSingle in newSize]

    # calculate new origin to preserve the same extent
    newOrigin = np.array(ft.getExtent(img))[:, 0] + np.array(spacingCorr) / 2

    # calculate the default pixel value as min value of the input image
    """comment: In principle, this value is assigned when using NearestNeighborExtrapolator=False, and a value is to be 
    interpolated outside the 'img' extent. Such a case should not happen because it is assured in the line above that
    the centers of the most external voxels to be interpolated are inside the original image extent. However, the value
    of defaultPixelValue is set to the img minimum value, to avoid the situation that the border voxels have strange values.
    In principle, when a CT image is rescaled, the defaultPixelValue will be -1000 (or -1024) and in case of dose interpolation, 
    the defaultPixelValue will be 0 or any other minimum value in the image."""
    valueOutside = ft.getStatistics(img).GetMinimum()

    # Execute interpolation
    imgRes = sitk.Resample(img,
                           size=[int(i) for i in newSize],  # type: ignore
                           transform=ft._helper.getHalfwayToHigherIndexTransform(img, interpolator),  # halfway positions take the higher index (nearest)
                           outputOrigin=[i for i in newOrigin],
                           outputSpacing=[i for i in np.abs(spacingCorr)],
                           outputDirection=img.GetDirection(),
                           defaultPixelValue=valueOutside,
                           interpolator=interpolator,
                           useNearestNeighborExtrapolator=False,
                           )

    if displayInfo:
        _logger.info(ft.ImgAnalyse.imgInfo._displayImageInfo(imgRes))

    return imgRes


def sumImg(imgs: Iterable[SITKImage], displayInfo: bool = False) -> SITKImage:
    """Sum list of images.

    The function sums an iterable (list, tuple, etc.) of images
    defined as instances of a SimpleITK image object. The frame
    of references of all images must be the same.

    Parameters
    ----------
    imgs : iterable
        An iterable (list, tuple, etc.) of SimpleITK image objects.
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK Image
        An object of a SimpleITK image.

    Raises
    ------
    TypeError
        If any element of `imgs` is not an instance of a SimpleITK image object.
    ValueError
        If the input iterable `imgs` is empty, or if not all images have
        the same frame of reference.
    """
    import fredtools as ft
    import SimpleITK as sitk

    # check if the input iterable is not empty
    if not any(imgs):
        error = ValueError("The input iterable 'imgs' is empty.")
        _logger.error(error)
        raise error
    imgs = list(imgs)

    # check if all images have the same FoR
    for img in imgs:
        ft._imgTypeChecker.isSITK(img, raiseError=True)
        if not ft.compareImgFoR(img, imgs[0]):
            error = ValueError(f"Not all images in the input iterable 'imgs' have the same frame of reference.")
            _logger.error(error)
            raise error

    # sum images
    img: SITKImage = imgs[0]
    for i in range(1, len(imgs)):
        img = sitk.Add(img, imgs[i])

    if displayInfo:
        _logger.info(ft.ImgAnalyse.imgInfo._displayImageInfo(img))

    return img


def maximumImg(imgs: Iterable[SITKImage], displayInfo: bool = False) -> SITKImage:
    """Maximum of list of images.

    The function computes the maximum of an iterable (list, tuple, etc.) of images
    defined as instances of a SimpleITK image object. The frame
    of references of all images must be the same.

    Parameters
    ----------
    imgs : iterable
        An iterable (list, tuple, etc.) of SimpleITK image objects.
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK Image
        An object of a SimpleITK image.

    Raises
    ------
    TypeError
        If any element of `imgs` is not an instance of a SimpleITK image object.
    ValueError
        If the input iterable `imgs` is empty, or if not all images have
        the same frame of reference.
    """
    import fredtools as ft
    import SimpleITK as sitk

    # check if the input iterable is not empty
    if not any(imgs):
        error = ValueError("The input iterable 'imgs' is empty.")
        _logger.error(error)
        raise error
    imgs = list(imgs)

    # check if all images have the same FoR
    for img in imgs:
        ft._imgTypeChecker.isSITK(img, raiseError=True)
        if not ft.compareImgFoR(img, imgs[0]):
            error = ValueError(f"Not all images in the input iterable 'imgs' have the same frame of reference.")
            _logger.error(error)
            raise error

    # compute the voxel-wise maximum
    img: SITKImage = imgs[0]
    for i in range(1, len(imgs)):
        img = sitk.Maximum(img, imgs[i])

    if displayInfo:
        _logger.info(ft.ImgAnalyse.imgInfo._displayImageInfo(img))

    return img


def minimumImg(imgs: Iterable[SITKImage], displayInfo: bool = False) -> SITKImage:
    """Minimum of list of images.

    The function computes the minimum of an iterable (list, tuple, etc.) of images
    defined as instances of a SimpleITK image object. The frame
    of references of all images must be the same.

    Parameters
    ----------
    imgs : iterable
        An iterable (list, tuple, etc.) of SimpleITK image objects.
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK Image
        An object of a SimpleITK image.

    Raises
    ------
    TypeError
        If any element of `imgs` is not an instance of a SimpleITK image object.
    ValueError
        If the input iterable `imgs` is empty, or if not all images have
        the same frame of reference.
    """
    import fredtools as ft
    import SimpleITK as sitk

    # check if the input iterable is not empty
    if not any(imgs):
        error = ValueError("The input iterable 'imgs' is empty.")
        _logger.error(error)
        raise error
    imgs = list(imgs)

    # check if all images have the same FoR
    for img in imgs:
        ft._imgTypeChecker.isSITK(img, raiseError=True)
        if not ft.compareImgFoR(img, imgs[0]):
            error = ValueError(f"Not all images in the input iterable 'imgs' have the same frame of reference.")
            _logger.error(error)
            raise error

    # compute the voxel-wise minimum
    img: SITKImage = imgs[0]
    for i in range(1, len(imgs)):
        img = sitk.Minimum(img, imgs[i])

    if displayInfo:
        _logger.info(ft.ImgAnalyse.imgInfo._displayImageInfo(img))

    return img


def meanImg(imgs: Iterable[SITKImage], displayInfo: bool = False) -> SITKImage:
    """Mean of list of images.

    The function computes the mean of an iterable (list, tuple, etc.) of images
    defined as instances of a SimpleITK image object. The frame
    of references of all images must be the same.

    Parameters
    ----------
    imgs : iterable
        An iterable (list, tuple, etc.) of SimpleITK image objects.
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK Image
        An object of a SimpleITK image.

    Raises
    ------
    TypeError
        If any element of `imgs` is not an instance of a SimpleITK image object.
    ValueError
        If the input iterable `imgs` is empty, or if not all images have
        the same frame of reference.
    """
    import fredtools as ft
    import SimpleITK as sitk

    # check if the input iterable is not empty
    if not any(imgs):
        error = ValueError("The input iterable 'imgs' is empty.")
        _logger.error(error)
        raise error
    imgs = list(imgs)

    # check if all images have the same FoR
    for img in imgs:
        ft._imgTypeChecker.isSITK(img, raiseError=True)
        if not ft.compareImgFoR(img, imgs[0]):
            error = ValueError(f"Not all images in the input iterable 'imgs' have the same frame of reference.")
            _logger.error(error)
            raise error

    # compute the voxel-wise mean
    img: SITKImage = imgs[0]
    for i in range(1, len(imgs)):
        img = sitk.Add(img, imgs[i])

    img = sitk.Cast(img, sitk.sitkFloat64) / len(imgs)

    if displayInfo:
        _logger.info(ft.ImgAnalyse.imgInfo._displayImageInfo(img))

    return img


def divideImg(imgNum: SITKImage, imgDen: SITKImage, displayInfo: bool = False) -> SITKImage:
    """Divide two images.

    The function divides two images defined as instances 
    of a SimpleITK image object. The frame of references of both images 
    must be the same. For a given voxel it returns:

        -  NaN value if any of the numerator or denominator voxel value is NaN
        -  0 value if the denominator voxel value is less than or equal to zero
        -  Quotient for all other cases

    Parameters
    ----------
    imgNum : SimpleITK Image
        An object of a SimpleITK image describing numerator.
    imgDen : SimpleITK Image
        An object of a SimpleITK image describing denominator.
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK Image
        An object of a SimpleITK image.

    Raises
    ------
    TypeError
        If `imgNum` or `imgDen` is not an instance of a SimpleITK image object.
    ValueError
        If the numerator and denominator images do not have the same
        frame of reference.
    """
    import fredtools as ft
    import numpy as np
    import SimpleITK as sitk

    ft._imgTypeChecker.isSITK(imgNum, raiseError=True)
    ft._imgTypeChecker.isSITK(imgDen, raiseError=True)

    # check if numerator and denominator images have the same FoR
    if not ft.compareImgFoR(imgNum, imgDen):
        error = ValueError(f"The numerator and denominator images must have the same frame of reference.")
        _logger.error(error)
        raise error

    arrNum = sitk.GetArrayViewFromImage(imgNum)
    arrDen = sitk.GetArrayViewFromImage(imgDen)

    arr = np.zeros(arrNum.shape)

    arr[arrDen > 0] = arrNum[arrDen > 0]/arrDen[arrDen > 0]
    arr[np.isnan(arrNum) | np.isnan(arrDen)] = np.nan

    imgDiv = sitk.GetImageFromArray(arr)
    imgDiv.CopyInformation(imgNum)

    if displayInfo:
        _logger.info(ft.ImgAnalyse.imgInfo._displayImageInfo(imgDiv))

    return imgDiv


def sumVectorImg(img: SITKImage, displayInfo: bool = False) -> SITKImage:
    """Sum vector image.

    The function sums all elements of a vector in a vector image
    defined as instances of a SimpleITK vector image object.
    The resulting image has the same frame of reference but
    is a scalar image.

    Parameters
    ----------
    img : SimpleITK Vector Image
        An object of a SimpleITK vector image.
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK Image
        Object of a SimpleITK image.

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK vector image object.
    """
    import fredtools as ft
    import SimpleITK as sitk

    ft._imgTypeChecker.isSITK_vector(img, raiseError=True)

    imgs: list[SITKImage] = []
    for componentIdx in range(img.GetNumberOfComponentsPerPixel()):
        imgs.append(sitk.VectorIndexSelectionCast(img, componentIdx))

    imgSum = ft.sumImg(imgs)

    if displayInfo:
        _logger.info(ft.ImgAnalyse.imgInfo._displayImageInfo(imgSum))

    return imgSum


def expandDimsImg(img: SITKImage, origin: Numeric = 0, spacing: Numeric = 1, displayInfo: bool = False) -> SITKImage:
    """Expand image dimension by one.

    The function expands the dimension of an image defined as an instance
    of a SimpleITK image object by appending a new dimension of a single-voxel
    size, with a given origin and spacing. For instance, a 2D image of size
    (xSize, ySize) is expanded to a 3D image of size (xSize, ySize, 1).
    The direction of the expanded image is set to identity in the new dimension.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    origin : scalar, optional
        Origin of the image in the new dimension. (def. 0)
    spacing : scalar, optional
        Spacing of the image in the new dimension. (def. 1)
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK Image
        Object of a SimpleITK image with the dimension expanded by one.

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image object.
    """
    import fredtools as ft
    import SimpleITK as sitk

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    joinSeries = sitk.JoinSeriesImageFilter()
    joinSeries.SetOrigin(float(origin))
    joinSeries.SetSpacing(float(spacing))
    imgExpanded = joinSeries.Execute([img])

    if displayInfo:
        _logger.info(ft.ImgAnalyse.imgInfo._displayImageInfo(imgExpanded))

    return imgExpanded


def _getFORTransformed(img: SITKImage, transform: SITKTransform) -> tuple:
    """Calculate image FOR after transformation.

    The function calculates a new Field of Reference (FOR) for an image defined
    as an instance of a SimpleITK image object. The purpose of this calculation is
    that transformed images can be 'cropped'. This function calculates new FOR based
    on the positions of the transformed image corners.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    transform : SimpleITK Transform
        An object of a SimpleITK transform.

    Returns
    -------
    size, origin, spacing, direction
        Calculated image size, origin, and spacing (the same as the original)
        and direction (identity).

    Notes
    -----
    The implementation was adapted from the idea presented in
    https://discourse.itk.org/t/dont-lose-data-with-rotation/3325/2
    """
    from itertools import product
    import numpy as np
    import fredtools as ft

    ft._imgTypeChecker.isSITK(img, raiseError=True)
    ft._imgTypeChecker.isSITK_transform(transform, raiseError=True)

    startPX = [0, 0, 0]
    endPX = [int(size) for size in np.array(img.GetSize()) - 1]
    cornersPX = list(product(*zip(startPX, endPX)))
    cornersRW = [img.TransformIndexToPhysicalPoint(cornerPX) for cornerPX in cornersPX]
    cornersRWTransformed = [transform.TransformPoint(cornerRW) for cornerRW in cornersRW]
    sizeRW = np.max(cornersRWTransformed, 0) - np.min(cornersRWTransformed, 0)
    originRW = np.min(cornersRWTransformed, 0)
    sizePX = [int(size) for size in np.ceil((sizeRW + 1) / img.GetSpacing())]
    spacingRW = img.GetSpacing()
    directionIdentity = np.identity(img.GetDimension()).flatten().tolist()

    return sizePX, originRW, spacingRW, directionIdentity


def getImgBEV(img: SITKImage, isocenterPosition: Annotated[Sequence[Numeric], 3], gantryAngle: Numeric, couchAngle: Numeric, defaultPixelValue: Numeric | Literal["auto"] = "auto", interpolation:  Literal["linear", "nearest", "spline"] = "linear", splineOrder: Annotated[int, Field(strict=True, ge=1, le=5)] = 3, displayInfo: bool = False) -> SITKImage:
    """Transform an image to Beam's Eye View (BEV).

    The function transforms a 3D image defined as a SimpleITK 3D image object to
    the Beam's Eye View (BEV) based on the given isocenter position,
    gantry angle and couch rotation, using a defined interpolation method.
    The BEV Field of Reference (FOR) means that the Z+ direction is along the field
    (along the beam of relative position [0,0]) and X/Y positions are consistent with
    the DICOM and FRED Monte Carlo definitions.

    Parameters
    ----------
    img : SimpleITK 3D Image
        Object of a SimpleITK 3D image.
    isocenterPosition : array_like, (3x1)
        Position of the isocenter with respect to the `img` FOR.
    gantryAngle : scalar
        Rotation of the gantry around the isocenter position in [deg].
    couchAngle : scalar
        Rotation of the couch around the isocenter position in [deg].
    defaultPixelValue : 'auto' or scalar, optional
        The value to fill the voxels with, outside the original `img`.
        If 'auto', then the value will be calculated automatically as the
        minimum value of the `img`. (def. 'auto')
    interpolation : {'linear', 'nearest', 'spline'}, optional
        Determine the interpolation method. With 'nearest', a position lying
        exactly halfway between two voxels takes the voxel with the higher index,
        the same on every platform. 'spline' is a B-spline interpolation passing
        through the voxel values, which can overshoot near sharp edges. (def. 'linear')
    splineOrder : int, optional
        Order of spline interpolation. Must be in the range 1-5. (def. 3)
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK 3D Image
        An object of a transformed SimpleITK 3D image.

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK 3D image object.
    ValueError
        If the dimension of `isocenterPosition` does not match the `img`
        dimension, or if `defaultPixelValue` is not a scalar or 'auto'.

    Notes
    -----
    The basic workflow follows:

        1. translate the image to the isocenter as to have the isocenter at zero position,
        2. rotate the couch around the isocenter,
        3. rotate the gantry around the isocenter,
        4. rotate and flip the image to get BEV.

    Note that the isocenter of the transformed image is at the zero point.

    Note that the isocenter defined in the delivery sequence of the FRED rtplan is
    a negative isocenter defined in the DICOM RN plan, the couch rotation defined
    in the delivery sequence of the FRED rtplan is a negative couch rotation defined
    in the DICOM RN plan, but the gantry rotation defined in the delivery sequence
    of the FRED rtplan is equal to the gantry rotation of the DICOM RN plan.
    """
    import numpy as np
    import SimpleITK as sitk
    import fredtools as ft

    ft._imgTypeChecker.isSITK3D(img, raiseError=True)

    # set interpolator
    interpolator = ft._helper.setSITKInterpolator(interpolation=interpolation, splineOrder=splineOrder)

    # check if isocenterPosition dimension matches the img dim.
    if len(isocenterPosition) != img.GetDimension():
        raise ValueError(f"Dimension of 'isocenterPosition' {isocenterPosition} does not match 'img' dimension {img.GetDimension()}.")

    # determine default pixel value
    if isinstance(defaultPixelValue, str) and defaultPixelValue.lower() == "auto":
        defaultPixelValue = ft.getStatistics(img).GetMinimum()
    elif not np.isscalar(defaultPixelValue):
        raise ValueError(f"The parameter 'defaultPixelValue' must be a scalar or 'auto'")

    # define translation to isocenter (to have isocenter at the zero position)
    translationTransformIsocenter = sitk.TranslationTransform(img.GetDimension())
    translationTransformIsocenter.SetOffset(isocenterPosition)

    # define gantry rotation around the zero position
    eulerTransformGantry = sitk.Euler3DTransform()
    eulerTransformGantry.SetRotation(angleX=0, angleY=0, angleZ=np.deg2rad(float(gantryAngle)))

    # define couch rotation around the zero position
    eulerTransformCouch = sitk.Euler3DTransform()
    eulerTransformCouch.SetRotation(angleX=0, angleY=np.deg2rad(float(couchAngle)), angleZ=0)

    # define rotation and flipping to get BEV (Z+ along the field) and to be consistent with FRED coordinate system of PB
    rotateBEVTransform = sitk.Euler3DTransform()
    rotateBEVTransform.SetRotation(angleX=np.deg2rad(-90), angleY=0, angleZ=0)
    flipXYTransform = sitk.ScaleTransform(img.GetDimension(), (1, -1, 1))
    compositTransformBEV = sitk.CompositeTransform(img.GetDimension())
    compositTransformBEV.AddTransform(rotateBEVTransform)
    compositTransformBEV.AddTransform(flipXYTransform)

    # define composite transform
    compositTransform = sitk.CompositeTransform(img.GetDimension())
    compositTransform.AddTransform(translationTransformIsocenter)
    compositTransform.AddTransform(eulerTransformCouch)
    compositTransform.AddTransform(eulerTransformGantry)
    compositTransform.AddTransform(compositTransformBEV)

    # calculate new FOR for a new, not cropped image
    size, origin, spacing, direction = _getFORTransformed(img, compositTransform.GetInverse())

    # transform with resampling
    imgBEV = sitk.Resample(img,
                           transform=ft._helper.getHalfwayToHigherIndexTransform(img, interpolator, compositTransform),  # halfway positions take the higher index (nearest)
                           size=size,
                           outputOrigin=origin,
                           outputSpacing=spacing,
                           interpolator=interpolator,
                           outputDirection=direction,
                           defaultPixelValue=defaultPixelValue
                           )

    # copy metadata if they exist
    imgBEV = ft._helper.copyImgMetaData(img, imgBEV)

    if displayInfo:
        logStr = ["Isocenter position [mm]: ", np.array(isocenterPosition),
                  "Gantry angle [deg]: {:.1f}".format(gantryAngle),
                  "Couch angle [deg]: {:.1f}".format(couchAngle)]
        _logger.info("\n\t".join(logStr) + "\n\t" + ft.ImgAnalyse.imgInfo._displayImageInfo(imgBEV))

    return imgBEV


def overwriteCTPhysicalProperties(img: SITKImage, RSfileName: PathLike, areaFraction: Annotated[float, Field(strict=True, ge=0, le=1)] = 0.5,
                                  relElecDensCalib: Annotated[ArrayLike, Literal["N", 2]] = [[-1024, -1000, -777.82, -495.34, -64.96, -34.39, -3.87, 51.92, 56.99, 226.05, 857.65, 1313, 8513, 12668, 25332],
                                                                                             [0, 0, 0.190, 0.489, 0.949, 0.976, 1, 1.043, 1.053, 1.117, 1.456, 1.696, 3.76, 6.58, 9.09]],
                                  HUrange: Annotated[Iterable[Numeric], 2] = [-2000, 50000], displayInfo: bool = False) -> SITKImage:
    """Overwrite HU values in a CT image based on structures' physical properties.

    The function searches in a structure RS dicom file for structures with
    the physical property defined, maps each structure to the CT image
    defined as an instance of a SimpleITK 3D image, and replaces the Hounsfield Units (HU)
    values for voxels inside the structure. Only the relative electron density physical
    property ('REL_ELEC_DENSITY') is implemented now, and it is converted to a HU value
    based on relative electron density to HU calibration, given as `relElecDensCalib`
    parameter, whereas the missing values are interpolated linearly and rounded to
    the nearest integer HU value.

    Parameters
    ----------
    img : SimpleITK 3D Image
        Object of a SimpleITK 3D image.
    RSfileName : string
        Path String to dicom file with structures (RS file).
    areaFraction : scalar, optional
        Fraction of pixel area occupancy to calculate binary mask. See `mapStructToImg` function for more information. (def. 0.5)
    relElecDensCalib : array_like, optional
        2xN iterable (e.g. 2xN numpy array or list of two equal size lists) describing
        the calibration between HU values and relative electron density. The first element (column)
        is describing the HU values and the second the relative electron density. The missing values
        are interpolated linearly and if the user would like to use a different interpolation
        like spline or polynomial, it is advised to provide it explicitly for each HU value.
        The structures with the relative electron density outside the calibration range will be skipped
        and a warning will be displayed. (def. [[-1024, -1000, -777.82, -495.34, -64.96, -34.39, -3.87, 51.92, 56.99, 226.05, 857.65, 1313, 8513, 12668, 25332]
        , [0, 0, 0.190, 0.489, 0.949, 0.976, 1, 1.043, 1.053, 1.117, 1.456, 1.696, 3.76, 6.58, 9.09]])
    HUrange : 2-element array_like, optional
        2-element iterable of HU range to overwrite the physical properties. Only the structures that
        the HU values, derived from the calibration, are within the range (including the boundaries)
        will be overwritten. No warning will be displayed. (def. [-2000, 50000])
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK 3D Image
        An object of a SimpleITK 3D image with overwritten HU values.

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK 3D image object, or
        if the RS file is not a proper dicom describing structures.
    ValueError
        If `HUrange` is not a 2-element iterable with the first element
        less than or equal to the second.

    See Also
    --------
        mapStructToImg : mapping a structure to an image to create a mask.
        setValueMask : setting values of the image inside/outside a mask.
    """
    from scipy.interpolate import interp1d
    import numpy as np
    import fredtools as ft
    import warnings
    import pydicom as dicom

    ft._imgTypeChecker.isSITK3D(img, raiseError=True)

    # check if the dicom is an RS file
    ft.ImgIO.dicom_io._isDicomRS(RSfileName, raiseError=True)

    # check HURange
    HUrange = list(HUrange)
    if not len(HUrange) == 2 or not HUrange[0] <= HUrange[1]:
        error = ValueError(f"The 'HUrange' parameter must be a 2-element iterable where the first element is less or equal to the second.")
        _logger.error(error)
        raise error
    # get structures' info
    structsInfo = ft.getRSInfo(RSfileName)
    structsInfo.dropna(inplace=True)

    # prepare calibration from Rel. Electron Density to HU
    relElecDensCalib = np.array(relElecDensCalib, dtype=float)
    relElecDensCalibInterp = interp1d(relElecDensCalib[1], relElecDensCalib[0], bounds_error=True)

    # check if all Rel. Electron Density are within the calibration
    if not structsInfo.ROIPhysicalPropertyValue.between(relElecDensCalibInterp.x.min(), relElecDensCalibInterp.x.max()).all():
        _logger.warning(f"Some of the structure physical property values are not within the calibration range [{relElecDensCalibInterp.x.min()}, {relElecDensCalibInterp.x.max()}]. They will be skipped.")
        structsInfo = structsInfo[structsInfo.ROIPhysicalPropertyValue.between(relElecDensCalibInterp.x.min(), relElecDensCalibInterp.x.max())]

    # check if all ROIPhysicalProperty are ["REL_ELEC_DENSITY"] (only REL_ELEC_DENSITY is supported for now).
    if not all(structsInfo.ROIPhysicalProperty.isin(["REL_ELEC_DENSITY"])):
        _logger.warning(f"Some of the structure physical property are not in the supported list ['REL_ELEC_DENSITY']. They will be skipped.")
        structsInfo = structsInfo.loc[structsInfo.ROIPhysicalProperty.isin(["REL_ELEC_DENSITY"])]

    # calculate HU from Rel. Electron Density
    structsInfo["ROIPhysicalHUValue"] = np.round(relElecDensCalibInterp(structsInfo.ROIPhysicalPropertyValue.to_list()))
    structsInfo = structsInfo.astype({"ROIPhysicalHUValue": "int"})

    # remove mapped structures outs,  HU range
    structsInfo = structsInfo[structsInfo.ROIPhysicalHUValue.between(float(HUrange[0]), float(HUrange[1]))]

    for _, structInfo in structsInfo.iterrows():
        # map structure to img
        roiStruct = ft.mapStructToImg(img, RSfileName=RSfileName, structName=structInfo.ROIName, binaryMask=True, areaFraction=areaFraction)

        # set HU values inside the structure
        img = ft.setValueMask(img, roiStruct, value=structInfo.ROIPhysicalHUValue, outside=False)

    if displayInfo:
        if len(structsInfo) > 0:
            logStr = [f"Overwritten HU values for {len(structsInfo)}", "structure" if len(structsInfo) <= 1 else "structures:"]
            for ID, structInfo in structsInfo.iterrows():
                logStr.append(f"Structure '{structInfo.ROIName}' (ID: {ID}) with HU={structInfo.ROIPhysicalHUValue} (Rel. Elec. Dens. {structInfo.ROIPhysicalPropertyValue})")
        else:
            logStr = [f"No structures found to overwrite HU values."]
        _logger.info("\n\t".join(logStr))

    return img


def setIdentityDirection(img: SITKImage, displayInfo: bool = False) -> SITKImage:
    """Set an identity direction for the image.

    The function sets an identity direction of an image defined as an instance of a
    SimpleITK image. Note that the input image is modified in place and returned.

    Parameters
    ----------
    img : SimpleITK Image
        An object of a SimpleITK image.
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK Image
        Object SimpleITK image with identity direction (the same object as the input `img`).

    Raises
    ------
    TypeError
        If `img` is not an instance of a SimpleITK image object.
    """
    import numpy as np
    import fredtools as ft

    ft._imgTypeChecker.isSITK(img, raiseError=True)

    img.SetDirection(np.identity(img.GetDimension()).flatten())

    if displayInfo:
        _logger.info(ft.ImgAnalyse.imgInfo._displayImageInfo(img))
    return img


def addMarginToMask(imgMask: SITKImage, marginLateral: Numeric, marginProximal: Numeric, marginDistal: Numeric, lateralKernelType: Literal['circular', 'box', 'cross'] = "circular", displayInfo: bool = False) -> SITKImage:
    """Add lateral, proximal and distal margins to mask.

    The function adds lateral, proximal and/or distal margins to a binary mask defined as an
    instance of a SimpleITK 3D image describing a binary mask. The lateral directions are defined
    in the X and Y axes, whereas the distal and proximal are along the Z axis. It is the user's
    responsibility to transform the image into the correct view. Usually the 'getImgBEV'
    routine can be used to get the beam's eye view.

    Parameters
    ----------
    imgMask : SimpleITK 3D Image
        An object of a SimpleITK 3D image describing a binary mask.
    marginLateral : scalar
        Lateral margin in the mask unit, usually in [mm]
    marginProximal : scalar
        Proximal margin in the mask unit, usually in [mm]
    marginDistal : scalar
        Distal margin in the mask unit, usually in [mm]
    lateralKernelType : {'circular', 'box', 'cross'}, optional
        Kernel type for the lateral dilatation. (def. 'circular')
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK 3D Image
        Object of a SimpleITK 3D image describing the dilated mask.

    Raises
    ------
    TypeError
        If `imgMask` is not an instance of a SimpleITK 3D image object
        describing a binary mask.
    ValueError
        If `lateralKernelType` cannot be recognised.

    See Also
    --------
        mapStructToImg : mapping a structure to an image to create a mask.
        getImgBEV : transform an image to Beam's Eye View (BEV).
    """
    import fredtools as ft
    import numpy as np
    import SimpleITK as sitk

    ft._imgTypeChecker.isSITK3D(imgMask, raiseError=True)
    ft._imgTypeChecker.isSITK_maskBinary(imgMask, raiseError=True)

    # set kernel type
    match lateralKernelType.lower():
        case "circular":
            lateralKernelTypeEnum = sitk.sitkBall
        case "box":
            lateralKernelTypeEnum = sitk.sitkBox
        case "cross":
            lateralKernelTypeEnum = sitk.sitkCross
        case _:
            error = ValueError(f"Lateral kernel type '{lateralKernelType}' cannot be recognised. Only 'circular', 'box' and 'cross' are supported.")
            _logger.error(error)
            raise error

    # get an interpolator suitable for mask interpolation
    interpolator = ft._helper.setSITKInterpolator(interpolation="linear")

    # get pixel spacing
    pixelSpacing = imgMask.GetSpacing()

    # calculate margins in pixel
    marginLateralXPixel = int(np.round(marginLateral / pixelSpacing[0]))
    marginLateralYPixel = int(np.round(marginLateral / pixelSpacing[1]))
    marginDistalPixel = int(np.round(marginDistal / pixelSpacing[2]))
    marginProximalPixel = int(np.round(marginProximal / pixelSpacing[2]))

    # pad image with 0 values in proximal and distal directions
    imgMask = sitk.ConstantPad(imgMask, [0, 0, marginDistalPixel], [0, 0, marginProximalPixel], 0)

    # get lateral margin
    if marginLateral > 0:
        imgExtLateral = sitk.BinaryDilate(imgMask, kernelRadius=[marginLateralXPixel, marginLateralYPixel, 0], kernelType=lateralKernelTypeEnum)
    else:
        imgExtLateral = imgMask

    # get distal margin
    imgExtProximalDistal = sitk.BinaryDilate(imgExtLateral, kernelRadius=[0, 0, marginDistalPixel], kernelType=sitk.sitkBox)
    translationTransform = sitk.TranslationTransform(imgExtProximalDistal.GetDimension(), [0, 0, -marginDistal])
    imgExtDistal = sitk.Resample(imgExtProximalDistal, transform=translationTransform, interpolator=interpolator)
    imgExtDistal = sitk.BinaryFillhole(imgExtDistal)
    imgExtDistal = sitk.And(imgExtProximalDistal, imgExtDistal)

    # get proximal margin
    imgExtProximalDistal = sitk.BinaryDilate(imgExtLateral, kernelRadius=[0, 0, marginProximalPixel], kernelType=sitk.sitkBox)
    translationTransform = sitk.TranslationTransform(imgExtProximalDistal.GetDimension(), [0, 0, marginProximal])
    imgExtProximal = sitk.Resample(imgExtProximalDistal, transform=translationTransform, interpolator=interpolator)
    imgExtProximal = sitk.BinaryFillhole(imgExtProximal)
    imgExtProximal = sitk.And(imgExtProximalDistal, imgExtProximal)

    # merge all margins to a single structure mask
    imgExtProximalDistal = sitk.Or(imgExtDistal, imgExtProximal)
    imgExt = sitk.Or(imgExtLateral, imgExtProximalDistal)

    # crop image in proximal and distal directions to the original size
    imgExt = sitk.Crop(imgExt, [0, 0, marginDistalPixel], [0, 0, marginProximalPixel])

    # copy and modify information about the mask
    ft._helper.copyImgMetaData(imgMask, imgExt)
    if "ROIName" in imgExt.GetMetaDataKeys():
        imgExt.SetMetaData("ROIName", imgExt.GetMetaData("ROIName") + " Margin")

    if displayInfo:
        logStr = [f"# Added lateral (X/Y) margins: {marginLateral} mm of {lateralKernelType.lower()} type",
                  f"# Added distal (+Z) margin: {marginDistal} mm",
                  f"# Added proximal (-Z) margin: {marginProximal} mm"]
        _logger.info("\n\t".join(logStr) + "\n\t" + ft.ImgAnalyse.imgInfo._displayImageInfo(imgExt))

    return imgExt


def addGaussMarginToMask(imgMask: SITKImage, gaussSigma: Numeric = 6, fractionAtEdge: Numeric = 0.9, edgeDist: Numeric = 4, displayInfo: bool = False) -> SITKImage:
    """Add Gaussian margin to mask.

    The function adds a Gaussian margin to a binary mask defined as an instance of a SimpleITK 
    image describing a binary mask. The Gaussian shape is defined by the sigma value, `gaussSigma,` and 
    the distance from the mask, `edgeDist`, at which the Gaussian slope should reach the fraction 
    `fractionAtEdge`. See the FREDtools web page for a more descriptive image. 

    Parameters
    ----------
    imgMask : SimpleITK Image
        An object of a SimpleITK 3D image describing a binary mask.
    gaussSigma : scalar, optional
        Sigma of the Gaussian shape, usually in [mm]. (def. 6)
    fractionAtEdge : scalar, optional
        Fraction of the Gaussian slope. (def. 0.9)
    edgeDist : scalar, optional
        Distance from the mask edge, at which the Gaussian slope should reach the given fraction, usually in [mm]. (def. 4)
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK Image
        Object of a SimpleITK image describing the mask with a Gaussian margin.

    Raises
    ------
    TypeError
        If `imgMask` is not an instance of a SimpleITK image object
        describing a binary mask, or if the resulting image is not
        a proper floating mask.

    See Also
    --------
        addExpMarginToMask : add exponential margin to mask.

    Notes
    -----
    The distance from the binary mask is calculated with the `SimpleITK.SignedDanielssonDistanceMap <https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1SignedDanielssonDistanceMapImageFilter.html>`_ 
    routine, which calculates the distance from the nearest mask voxel center and not from the voxel edge.         
    """
    import fredtools as ft
    import numpy as np
    import SimpleITK as sitk

    ft._imgTypeChecker.isSITK_maskBinary(imgMask, raiseError=True)

    # calculate constant value distance from ROI
    marginConstantEdgeDist = edgeDist-np.sqrt(np.abs(2*gaussSigma**2*np.log(fractionAtEdge)))

    # calculate distance from ROI
    imgMaskDist = sitk.SignedDanielssonDistanceMap(imgMask, useImageSpacing=True)

    # add constant margin
    imgMaskConstMargin = sitk.BinaryThreshold(imgMaskDist, lowerThreshold=ft.getStatistics(imgMaskDist).GetMinimum(), upperThreshold=marginConstantEdgeDist)

    # add gaussian margin
    imgMaskConstMarginGauss = sitk.Exp(-(imgMaskDist-marginConstantEdgeDist)**2/(2*gaussSigma**2))
    imgMaskConstMarginGauss = sitk.Mask(imgMaskConstMarginGauss, imgMaskConstMargin, maskingValue=1, outsideValue=1)

    # validate floating Mask
    ft._imgTypeChecker.isSITK_maskFloating(imgMaskConstMarginGauss, raiseError=True)

    if displayInfo:
        _logger.info(ft.ImgAnalyse.imgInfo._displayImageInfo(imgMaskConstMarginGauss))

    return imgMaskConstMarginGauss


def addExpMarginToMask(imgMask: SITKImage, exponent: Numeric = 0.25, edgeDist: Numeric = 4, displayInfo: bool = False) -> SITKImage:
    r"""Add exponential margin to mask.

    The function adds an exponential fall-off margin to a binary mask defined as an instance of a SimpleITK 
    image describing a binary mask. The exponential fall-off shape is defined by the `exponent` parameter and 
    the distance from the mask, `edgeDist`, at which the exponent starts. The exponent is described with the equation:

    :math:`e^{-exponent \cdot ( distance - edgeDist )}` 


    See the FREDtools web page for a more descriptive image. 

    Parameters
    ----------
    imgMask : SimpleITK Image
        An object of a SimpleITK image describing a binary mask.
    exponent : scalar, optional
        Exponent value, usually in [1/mm]. (def. 0.25)
    edgeDist : scalar, optional
        Distance from the mask edge, at which the exponential fall-off starts, usually in [mm]. (def. 4)
    displayInfo : bool, optional
        Displays a summary of the function results. (def. False)

    Returns
    -------
    SimpleITK Image
        Object of a SimpleITK image describing the mask with an exponential margin.

    Raises
    ------
    TypeError
        If `imgMask` is not an instance of a SimpleITK image object
        describing a binary mask, or if the resulting image is not
        a proper floating mask.

    See Also
    --------
        addGaussMarginToMask : add Gaussian margin to mask.

    Notes
    -----
    The distance from the binary mask is calculated with the `SimpleITK.SignedDanielssonDistanceMap <https://simpleitk.org/doxygen/latest/html/classitk_1_1simple_1_1SignedDanielssonDistanceMapImageFilter.html>`_ 
    routine, which calculates the distance from the nearest mask voxel center and not from the voxel edge. 
    """
    import fredtools as ft
    import numpy as np
    import SimpleITK as sitk

    ft._imgTypeChecker.isSITK_maskBinary(imgMask, raiseError=True)

    # calculate distance from ROI
    imgMaskDist = sitk.SignedDanielssonDistanceMap(imgMask, useImageSpacing=True)

    # add constant margin
    imgMaskConstMargin = sitk.BinaryThreshold(imgMaskDist, lowerThreshold=ft.getStatistics(imgMaskDist).GetMinimum(), upperThreshold=float(edgeDist))

    # add exponential margin
    imgMaskConstMarginExp = sitk.ExpNegative(exponent*(imgMaskDist-edgeDist))
    imgMaskConstMarginExp = sitk.Mask(imgMaskConstMarginExp, imgMaskConstMargin, maskingValue=1, outsideValue=1)

    # validate floating Mask
    ft._imgTypeChecker.isSITK_maskFloating(imgMaskConstMarginExp, raiseError=True)

    if displayInfo:
        _logger.info(ft.ImgAnalyse.imgInfo._displayImageInfo(imgMaskConstMarginExp))

    return imgMaskConstMarginExp
