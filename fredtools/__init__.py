# -*- coding: utf-8 -*-
"""
FREDtools
==========

FREDtools is a library of packages collecting modules with functions for the FRED Monte Carlo simulation
tool. It provides tools for image analysis, manipulation, Monte Carlo simulations, and more.    

It is designed to work with images, particularly in the context of medical physics and radiation therapy.
"""

from ._logger import configureLogging, getLogger


from . import _typing
from . import _helper
from . import _logger

from . import ImgAnalyse
from .ImgAnalyse import _imgTypeChecker
from .ImgAnalyse.dvhAnalyse import (getDVHMask, getDVHStruct)
from .ImgAnalyse.imgAnalyse import (getExtent, getSize, getImageCenter, getMassCenter, getMaxPosition, getMinPosition, getVoxelCenters, getVoxelEdges, getVoxelPhysicalPoints, getVoxelCentersGrid, getExtMpl, pos, arr, vec, isPointInside, getStatistics, getIntegral, getStructVolume, compareImg, compareImgFoR, compareImgFoROverlap)
from .ImgAnalyse.imgDisplay import (showSlice, showSlices)
from .ImgAnalyse.imgInfo import (displayImageInfo)
from .ImgAnalyse.imgTransformCoordinates import (transformIndexToPhysicalPoint, transformContinuousIndexToPhysicalPoint, transformPhysicalPointToIndex, transformPhysicalPointToContinuousIndex)
from .ImgAnalyse.spotAnalyse import (fitSpotProfile, fitSpotImg, findSpots, fitSigmaSquaredModel)


from . import ImgIO
from .ImgIO.dicom_io import (getDicomTypeName, sortDicoms, getRNMachineName, getRNIsocenter, getRNSpots, getRNFields, getRNInfo, getRSInfo, checkDicomsUID, getExternalName, getCT, getPET, getRD, getRDFileNameForFieldNumber, anonymizeDicoms)
from .ImgIO.imgConverter import (SITK2ITK, ITK2SITK, img2vec)
from .ImgIO.inm_io import (getInmFREDBaseImg, getInmFREDSparse, getInmFREDInfo)
from .ImgIO.mhd_io import (writeMHD, readMHD, convertMHDtoSingleFile, convertMHDtoDoubleFiles)
from .ImgIO.nrrd_io import (writeNRRD, readNRRD)
from .ImgIO.OmniPro_io import (readOPG, readOPD)
from .ImgIO.tiff_io import (readTIFF)


from . import ImgManipulate
from .ImgManipulate.imgGetSubimg import (getSlice, getProfile, getPoint, getInteg, getCumSum, getProfilePoints)
from .ImgManipulate.imgManipulate import (mapStructToImg, floatingToBinaryMask, cropImgToMask, setValueMask, setNaNImg, resampleImg, sumImg, divideImg, sumVectorImg, expandDimsImg, getImgBEV, overwriteCTPhysicalProperties, setIdentityDirection, addMarginToMask, addGaussMarginToMask, addExpMarginToMask, maximumImg, minimumImg, meanImg)
from .ImgManipulate.imgCreate import (createEllipseMask, createConeMask, createCylinderMask, createBoxMask, createImg, createImgFromFunction)
from .ImgManipulate.inmManipulate import (inmSumVec, inmSumImg)

from . import Miscellaneous
from .Miscellaneous.landauVavilovGauss import (pdfLandau, pdfLandauGauss, fitLandau, fitLandauGauss, pdfVavilov, fitVavilov)
from .Miscellaneous.fit import (fit, fitParam, fitResult)
from .Miscellaneous.fitModels import (modelGauss1D, modelGauss2D, modelPolynomial, guessGauss1D, guessGauss2D, guessPolynomial)
from .Miscellaneous.miscellaneous import (mergePDF, getHistogram, sigma2fwhm, fwhm2sigma, wrapAngle, roundToMultiple, getLineFromFile, getCPUNo, re_number)
from .Miscellaneous.dicom_uid import (getSOPInstanceUID, getFrameOfReferenceUID, getRNReferencedStructureSetUID, getRSReferencedImageUIDs, getRDReferencedPlanUID,
                                      checkUID_RNtoRS, checkUID_RStoCT, checkUID_RNtoRD, getDicomsInfo, sortDicomsFromInfo, matchDicomsByUID)


from . import MonteCarlo
from .MonteCarlo.beamModel import (readBeamModel, writeBeamModel, interpolateBeamModel, calcRaysVectors, beamModel)
from .MonteCarlo.fredMC import (setFieldsFolderStruct, readFREDStat, getFREDVersions, checkFREDVersion, getFREDVersion, runFRED)
from .MonteCarlo.gateMC import (readGATE_HITSActor, readGATE_PSActor, readGATEStat)

from . import BraggPeak
from .BraggPeak.braggPeakAnalyse import (braggPeak)

from . import GammaIndex
from .GammaIndex.gammaIndex import (calcGammaIndex, getGIstat, getGIcmap)

from . import ProtonOptimisation

from ._version import _version, __version__

# configure logging if no root logger configured
configureLogging(_logger.logging.INFO, force=False)

# log FREDtools version in DEBUG mode
getLogger(__name__).debug(f"Loaded FREDtools version {__version__}")


# global parameters
CPUNO: _typing.Literal["auto"] | _typing.NonNegativeInt = "auto"
'''CPU number to use for multiprocessing. If set to "auto", the number of CPUs will be determined automatically.'''
