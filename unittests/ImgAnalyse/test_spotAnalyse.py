import unittest
import numpy as np
import SimpleITK as sitk
import fredtools as ft


def _createSpotImg(amplitude=10.0, center=(2.0, -3.0), sigma=(3.0, 5.0), rotation=0.0, noise=0.0):
    """Create a 2D image (101x81 voxels of 0.5 mm) of a rotated anisotropic Gaussian spot, optionally with Gaussian noise."""
    img = ft.createImg([101, 81], spacing=[0.5, 0.5], origin=[-25.0, -20.0], dtype="float64")
    arrNoise = np.random.default_rng(0).normal(0, noise, img.GetSize()).T if noise else 0.0
    return ft.createImgFromFunction(img, lambda x, y: ft.modelGauss2D(x, y, amplitude, center[0], center[1], sigma[0], sigma[1], rotation) + arrNoise)


def _createSpotsImg(spots):
    """Create a 2D image (200x160 voxels of 0.5 mm) with isotropic Gaussian spots given as a list of (x, y, amplitude, sigma)."""
    imgSpots = ft.createImg([200, 160], spacing=[0.5, 0.5], origin=[-50.0, -40.0], dtype="float64")
    for x, y, amplitude, sigma in spots:
        imgSpots += sitk.GaussianSource(sitk.sitkFloat64, imgSpots.GetSize(), sigma=[sigma, sigma], mean=[x, y], scale=amplitude, origin=imgSpots.GetOrigin(), spacing=imgSpots.GetSpacing())
    return imgSpots


def _labelSizes(imgLabel):
    """Get a dictionary with the number of voxels of each label of a label image."""
    arrLabel = ft.arr(imgLabel)
    return {int(label): int((arrLabel == label).sum()) for label in np.unique(arrLabel[arrLabel > 0])}


class test_findSpots(unittest.TestCase):

    def setUp(self):
        self.spots = [(-20.0, -10.0, 10.0, 3.0), (20.0, 15.0, 8.0, 5.0), (0.0, -25.0, 6.0, 2.0)]
        self.imgSpots = _createSpotsImg(self.spots)
        self.imgSingleSpot = _createSpotsImg([(0.0, 0.0, 5.0, 4.0)])
        self.imgOverlappingSpots = _createSpotsImg([(0.0, 0.0, 5.0, 4.0), (6.0, 0.0, 5.0, 4.0)])
        self.imgOmniPro = ft.readOPG("unittests/testData/OmniPro/image.opg")[:, :, 0]

    def _getLabelAtPoint(self, imgLabel, point):
        return imgLabel[imgLabel.TransformPhysicalPointToIndex([float(coordinate) for coordinate in point])]

    def test_findSpots(self):
        imgLabel = ft.findSpots(self.imgSpots, displayInfo=True)
        self.assertEqual(imgLabel.GetPixelIDTypeAsString(), "8-bit unsigned integer")
        self.assertTrue(ft.compareImgFoR(self.imgSpots, imgLabel))
        self.assertEqual(sorted(_labelSizes(imgLabel).keys()), [1, 2, 3])

    def test_findSpots_sorted_by_size(self):
        imgLabel = ft.findSpots(self.imgSpots)
        labelSizes = _labelSizes(imgLabel)
        self.assertGreater(labelSizes[1], labelSizes[2])
        self.assertGreater(labelSizes[2], labelSizes[3])
        self.assertEqual(self._getLabelAtPoint(imgLabel, (20.0, 15.0)), 1)
        self.assertEqual(self._getLabelAtPoint(imgLabel, (-20.0, -10.0)), 2)
        self.assertEqual(self._getLabelAtPoint(imgLabel, (0.0, -25.0)), 3)

    def test_findSpots_bounding_box(self):
        arrLabel = ft.arr(ft.findSpots(self.imgSpots))
        for label, size in _labelSizes(ft.findSpots(self.imgSpots)).items():
            with self.subTest(label=label):
                labelIdx = np.argwhere(arrLabel == label)
                boundingBoxArea = np.prod(labelIdx.max(axis=0) - labelIdx.min(axis=0) + 1)
                self.assertEqual(size, boundingBoxArea)

    def test_findSpots_bounding_box_symmetric(self):
        # the region of the spot reaches 17 voxels from its center along the axes, and the margin of 3 mm adds 6 voxels
        for margin, halfSize in [(0, 17), (3, 23)]:
            with self.subTest(margin=margin):
                imgLabel = ft.findSpots(self.imgSingleSpot, DCO=0.1, margin=margin)
                labelIdx = np.argwhere(sitk.GetArrayFromImage(imgLabel).T == 1)
                centerIdx = np.array(imgLabel.TransformPhysicalPointToIndex([0.0, 0.0]))
                np.testing.assert_array_equal(centerIdx - labelIdx.min(axis=0), labelIdx.max(axis=0) - centerIdx)
                np.testing.assert_array_equal((labelIdx.max(axis=0) - labelIdx.min(axis=0) + 1) % 2, [1, 1])
                np.testing.assert_array_equal(centerIdx - labelIdx.min(axis=0), [halfSize, halfSize])

    def test_findSpots_covers_spot_region(self):
        arrLabel = ft.arr(ft.findSpots(self.imgSpots, DCO=0.1))
        arrSpots = ft.arr(self.imgSpots)
        self.assertTrue(np.all(arrLabel[arrSpots >= 0.1 * arrSpots.max()] > 0))

    def test_findSpots_margin(self):
        labelSizesDefault = _labelSizes(ft.findSpots(self.imgSpots, margin=3))
        labelSizesZero = _labelSizes(ft.findSpots(self.imgSpots, margin=0))
        labelSizesSmall = _labelSizes(ft.findSpots(self.imgSpots, margin=0.1))
        labelSizesLarge = _labelSizes(ft.findSpots(self.imgSpots, margin=6))
        labelSizesIterable = _labelSizes(ft.findSpots(self.imgSpots, margin=[6, 1]))
        labelSizesArray = _labelSizes(ft.findSpots(self.imgSpots, margin=np.array([6, 1])))
        for label in [1, 2, 3]:
            with self.subTest(label=label):
                self.assertEqual(labelSizesZero[label], labelSizesSmall[label])
                self.assertLess(labelSizesSmall[label], labelSizesDefault[label])
                self.assertLess(labelSizesDefault[label], labelSizesLarge[label])
                self.assertLess(labelSizesIterable[label], labelSizesLarge[label])
                self.assertEqual(labelSizesIterable[label], labelSizesArray[label])

    def test_findSpots_DCO(self):
        # the spots have the maxima of 10, 8 and 6, and a spot is found when at least 20 of its voxels are not below DCO*10:
        # the third spot has 21 such voxels for DCO=0.5, and the first spot has 21 for DCO=0.9 and 9 for DCO=0.95
        for DCO, spotsFound in [(0.1, [True, True, True]), (0.5, [True, True, True]), (0.7, [True, True, False]), (0.9, [True, False, False]), (0.95, [False, False, False])]:
            with self.subTest(DCO=DCO):
                imgLabel = ft.findSpots(self.imgSpots, DCO=DCO)
                self.assertEqual(len(_labelSizes(imgLabel)), sum(spotsFound))
                self.assertEqual([self._getLabelAtPoint(imgLabel, spot[:2]) > 0 for spot in self.spots], spotsFound)

    def test_findSpots_small_spot(self):
        imgSmallSpot = _createSpotsImg([(0.0, 0.0, 10.0, 0.75)])
        imgLabel = ft.findSpots(imgSmallSpot)
        self.assertEqual(list(_labelSizes(imgLabel).keys()), [1])
        self.assertEqual(self._getLabelAtPoint(imgLabel, (0.0, 0.0)), 1)

    def test_findSpots_minimum_size(self):
        imgRegion = ft.createImg([50, 40], spacing=[0.5, 0.5], origin=[0.0, 0.0])
        imgRegion[10:15, 10:14] = 1.0
        self.assertEqual(list(_labelSizes(ft.findSpots(imgRegion, margin=5)).keys()), [1])
        imgRegion[10, 10] = 0.0
        self.assertEqual(_labelSizes(ft.findSpots(imgRegion, margin=5)), {})

    def test_findSpots_hot_voxel(self):
        imgHotVoxel = ft.createImg([200, 160], spacing=[0.5, 0.5], origin=[-50.0, -40.0])
        imgHotVoxel[160, 110] = 10.0
        self.assertEqual(_labelSizes(ft.findSpots(imgHotVoxel, margin=15)), {})
        imgSpotHotVoxel = _createSpotsImg([(-20.0, -10.0, 10.0, 3.0)])
        imgSpotHotVoxel[160, 110] = 10.0
        imgLabel = ft.findSpots(imgSpotHotVoxel, margin=15)
        self.assertEqual(list(_labelSizes(imgLabel).keys()), [1])
        self.assertEqual(self._getLabelAtPoint(imgLabel, (-20.0, -10.0)), 1)
        self.assertEqual(self._getLabelAtPoint(imgLabel, (30.0, 15.0)), 0)

    def test_findSpots_maximum_of_image(self):
        imgSpotHotVoxel = _createSpotsImg([(-20.0, -10.0, 10.0, 3.0)])
        imgSpotHotVoxel[160, 110] = 1000.0
        self.assertEqual(_labelSizes(ft.findSpots(imgSpotHotVoxel)), {})
        imgLabel = ft.findSpots(sitk.Median(imgSpotHotVoxel, [2, 2]))
        self.assertTrue(ft.compareImgFoR(imgSpotHotVoxel, imgLabel))
        self.assertEqual(list(_labelSizes(imgLabel).keys()), [1])
        self.assertEqual(self._getLabelAtPoint(imgLabel, (-20.0, -10.0)), 1)
        self.assertEqual(self._getLabelAtPoint(imgLabel, (30.0, 15.0)), 0)

    def test_findSpots_integer_image(self):
        for pixelType, maxValue in [(sitk.sitkUInt8, 255), (sitk.sitkUInt16, 65535), (sitk.sitkInt16, 32767)]:
            with self.subTest(pixelType=sitk.GetPixelIDValueAsString(pixelType)):
                imgInteger = sitk.Image([200, 160], pixelType)
                imgInteger[40:60, 30:50] = maxValue
                self.assertEqual(_labelSizes(ft.findSpots(imgInteger, margin=0)), {1: 20 * 20})

    def test_findSpots_holes(self):
        # a disc, and a ring with a small disc in its hole: the ring has fewer voxels than the disc, and more when its hole is filled
        img = ft.createImg([200, 160], spacing=[0.5, 0.5], origin=[-50.0, -40.0])
        X, Y = np.meshgrid(*ft.getVoxelCenters(img), indexing="ij")
        radiusDisc = np.hypot(X + 30.0, Y + 25.0)
        radiusRing = np.hypot(X, Y - 15.0)
        arrRegions = (radiusDisc <= 13.0) | ((radiusRing >= 10.0) & (radiusRing <= 15.0)) | (radiusRing <= 4.0)
        imgRegions = sitk.GetImageFromArray(arrRegions.T.astype(float))
        imgRegions.CopyInformation(img)
        imgLabel = ft.findSpots(imgRegions, margin=1)
        self.assertEqual(list(_labelSizes(imgLabel).keys()), [1, 2])
        self.assertEqual(self._getLabelAtPoint(imgLabel, (0.0, 15.0)), 1)
        self.assertEqual(self._getLabelAtPoint(imgLabel, (-30.0, -25.0)), 2)

    def test_findSpots_holes_corner_connected(self):
        # a ring of voxels that touch each other only by the corners, with a region of 5x5 voxels in its hole
        idxX, idxY = np.indices([200, 160])
        arrRegions = (np.abs(idxX - 100) + np.abs(idxY - 80) == 12) | ((np.abs(idxX - 100) <= 2) & (np.abs(idxY - 80) <= 2))
        imgRegions = sitk.GetImageFromArray(arrRegions.T.astype(float))
        self.assertEqual(_labelSizes(ft.findSpots(imgRegions, margin=0)), {1: 25 * 25})

    def test_findSpots_single_spot(self):
        imgLabel = ft.findSpots(self.imgSingleSpot)
        self.assertEqual(list(_labelSizes(imgLabel).keys()), [1])
        self.assertEqual(self._getLabelAtPoint(imgLabel, (0.0, 0.0)), 1)

    def test_findSpots_overlapping_spots(self):
        imgLabel = ft.findSpots(self.imgOverlappingSpots)
        self.assertEqual(list(_labelSizes(imgLabel).keys()), [1])
        self.assertEqual(self._getLabelAtPoint(imgLabel, (0.0, 0.0)), 1)
        self.assertEqual(self._getLabelAtPoint(imgLabel, (6.0, 0.0)), 1)

    def test_findSpots_zero_image(self):
        imgZeros = ft.createImg([50, 40], spacing=[0.5, 0.5], origin=[0.0, 0.0])
        with self.assertLogs(ft.ImgAnalyse.spotAnalyse._logger, level="WARNING"):
            imgLabel = ft.findSpots(imgZeros, displayInfo=True)
        self.assertEqual(imgLabel.GetPixelIDTypeAsString(), "8-bit unsigned integer")
        self.assertTrue(ft.compareImgFoR(imgZeros, imgLabel))
        self.assertEqual(_labelSizes(imgLabel), {})

    def test_findSpots_negative_image(self):
        imgNegative = ft.createImg([50, 40], spacing=[0.5, 0.5], origin=[0.0, 0.0]) - 5.0
        with self.assertLogs(ft.ImgAnalyse.spotAnalyse._logger, level="WARNING"):
            imgLabel = ft.findSpots(imgNegative)
        self.assertTrue(ft.compareImgFoR(imgNegative, imgLabel))
        self.assertEqual(_labelSizes(imgLabel), {})

    def test_findSpots_OmniPro(self):
        imgLabel = ft.findSpots(self.imgOmniPro, DCO=0.5, margin=8, displayInfo=True)
        self.assertEqual(list(_labelSizes(imgLabel).keys()), [1])
        self.assertEqual(self._getLabelAtPoint(imgLabel, ft.getMaxPosition(self.imgOmniPro)), 1)

    def test_findSpots_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.findSpots(ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0]))
        with self.assertRaises(TypeError):
            ft.findSpots(ft.arr(self.imgSpots))  # type: ignore

    def test_findSpots_invalid_DCO(self):
        for DCO in [0, 1, -0.1, 1.5, "0.1"]:
            with self.subTest(DCO=DCO):
                with self.assertRaises(ValueError):
                    ft.findSpots(self.imgSpots, DCO=DCO)  # type: ignore

    def test_findSpots_invalid_margin(self):
        for margin in [None, "abc", ["3", "1"], [1, 2, 3], [3]]:
            with self.subTest(margin=margin):
                with self.assertRaises(TypeError):
                    ft.findSpots(self.imgSpots, margin=margin)  # type: ignore
        for margin in [-3, [3, -1]]:
            with self.subTest(margin=margin):
                with self.assertRaises(ValueError):
                    ft.findSpots(self.imgSpots, margin=margin)


class test_fitSpotProfile(unittest.TestCase):

    def setUp(self):
        self.amplitude = 7.0
        self.center = 1.5
        self.sigma = 2.5
        self.pos = np.linspace(-20.0, 20.0, 81)
        self.vec = self.amplitude * np.exp(-(self.pos - self.center)**2 / (2 * self.sigma**2))
        self.vecCentered = self.amplitude * np.exp(-self.pos**2 / (2 * self.sigma**2))

    def _assertProfileFit(self, result, amplitude, center, sigma, places=6):
        self.assertTrue(result.success)
        self.assertAlmostEqual(result.bestValues["amplitude"], amplitude, places=places)
        self.assertAlmostEqual(result.bestValues["center"], center, places=places)
        self.assertAlmostEqual(result.bestValues["sigma"], sigma, places=places)

    def test_fitSpotProfile(self):
        result = ft.fitSpotProfile(self.pos, self.vec)
        self.assertIsInstance(result, ft.fitResult)
        self.assertIs(result.func, ft.modelGauss1D)
        self.assertEqual(list(result.bestValues.keys()), ["amplitude", "center", "sigma", "offset"])
        self._assertProfileFit(result, self.amplitude, self.center, self.sigma)
        self.assertTrue(np.allclose(result.bestFit, self.vec, atol=1E-6))
        # the model has no background
        self.assertFalse(result.params["offset"].vary)
        self.assertEqual(result.bestValues["offset"], 0)
        self.assertEqual(result.varNames, ("amplitude", "center", "sigma"))
        # the amplitude is limited to non-negative values and the sigma to positive values
        self.assertEqual(result.params["amplitude"].min, 0)
        self.assertGreater(result.params["sigma"].min, 0)

    def test_fitSpotProfile_lists(self):
        result = ft.fitSpotProfile(list(self.pos), list(self.vec))
        self._assertProfileFit(result, self.amplitude, self.center, self.sigma)

    def test_fitSpotProfile_cutLevel(self):
        """Only the points with the values not below the cut level are used in the fit and the true parameters are recovered."""
        for cutLevel in [0.1, 0.3, 0.5, 0.8]:
            with self.subTest(cutLevel=cutLevel):
                result = ft.fitSpotProfile(self.pos, self.vec, cutLevel=cutLevel)
                used = self.vec >= cutLevel * self.vec.max()
                self.assertEqual(result.nData, int(used.sum()))
                self.assertLess(result.nData, self.vec.size)
                self.assertTrue(np.array_equal(result.usedMask, used))
                self._assertProfileFit(result, self.amplitude, self.center, self.sigma)
                # the result describes all the points of the profile
                self.assertTrue(np.array_equal(result.data, self.vec))
                self.assertTrue(np.array_equal(result.pos, self.pos))
                self.assertTrue(np.allclose(result.bestFit, self.vec, atol=1E-6))

    def test_fitSpotProfile_cutLevel_noise(self):
        """With noise, the fitted parameters agree with the true ones within 4 standard deviations for any cut level."""
        vecNoise = self.vec + np.random.default_rng(1).normal(0, 0.1, self.vec.shape)
        for cutLevel in [None, 0, 0.1, 0.3, 0.5]:
            with self.subTest(cutLevel=cutLevel):
                result = ft.fitSpotProfile(self.pos, vecNoise, cutLevel=cutLevel)
                self.assertTrue(result.success)
                for name, valueTrue in {"amplitude": self.amplitude, "center": self.center, "sigma": self.sigma}.items():
                    self.assertGreater(result.params[name].stderr, 0)
                    self.assertAlmostEqual(result.bestValues[name], valueTrue, delta=4 * result.params[name].stderr, msg=name)

    def test_fitSpotProfile_cutLevel_None(self):
        """By default (cutLevel=None) all the points are used, with cutLevel=0 the points with negative values are not used."""
        vecNoise = self.vec + np.random.default_rng(0).normal(0, 0.05, self.vec.shape)
        self.assertTrue((vecNoise < 0).any())
        resultDefault = ft.fitSpotProfile(self.pos, vecNoise)
        resultNone = ft.fitSpotProfile(self.pos, vecNoise, cutLevel=None)
        resultZero = ft.fitSpotProfile(self.pos, vecNoise, cutLevel=0)
        self.assertEqual(resultDefault.bestValues, resultNone.bestValues)
        self.assertEqual(resultNone.nData, len(vecNoise))
        self.assertTrue(resultNone.usedMask.all())
        self.assertEqual(resultZero.nData, int((vecNoise >= 0).sum()))
        self.assertTrue(np.array_equal(resultZero.usedMask, vecNoise >= 0))
        for result in (resultZero, resultNone):
            # the data are not changed
            self.assertTrue(np.array_equal(result.data, vecNoise))
            self.assertAlmostEqual(result.bestValues["amplitude"], self.amplitude, delta=0.1)
            self.assertAlmostEqual(result.bestValues["center"], self.center, delta=0.05)
            self.assertAlmostEqual(result.bestValues["sigma"], self.sigma, delta=0.05)

    def test_fitSpotProfile_nan(self):
        """The points with NaN values are not used."""
        vecNaN = self.vec.copy()
        vecNaN[30] = np.nan
        for cutLevel in [None, 0.5]:
            with self.subTest(cutLevel=cutLevel):
                result = ft.fitSpotProfile(self.pos, vecNaN, cutLevel=cutLevel)
                used = np.isfinite(vecNaN) if cutLevel is None else (np.nan_to_num(vecNaN) >= cutLevel * np.nanmax(vecNaN))
                self.assertEqual(result.nData, int(used.sum()))
                self.assertTrue(np.array_equal(result.usedMask, used))
                self._assertProfileFit(result, self.amplitude, self.center, self.sigma)

    def test_fitSpotProfile_fixAmplitude(self):
        result = ft.fitSpotProfile(self.pos, self.vec, fixAmplitude=True)
        self.assertFalse(result.params["amplitude"].vary)
        self.assertEqual(result.bestValues["amplitude"], self.vec.max())
        self.assertEqual(result.params["amplitude"].stderr, 0)
        self.assertEqual(result.varNames, ("center", "sigma"))
        self._assertProfileFit(result, self.vec.max(), self.center, self.sigma)
        # the amplitude is fixed to the maximum of all the values, also with noise and a cut level
        vecNoise = self.vec + np.random.default_rng(1).normal(0, 0.1, self.vec.shape)
        resultNoise = ft.fitSpotProfile(self.pos, vecNoise, cutLevel=0.5, fixAmplitude=True)
        self.assertEqual(resultNoise.bestValues["amplitude"], vecNoise.max())

    def test_fitSpotProfile_fixCenterToZero(self):
        result = ft.fitSpotProfile(self.pos, self.vecCentered, fixCenterToZero=True)
        self.assertFalse(result.params["center"].vary)
        self.assertEqual(result.bestValues["center"], 0)
        self.assertEqual(result.varNames, ("amplitude", "sigma"))
        self._assertProfileFit(result, self.amplitude, 0.0, self.sigma)

    def test_fitSpotProfile_noise(self):
        vecNoise = self.vec + np.random.default_rng(1).normal(0, 0.1, self.vec.shape)
        result = ft.fitSpotProfile(self.pos, vecNoise)
        self.assertTrue(result.success)
        self.assertAlmostEqual(result.bestValues["amplitude"], self.amplitude, delta=0.2)
        self.assertAlmostEqual(result.bestValues["center"], self.center, delta=0.1)
        self.assertAlmostEqual(result.bestValues["sigma"], self.sigma, delta=0.1)

    def test_fitSpotProfile_method_case(self):
        result = ft.fitSpotProfile(self.pos, self.vec, method="SINGLEGAUSS")  # type: ignore
        self._assertProfileFit(result, self.amplitude, self.center, self.sigma)

    def test_fitSpotProfile_invalid_method(self):
        with self.assertRaises(ValueError):
            ft.fitSpotProfile(self.pos, self.vec, method="doubleGauss")  # type: ignore

    def test_fitSpotProfile_invalid_input(self):
        for pos, vec in [(5.0, self.vec), (self.pos, 5.0), (np.zeros((2, 3)), np.zeros((2, 3))), (self.pos[:-1], self.vec)]:
            with self.subTest(pos=np.shape(pos), vec=np.shape(vec)):
                with self.assertRaises(TypeError):
                    ft.fitSpotProfile(pos, vec)  # type: ignore

    def test_fitSpotProfile_too_few_points(self):
        """With the cut level of 1 only the maximum is left, which is not enough for the fit."""
        with self.assertRaises(ValueError):
            ft.fitSpotProfile(self.pos, self.vec, cutLevel=1)

    def test_fitSpotProfile_no_peak(self):
        """A profile without positive values cannot be fitted."""
        for vec in (np.zeros_like(self.vec), -self.vec):
            with self.assertRaises(ValueError):
                ft.fitSpotProfile(self.pos, vec)


class test_fitSpotImg(unittest.TestCase):

    def setUp(self):
        self.amplitude = 10.0
        self.center = (2.0, -3.0)
        self.sigma = (3.0, 5.0)
        self.imgSpot = _createSpotImg(self.amplitude, self.center, self.sigma)
        self.imgSpotCentered = _createSpotImg(self.amplitude, (0.0, 0.0), self.sigma)

    def _assertSpotFit(self, result, amplitude, center, sigma, rotation, delta=1E-3):
        """Check the fitted parameters, accounting for the equivalence of swapping the sigmas with a rotation by 90 degrees."""
        self.assertTrue(result.success)
        self.assertAlmostEqual(result.bestValues["amplitude"], amplitude, delta=delta * amplitude)
        self.assertAlmostEqual(result.bestValues["centerX"], center[0], delta=delta)
        self.assertAlmostEqual(result.bestValues["centerY"], center[1], delta=delta)
        if abs(result.bestValues["sigmaX"] - sigma[0]) < abs(result.bestValues["sigmaX"] - sigma[1]):
            expectedSigma, expectedRotation = sigma, rotation
        else:
            expectedSigma, expectedRotation = sigma[::-1], rotation + 90
        self.assertAlmostEqual(result.bestValues["sigmaX"], expectedSigma[0], delta=delta)
        self.assertAlmostEqual(result.bestValues["sigmaY"], expectedSigma[1], delta=delta)
        rotationDifference = (result.bestValues["rotation"] - expectedRotation) % 180
        self.assertLess(min(rotationDifference, 180 - rotationDifference), delta * 100)

    def test_fitSpotImg(self):
        result = ft.fitSpotImg(self.imgSpot)
        self.assertIsInstance(result, ft.fitResult)
        self.assertIs(result.func, ft.modelGauss2D)
        self.assertEqual(list(result.bestValues.keys()), ["amplitude", "centerX", "centerY", "sigmaX", "sigmaY", "rotation", "offset"])
        self._assertSpotFit(result, self.amplitude, self.center, self.sigma, 0.0, delta=1E-6)
        # the model has no background
        self.assertFalse(result.params["offset"].vary)
        self.assertEqual(result.bestValues["offset"], 0)
        self.assertEqual(result.varNames, ("amplitude", "centerX", "centerY", "sigmaX", "sigmaY", "rotation"))
        # the amplitude is limited to non-negative values and the sigmas to positive values
        self.assertEqual(result.params["amplitude"].min, 0)
        self.assertGreater(result.params["sigmaX"].min, 0)
        self.assertGreater(result.params["sigmaY"].min, 0)

    def test_fitSpotImg_best_fit(self):
        """The data, the fitted spot, the residual and the mask of the used voxels are images with the frame of reference of the spot image."""
        result = ft.fitSpotImg(self.imgSpot)
        arrSpot = sitk.GetArrayFromImage(self.imgSpot)
        for img in (result.data, result.bestFit, result.residual, result.usedMask):
            self.assertTrue(ft._imgTypeChecker.isSITK2D(img))
            self.assertTrue(ft.compareImgFoR(img, self.imgSpot))
        self.assertTrue(np.array_equal(sitk.GetArrayFromImage(result.data), arrSpot))
        self.assertTrue(np.allclose(sitk.GetArrayFromImage(result.bestFit), arrSpot, atol=1E-6))
        self.assertTrue(np.allclose(sitk.GetArrayFromImage(result.residual), 0, atol=1E-6))
        self.assertTrue(sitk.GetArrayFromImage(result.usedMask).all())
        self.assertEqual(result.nData, arrSpot.size)

    def test_fitSpotImg_rotated(self):
        for rotation in [20.0, 45.0, 70.0, 90.0, 135.0]:
            with self.subTest(rotation=rotation):
                result = ft.fitSpotImg(_createSpotImg(self.amplitude, self.center, self.sigma, rotation=rotation))
                self._assertSpotFit(result, self.amplitude, self.center, self.sigma, rotation, delta=1E-6)

    def test_fitSpotImg_cutLevel(self):
        """The voxels with the values below the cut level are excluded from the fit and not set to zero, so the true parameters are recovered."""
        for rotation in [0.0, 30.0]:
            imgSpot = _createSpotImg(self.amplitude, self.center, self.sigma, rotation=rotation)
            arrSpot = sitk.GetArrayFromImage(imgSpot)
            for cutLevel in [0.1, 0.3, 0.5, 0.8]:
                with self.subTest(rotation=rotation, cutLevel=cutLevel):
                    result = ft.fitSpotImg(imgSpot, cutLevel=cutLevel)
                    used = arrSpot >= cutLevel * arrSpot.max()
                    self.assertEqual(result.nData, int(used.sum()))
                    self.assertLess(result.nData, arrSpot.size)
                    self.assertTrue(np.array_equal(sitk.GetArrayFromImage(result.usedMask), used))
                    self._assertSpotFit(result, self.amplitude, self.center, self.sigma, rotation, delta=1E-6)
                    # the result describes all the voxels of the image: the data are not changed and the fitted spot is the whole spot
                    self.assertTrue(np.array_equal(sitk.GetArrayFromImage(result.data), arrSpot))
                    self.assertTrue(np.allclose(sitk.GetArrayFromImage(result.bestFit), arrSpot, atol=1E-6))

    def test_fitSpotImg_cutLevel_noise(self):
        """With noise, the fitted parameters agree with the true ones within 4 standard deviations for any cut level."""
        imgSpotNoise = _createSpotImg(self.amplitude, self.center, self.sigma, rotation=30.0, noise=0.2)
        valuesTrue = {"amplitude": self.amplitude, "centerX": self.center[0], "centerY": self.center[1], "sigmaX": self.sigma[0], "sigmaY": self.sigma[1], "rotation": 30.0}
        for cutLevel in [None, 0, 0.1, 0.3, 0.5, 0.8]:
            with self.subTest(cutLevel=cutLevel):
                result = ft.fitSpotImg(imgSpotNoise, cutLevel=cutLevel)
                self.assertTrue(result.success)
                for name, valueTrue in valuesTrue.items():
                    self.assertGreater(result.params[name].stderr, 0)
                    self.assertAlmostEqual(result.bestValues[name], valueTrue, delta=4 * result.params[name].stderr, msg=name)

    def test_fitSpotImg_cutLevel_None(self):
        """By default (cutLevel=None) all the voxels are used, with cutLevel=0 the voxels with negative values are not used."""
        imgSpotNoise = _createSpotImg(self.amplitude, self.center, self.sigma, noise=0.2)
        arrSpotNoise = sitk.GetArrayFromImage(imgSpotNoise)
        self.assertTrue((arrSpotNoise < 0).any())
        resultDefault = ft.fitSpotImg(imgSpotNoise)
        resultNone = ft.fitSpotImg(imgSpotNoise, cutLevel=None)
        resultZero = ft.fitSpotImg(imgSpotNoise, cutLevel=0)
        self.assertEqual(resultDefault.bestValues, resultNone.bestValues)
        self.assertEqual(resultNone.nData, arrSpotNoise.size)
        self.assertTrue(sitk.GetArrayFromImage(resultNone.usedMask).all())
        self.assertEqual(resultZero.nData, int((arrSpotNoise >= 0).sum()))
        self.assertTrue(np.array_equal(sitk.GetArrayFromImage(resultZero.usedMask), arrSpotNoise >= 0))
        for result in (resultZero, resultNone):
            # the data are not changed
            self.assertTrue(np.array_equal(sitk.GetArrayFromImage(result.data), arrSpotNoise))
            self._assertSpotFit(result, self.amplitude, self.center, self.sigma, 0.0, delta=0.05)

    def test_fitSpotImg_nan(self):
        """The voxels with NaN values are not used."""
        arrSpotNaN = sitk.GetArrayFromImage(self.imgSpot)
        arrSpotNaN[40, 50] = np.nan
        imgSpotNaN = sitk.GetImageFromArray(arrSpotNaN)
        imgSpotNaN.CopyInformation(self.imgSpot)
        for cutLevel in [None, 0.3]:
            with self.subTest(cutLevel=cutLevel):
                result = ft.fitSpotImg(imgSpotNaN, cutLevel=cutLevel)
                used = np.isfinite(arrSpotNaN) if cutLevel is None else (np.nan_to_num(arrSpotNaN) >= cutLevel * np.nanmax(arrSpotNaN))
                self.assertEqual(result.nData, int(used.sum()))
                self.assertTrue(np.array_equal(sitk.GetArrayFromImage(result.usedMask), used))
                self._assertSpotFit(result, self.amplitude, self.center, self.sigma, 0.0, delta=1E-6)

    def test_fitSpotImg_fixAmplitude(self):
        result = ft.fitSpotImg(self.imgSpot, fixAmplitude=True)
        self.assertFalse(result.params["amplitude"].vary)
        self.assertEqual(result.bestValues["amplitude"], ft.getStatistics(self.imgSpot).GetMaximum())
        self.assertEqual(result.params["amplitude"].stderr, 0)
        self.assertEqual(result.varNames, ("centerX", "centerY", "sigmaX", "sigmaY", "rotation"))
        self._assertSpotFit(result, ft.getStatistics(self.imgSpot).GetMaximum(), self.center, self.sigma, 0.0, delta=1E-6)
        # the amplitude is fixed to the maximum of all the voxels, also with noise and a cut level
        imgSpotNoise = _createSpotImg(self.amplitude, self.center, self.sigma, noise=0.2)
        resultNoise = ft.fitSpotImg(imgSpotNoise, cutLevel=0.5, fixAmplitude=True)
        self.assertEqual(resultNoise.bestValues["amplitude"], ft.getStatistics(imgSpotNoise).GetMaximum())

    def test_fitSpotImg_fixCenterToZero(self):
        result = ft.fitSpotImg(self.imgSpotCentered, fixCenterToZero=True)
        self.assertFalse(result.params["centerX"].vary)
        self.assertFalse(result.params["centerY"].vary)
        self.assertEqual(result.bestValues["centerX"], 0)
        self.assertEqual(result.bestValues["centerY"], 0)
        self.assertEqual(result.varNames, ("amplitude", "sigmaX", "sigmaY", "rotation"))
        self._assertSpotFit(result, self.amplitude, (0.0, 0.0), self.sigma, 0.0, delta=1E-6)

    def test_fitSpotImg_noise(self):
        result = ft.fitSpotImg(_createSpotImg(self.amplitude, self.center, self.sigma, rotation=30.0, noise=0.2))
        self._assertSpotFit(result, self.amplitude, self.center, self.sigma, 30.0, delta=0.05)

    def test_fitSpotImg_round(self):
        """For a round spot the rotation cannot be determined (it has a large uncertainty) and the other parameters are fitted correctly."""
        result = ft.fitSpotImg(_createSpotImg(self.amplitude, self.center, (4.0, 4.0), noise=0.2))
        self.assertTrue(result.success)
        self.assertAlmostEqual(result.bestValues["amplitude"], self.amplitude, delta=0.1)
        self.assertAlmostEqual(result.bestValues["centerX"], self.center[0], delta=0.05)
        self.assertAlmostEqual(result.bestValues["centerY"], self.center[1], delta=0.05)
        self.assertAlmostEqual(result.bestValues["sigmaX"], 4.0, delta=0.05)
        self.assertAlmostEqual(result.bestValues["sigmaY"], 4.0, delta=0.05)
        self.assertGreater(result.params["rotation"].stderr, 5)
        for name in ("amplitude", "centerX", "centerY", "sigmaX", "sigmaY"):
            self.assertLess(result.params[name].stderr, 0.05, msg=name)

    def test_fitSpotImg_physical_positions(self):
        """The fit is performed at the physical positions of the voxels, so the result does not depend on the direction of the image axes."""
        for rotation in [0.0, 30.0]:
            imgSpot = _createSpotImg(self.amplitude, self.center, self.sigma, rotation=rotation)
            for flipAxes in [[True, False], [False, True], [True, True]]:
                with self.subTest(rotation=rotation, flipAxes=flipAxes):
                    imgSpotFlipped = sitk.Flip(imgSpot, flipAxes)
                    self.assertNotEqual(imgSpotFlipped.GetDirection(), imgSpot.GetDirection())
                    result = ft.fitSpotImg(imgSpotFlipped, cutLevel=0.3)
                    self._assertSpotFit(result, self.amplitude, self.center, self.sigma, rotation, delta=1E-6)
                    self.assertTrue(ft.compareImgFoR(result.bestFit, imgSpotFlipped))

    def test_fitSpotImg_integer_img(self):
        """An image of an integer type is fitted in the same way."""
        imgSpotInteger = sitk.Cast(sitk.Round(self.imgSpot * 100), sitk.sitkUInt16)
        result = ft.fitSpotImg(imgSpotInteger, cutLevel=0.1)
        self._assertSpotFit(result, 100 * self.amplitude, self.center, self.sigma, 0.0, delta=1E-3)

    def test_fitSpotImg_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.fitSpotImg(ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0]))
        with self.assertRaises(TypeError):
            ft.fitSpotImg(ft.arr(self.imgSpot))  # type: ignore
        with self.assertRaises(TypeError):
            ft.fitSpotImg(sitk.Compose(self.imgSpot, self.imgSpot))

    def test_fitSpotImg_invalid_method(self):
        with self.assertRaises(ValueError):
            ft.fitSpotImg(self.imgSpot, method="doubleGauss")  # type: ignore

    def test_fitSpotImg_too_few_voxels(self):
        """With the cut level of 1 only the maximum is left, which is not enough for the fit."""
        with self.assertRaises(ValueError):
            ft.fitSpotImg(self.imgSpot, cutLevel=1)

    def test_fitSpotImg_no_peak(self):
        """An image without positive values cannot be fitted."""
        for imgSpot in (self.imgSpot * 0, self.imgSpot * -1):
            with self.assertRaises(ValueError):
                ft.fitSpotImg(imgSpot)


class test_fitSigmaSquaredModel(unittest.TestCase):

    def setUp(self):
        self.a = 4.0
        self.b = 0.01
        self.c = 0.0002
        self.pos = np.linspace(-100.0, 100.0, 21)
        self.beamSize = np.sqrt(self.a + self.b * self.pos + self.c * self.pos**2)

    def test_fitSigmaSquaredModel(self):
        result = ft.fitSigmaSquaredModel(self.pos, self.beamSize)
        self.assertIsInstance(result, ft.fitResult)
        self.assertTrue(result.success)
        self.assertEqual(list(result.bestValues.keys()), ["a", "b", "c"])
        self.assertAlmostEqual(result.bestValues["a"], self.a, places=6)
        self.assertAlmostEqual(result.bestValues["b"], self.b, places=6)
        self.assertAlmostEqual(result.bestValues["c"], self.c, places=6)

    def test_fitSigmaSquaredModel_lists(self):
        result = ft.fitSigmaSquaredModel(list(self.pos), list(self.beamSize))
        self.assertAlmostEqual(result.bestValues["a"], self.a, places=6)
        self.assertAlmostEqual(result.bestValues["b"], self.b, places=6)
        self.assertAlmostEqual(result.bestValues["c"], self.c, places=6)

    def test_fitSigmaSquaredModel_best_fit(self):
        """The fitted data and the fitted model are the squared beam sizes."""
        result = ft.fitSigmaSquaredModel(self.pos, self.beamSize)
        self.assertTrue(np.array_equal(result.data, self.beamSize**2))
        self.assertTrue(np.array_equal(result.pos, self.pos))
        self.assertTrue(np.allclose(result.bestFit, self.beamSize**2, atol=1E-6))
        # the beam size at any position is the square root of the fitted model
        self.assertAlmostEqual(float(np.sqrt(result.eval(35.0))), np.sqrt(self.a + self.b * 35.0 + self.c * 35.0**2), places=6)

    def test_fitSigmaSquaredModel_noise(self):
        beamSizeNoise = self.beamSize * (1 + np.random.default_rng(2).normal(0, 0.005, self.beamSize.shape))
        result = ft.fitSigmaSquaredModel(self.pos, beamSizeNoise)
        self.assertTrue(result.success)
        self.assertAlmostEqual(result.bestValues["a"], self.a, delta=0.1)
        self.assertAlmostEqual(result.bestValues["b"], self.b, delta=0.001)
        self.assertAlmostEqual(result.bestValues["c"], self.c, delta=0.00002)
        for name in ("a", "b", "c"):
            self.assertGreater(result.params[name].stderr, 0)

    def test_fitSigmaSquaredModel_positive_c(self):
        """The parameter 'c' is limited to non-negative values and ends on this limit for a beam size with a negative curvature."""
        beamSizeNegativeCurvature = np.sqrt(9.0 - 0.0003 * self.pos**2)
        with self.assertLogs(ft.Miscellaneous.fit._logger, level="WARNING"):
            result = ft.fitSigmaSquaredModel(self.pos, beamSizeNegativeCurvature)
        self.assertEqual(result.params["c"].min, 0.0)
        self.assertAlmostEqual(result.bestValues["c"], 0.0, places=6)
        self.assertTrue(result.params["c"].atLimit)

    def test_fitSigmaSquaredModel_invalid_input(self):
        """The inputs must be iterable, one-dimensional and of the same length."""
        for pos, beamSize in [(5.0, self.beamSize), (self.pos, 5.0), (np.zeros((2, 3)), np.zeros((2, 3))), (self.pos[:-1], self.beamSize)]:
            with self.subTest(pos=np.shape(pos), beamSize=np.shape(beamSize)):
                with self.assertLogs(ft.ImgAnalyse.spotAnalyse._logger, level="ERROR"), self.assertRaises(TypeError):
                    ft.fitSigmaSquaredModel(pos, beamSize)  # type: ignore

    def test_fitSigmaSquaredModel_too_few_points(self):
        """Two points are not enough to fit the three parameters."""
        with self.assertRaises(ValueError):
            ft.fitSigmaSquaredModel(self.pos[:2], self.beamSize[:2])


if __name__ == '__main__':
    unittest.main()
