import unittest
import fredtools as ft
import numpy as np
import SimpleITK as sitk
from scipy.ndimage import map_coordinates


def _img4D():
    """Small 4D image with distinct values (size 5x4x3x2, spacing 2x3x4x5) and its array of the shape [t, z, y, x]."""
    arr = np.arange(10, 10 + 5 * 4 * 3 * 2, dtype="float64").reshape(2, 3, 4, 5)
    img = sitk.JoinSeries([sitk.GetImageFromArray(arrTime) for arrTime in arr])
    img.SetSpacing((2.0, 3.0, 4.0, 5.0))
    img.SetOrigin((1.0, -2.0, 3.0, 0.5))
    return img, arr


def _halfwayImg(direction=None):
    """Small 3D image with distinct values (size 5x4x3, spacing 2x3x4 mm) for the tests of the nearest-neighbour
    interpolation at positions lying exactly halfway between two voxels."""
    arr = np.arange(10, 10 + 5 * 4 * 3, dtype="float32").reshape(3, 4, 5)
    img = sitk.GetImageFromArray(arr)
    img.SetSpacing((2.0, 3.0, 4.0))
    img.SetOrigin((1.0, -2.0, 3.0))
    if direction is not None:
        img.SetDirection(direction)
    return img


def _higherIndexValue(img, point):
    """Value of the voxel of `img` that the nearest-neighbour interpolation takes at `point`, with the rule written out:
    a position lying exactly halfway between two voxels takes the voxel with the higher index (numpy.nan outside)."""
    index = np.floor(np.array(img.TransformPhysicalPointToContinuousIndex([float(x) for x in point])) + 0.5 + 1e-6).astype(int)
    if np.any(index < 0) or np.any(index >= np.array(img.GetSize())):
        return np.nan
    return float(sitk.GetArrayViewFromImage(img)[tuple(index[::-1])])


class test_getSlice(unittest.TestCase):

    def setUp(self):
        self.img3D = ft.readMHD('unittests/testData/MHDImages/img3D.mhd')
        self.point = ft.getImageCenter(self.img3D)
        self.plane = "Y-Z"

    def test_getSlice_linear(self):
        imgRef = ft.readMHD("unittests/testData/MHDImages/img3DSliceY-Z_resampleLinear.mhd")
        imgEval = ft.getSlice(self.img3D, point=self.point, plane=self.plane, interpolation="linear", displayInfo=True)
        self.assertTrue(ft.compareImg(imgRef, imgEval, decimal=7))

    def test_getSlice_nearest(self):
        imgRef = ft.readMHD("unittests/testData/MHDImages/img3DSliceY-Z_resampleNearest.mhd")
        imgEval = ft.getSlice(self.img3D, point=self.point, plane=self.plane, interpolation='nearest', displayInfo=True)
        self.assertTrue(ft.compareImg(imgRef, imgEval, decimal=7))

    def test_getSlice_spline(self):
        imgRef = ft.readMHD("unittests/testData/MHDImages/img3DSliceY-Z_resampleSpline3.mhd")
        imgEval = ft.getSlice(self.img3D, point=self.point, plane=self.plane, interpolation='spline', splineOrder=3, displayInfo=True)
        self.assertTrue(ft.compareImg(imgRef, imgEval, decimal=7))

    def test_getSlice_invalid_plane(self):
        with self.assertRaises(AttributeError):
            ft.getSlice(self.img3D, self.point, plane='CC')

    def test_getSlice_invalid_point(self):
        with self.assertRaises(AttributeError):
            ft.getSlice(self.img3D, [32, 32], plane='XY')


class test_getProfile(unittest.TestCase):

    def setUp(self):
        self.img3D = ft.readMHD('unittests/testData/MHDImages/img3D.mhd')
        self.point = ft.getImageCenter(self.img3D)
        self.axis = 'X'

    def test_getProfile_linear(self):
        imgRef = ft.readMHD("unittests/testData/MHDImages/img3DProfileX_resampleLinear.mhd")
        imgEval = ft.getProfile(self.img3D, point=self.point, axis=self.axis, interpolation='linear', displayInfo=True)
        self.assertTrue(ft.compareImg(imgRef, imgEval, decimal=7))

    def test_getProfile_nearest(self):
        imgRef = ft.readMHD("unittests/testData/MHDImages/img3DProfileX_resampleNearest.mhd")
        imgEval = ft.getProfile(self.img3D, point=self.point, axis=self.axis, interpolation='nearest', displayInfo=True)
        self.assertTrue(ft.compareImg(imgRef, imgEval, decimal=7))

    def test_getProfile_spline(self):
        imgRef = ft.readMHD("unittests/testData/MHDImages/img3DProfileX_resampleSpline3.mhd")
        imgEval = ft.getProfile(self.img3D, point=self.point, axis=self.axis, interpolation='spline', splineOrder=3, displayInfo=True)
        self.assertTrue(ft.compareImg(imgRef, imgEval, decimal=7))

    def test_getProfile_invalid_axis(self):
        with self.assertRaises(AttributeError):
            ft.getProfile(self.img3D, self.point, axis='C')

    def test_getProfile_invalid_point(self):
        with self.assertRaises(AttributeError):
            ft.getProfile(self.img3D, [32, 32], axis='X')


class test_getPoint(unittest.TestCase):

    def setUp(self):
        self.img3D = ft.readMHD('unittests/testData/MHDImages/img3D.mhd')
        self.point = ft.getImageCenter(self.img3D)
        self.img3DVec = ft.readMHD('unittests/testData/MHDImages/img3DVec.mhd')
        self.pointImgVec = ft.getImageCenter(self.img3DVec)

    def test_getPoint_linear(self):
        imgRef = ft.readMHD("unittests/testData/MHDImages/img3DPoint_resampleLinear.mhd")
        imgEval = ft.getPoint(self.img3D, self.point, interpolation='linear', displayInfo=True)
        self.assertEqual(imgRef.GetSize(), (1, 1, 1))
        self.assertAlmostEqual(ft.arr(imgRef), ft.arr(imgEval))

    def test_getPoint_nearest(self):
        imgRef = ft.readMHD("unittests/testData/MHDImages/img3DPoint_resampleNearest.mhd")
        imgEval = ft.getPoint(self.img3D, self.point, interpolation='nearest', displayInfo=True)
        self.assertEqual(imgRef.GetSize(), (1, 1, 1))
        self.assertAlmostEqual(ft.arr(imgRef), ft.arr(imgEval))

    def test_getPoint_spline(self):
        imgRef = ft.readMHD("unittests/testData/MHDImages/img3DPoint_resampleSpline3.mhd")
        imgEval = ft.getPoint(self.img3D, self.point, interpolation='spline', splineOrder=3, displayInfo=True)
        self.assertEqual(imgRef.GetSize(), (1, 1, 1))
        self.assertAlmostEqual(ft.arr(imgRef), ft.arr(imgEval))

    def test_getPoint_vectorImg(self):
        imgRef = ft.readMHD("unittests/testData/MHDImages/img3DVecPoint_resampleNearest.mhd")
        imgEval = ft.getPoint(self.img3DVec, self.pointImgVec, interpolation='nearest', displayInfo=True)
        self.assertEqual(imgRef.GetSize(), (1, 1, 1))
        self.assertTrue(np.all(np.isclose(ft.arr(imgRef).tolist(), ft.arr(imgEval).tolist())))

    def test_getPoint_invalid_point(self):
        with self.assertRaises(AttributeError):
            ft.getPoint(self.img3D, [32, 32], displayInfo=True)


class test_getInteg(unittest.TestCase):

    def setUp(self):
        self.img3D = ft.readMHD('unittests/testData/MHDImages/img3D.mhd')
        self.axis = 'Y'

    def test_getInteg(self):
        imgRef = ft.readMHD("unittests/testData/MHDImages/img3DIntegY.mhd")
        imgEval = ft.getInteg(self.img3D, axis=self.axis, displayInfo=True)
        self.assertTrue(ft.compareImg(imgRef, imgEval, decimal=7))

    def test_getInteg_invalid_axis(self):
        with self.assertRaises(AttributeError):
            ft.getInteg(self.img3D, axis='C')


class test_getCumSum(unittest.TestCase):

    def setUp(self):
        self.img3D = ft.readMHD('unittests/testData/MHDImages/img3D.mhd')
        self.axis = 'Y'

    def test_getCumSum(self):
        imgRef = ft.readMHD("unittests/testData/MHDImages/img3DCumSumY.mhd")
        imgEval = ft.getCumSum(self.img3D, axis=self.axis, displayInfo=True)
        self.assertTrue(ft.compareImg(imgRef, imgEval, decimal=7))

    def test_getCumSum_invalid_axis(self):
        with self.assertRaises(AttributeError):
            ft.getCumSum(self.img3D, axis='C')


class test_getHalfwayToHigherIndexTransform(unittest.TestCase):
    """The helper moves the sampling positions of the nearest-neighbour interpolation by a tiny fraction of a voxel
    towards the higher indices of the image, and leaves the other interpolations unchanged."""

    def setUp(self):
        self.img = _halfwayImg()
        self.point = (4.25, -1.5, 7.0)
        self.rotation = sitk.Euler3DTransform()
        self.rotation.SetRotation(0, 0, np.deg2rad(90))

    def test_getHalfwayToHigherIndexTransform_otherInterpolators(self):
        for interpolation in ("linear", "spline"):
            with self.subTest(interpolation=interpolation):
                interpolator = ft._helper.setSITKInterpolator(interpolation=interpolation)
                transform = ft._helper.getHalfwayToHigherIndexTransform(self.img, interpolator)
                np.testing.assert_array_equal(transform.TransformPoint(self.point), self.point)
                transform = ft._helper.getHalfwayToHigherIndexTransform(self.img, interpolator, self.rotation)
                np.testing.assert_array_equal(transform.TransformPoint(self.point), self.rotation.TransformPoint(self.point))

    def test_getHalfwayToHigherIndexTransform_nearest(self):
        transform = ft._helper.getHalfwayToHigherIndexTransform(self.img, sitk.sitkNearestNeighbor)
        np.testing.assert_allclose(np.subtract(transform.TransformPoint(self.point), self.point), np.array([2.0, 3.0, 4.0]) * 1e-9, rtol=1e-5)

    def test_getHalfwayToHigherIndexTransform_flippedAxis(self):
        # the shift goes towards the higher indices of the image, i.e. towards -x when the x axis is flipped
        img = _halfwayImg(direction=(-1, 0, 0, 0, 1, 0, 0, 0, 1))
        transform = ft._helper.getHalfwayToHigherIndexTransform(img, sitk.sitkNearestNeighbor)
        np.testing.assert_allclose(np.subtract(transform.TransformPoint(self.point), self.point), np.array([-2.0, 3.0, 4.0]) * 1e-9, rtol=1e-5)

    def test_getHalfwayToHigherIndexTransform_withTransform(self):
        # the given transform is applied first and the shift in the image space after it
        transform = ft._helper.getHalfwayToHigherIndexTransform(self.img, sitk.sitkNearestNeighbor, self.rotation)
        np.testing.assert_allclose(np.subtract(transform.TransformPoint(self.point), self.rotation.TransformPoint(self.point)), np.array([2.0, 3.0, 4.0]) * 1e-9, rtol=1e-5)

    def test_getHalfwayToHigherIndexTransform_shiftVoxelFraction(self):
        transform = ft._helper.getHalfwayToHigherIndexTransform(self.img, sitk.sitkNearestNeighbor, shiftVoxelFraction=1e-3)
        np.testing.assert_allclose(np.subtract(transform.TransformPoint(self.point), self.point), np.array([2.0, 3.0, 4.0]) * 1e-3, rtol=1e-9)


class test_nearestHalfway(unittest.TestCase):
    """With the nearest-neighbour interpolation, a position lying exactly halfway between two voxels takes the voxel
    with the higher index, also when the position is moved by 1e-12 mm (as by the floating-point rounding of
    another platform). The positions are given as continuous indices of the image (x.5 = halfway)."""

    def setUp(self):
        self.img = _halfwayImg()
        self.arr = sitk.GetArrayFromImage(self.img)  # [z, y, x]
        self.noises = ([0, 0, 0], [1e-12, 1e-12, 1e-12], [-1e-12, -1e-12, -1e-12])

    def point(self, continuousIndex, noise=(0, 0, 0)):
        return np.array(self.img.TransformContinuousIndexToPhysicalPoint(continuousIndex)) + noise

    def test_getSlice(self):
        # halfway between the slices z=0 and z=1 -> the slice z=1
        for noise in self.noises:
            with self.subTest(noise=noise):
                sl = ft.getSlice(self.img, point=self.point((2, 1, 0.5), noise), plane="XY", interpolation="nearest")
                np.testing.assert_array_equal(sitk.GetArrayFromImage(sl)[0], self.arr[1])

    def test_getProfile(self):
        # halfway in y (1|2) and z (0|1) -> the row y=2, z=1
        for noise in self.noises:
            with self.subTest(noise=noise):
                prof = ft.getProfile(self.img, point=self.point((2, 1.5, 0.5), noise), axis="X", interpolation="nearest")
                np.testing.assert_array_equal(sitk.GetArrayFromImage(prof).ravel(), self.arr[1, 2, :])

    def test_getPoint(self):
        # halfway in all three axes -> the voxel x=2, y=3, z=1
        for noise in self.noises:
            with self.subTest(noise=noise):
                value = ft.getPoint(self.img, self.point((1.5, 2.5, 0.5), noise), interpolation="nearest")
                self.assertEqual(float(ft.arr(value)), self.arr[1, 3, 2])

    def test_getPoint_flippedAxis(self):
        # the higher index of the image, not the higher physical coordinate
        img = _halfwayImg(direction=(-1, 0, 0, 0, 1, 0, 0, 0, 1))
        for noise in self.noises:
            with self.subTest(noise=noise):
                point = np.array(img.TransformContinuousIndexToPhysicalPoint((1.5, 2.5, 0.5))) + noise
                value = ft.getPoint(img, point, interpolation="nearest")
                self.assertEqual(float(ft.arr(value)), self.arr[1, 3, 2])

    def test_getProfilePoints(self):
        # along x through y halfway (1|2) and z halfway (0|1) -> the row y=2, z=1
        for noise in self.noises:
            with self.subTest(noise=noise):
                _, values = ft.getProfilePoints(self.img, self.point((0, 1.5, 0.5), noise), self.point((4, 1.5, 0.5), noise), spacing=2, interpolation="nearest")
                np.testing.assert_array_equal(values, self.arr[1, 2, :])

    def test_getProfilePoints_upperBorder(self):
        # points halfway along x (0.5, 1.5, ..., 4.5); the last one lies exactly on the upper border of the image
        pointA, pointB = self.point((0.5, 1, 1)), self.point((4.5, 1, 1))
        points = [self.point((x, 1, 1)) for x in (0.5, 1.5, 2.5, 3.5, 4.5)]
        with self.subTest(interpolation="nearest"):
            # the border point is outside for the nearest-neighbour interpolation (like in getPoint, getSlice, getProfile)
            _, values = ft.getProfilePoints(self.img, pointA, pointB, spacing=2, interpolation="nearest")
            np.testing.assert_array_equal(values, [_higherIndexValue(self.img, point) for point in points])
            self.assertTrue(np.isnan(values[-1]))
        with self.subTest(interpolation="linear"):
            # the other interpolations are not changed
            _, values = ft.getProfilePoints(self.img, pointA, pointB, spacing=2, interpolation="linear")
            np.testing.assert_allclose(values, [self.img.EvaluateAtPhysicalPoint([float(x) for x in point], sitk.sitkLinear) for point in points])


class test_splineInterpolation(unittest.TestCase):
    """The spline interpolation is a B-spline interpolation: it passes through the voxel values and between the
    voxel centers equals the B-spline interpolation of SimpleITK (sitkBSpline1..5)."""

    def setUp(self):
        rng = np.random.default_rng(9)
        self.arr = rng.uniform(0, 100, (5, 6, 9))  # [z, y, x]
        self.img = sitk.GetImageFromArray(self.arr)
        self.img.SetSpacing((2.0, 3.0, 4.0))
        self.img.SetOrigin((1.0, -2.0, 3.0))

    def point(self, img, continuousIndex):
        return np.array(img.TransformContinuousIndexToPhysicalPoint(continuousIndex))

    def test_getPoint_singleVoxel(self):
        # a single bright voxel keeps its value (a smoothing would lower it, e.g. to 29.6 for order 3)
        arr = np.zeros((7, 7, 7))
        arr[3, 3, 3] = 100
        img = sitk.GetImageFromArray(arr)
        for splineOrder in range(1, 6):
            with self.subTest(splineOrder=splineOrder):
                value = ft.getPoint(img, self.point(img, (3, 3, 3)), interpolation="spline", splineOrder=splineOrder)
                self.assertAlmostEqual(float(ft.arr(value)), 100, delta=1e-6)

    def test_getProfilePoints_voxelCenters(self):
        # along x through the voxel centers y=2, z=1 -> the voxel values
        for splineOrder in range(1, 6):
            with self.subTest(splineOrder=splineOrder):
                _, values = ft.getProfilePoints(self.img, self.point(self.img, (0, 2, 1)), self.point(self.img, (8, 2, 1)), spacing=2, interpolation="spline", splineOrder=splineOrder)
                np.testing.assert_allclose(values, self.arr[1, 2, :], rtol=0, atol=1e-6)

    def test_getProfilePoints_betweenVoxelCenters(self):
        pointA, pointB = self.point(self.img, (0.4, 2.3, 1.6)), self.point(self.img, (7.7, 3.4, 2.9))
        for splineOrder in range(1, 6):
            with self.subTest(splineOrder=splineOrder):
                _, values = ft.getProfilePoints(self.img, pointA, pointB, spacing=1.7, interpolation="spline", splineOrder=splineOrder)
                points = ft.ImgManipulate.imgGetSubimg._calcPointsAlongLine(pointA, pointB, 1.7)
                valuesRef = [self.img.EvaluateAtPhysicalPoint([float(x) for x in point], getattr(sitk, f"sitkBSpline{splineOrder}")) if ft.isPointInside(self.img, point) else np.nan for point in points]
                np.testing.assert_allclose(values, valuesRef, rtol=1e-12, atol=1e-9)

    def test_getProfilePoints_vector(self):
        # each component of a vector image is interpolated like the scalar image of that component
        arrs = [self.arr, self.arr[::-1].copy(), 2 * self.arr + 5]
        components = []
        for arr in arrs:
            component = sitk.GetImageFromArray(arr)
            component.CopyInformation(self.img)
            components.append(component)
        imgVec = sitk.Compose(components)
        pointA, pointB = self.point(self.img, (0.4, 2.3, 1.6)), self.point(self.img, (7.7, 3.4, 2.9))
        _, values = ft.getProfilePoints(imgVec, pointA, pointB, spacing=1.7, interpolation="spline", splineOrder=3)
        for idx, component in enumerate(components):
            with self.subTest(component=idx):
                _, valuesComponent = ft.getProfilePoints(component, pointA, pointB, spacing=1.7, interpolation="spline", splineOrder=3)
                np.testing.assert_allclose([value[idx] for value in values], valuesComponent, rtol=1e-12, atol=1e-9)


class test_getImgPointInterpolator(unittest.TestCase):
    """The image point interpolator gives the same values as SimpleITK's EvaluateAtPhysicalPoint, with the B-spline
    coefficients computed only once for the spline interpolation."""

    def setUp(self):
        self.img = sitk.GetImageFromArray(np.random.default_rng(10).uniform(0, 100, (5, 6, 9)).astype("float32"))
        self.img.SetSpacing((2.0, 3.0, 4.0))
        self.points = [self.img.TransformContinuousIndexToPhysicalPoint(ci) for ci in ((0.4, 2.3, 1.6), (4.0, 3.0, 2.0), (7.7, 3.4, 2.9))]

    def test_getImgPointInterpolator(self):
        for interpolator in (sitk.sitkNearestNeighbor, sitk.sitkLinear, sitk.sitkBSpline1, sitk.sitkBSpline2, sitk.sitkBSpline3, sitk.sitkBSpline4, sitk.sitkBSpline5):
            with self.subTest(interpolator=interpolator):
                interpolate = ft._helper.getImgPointInterpolator(self.img, interpolator)
                np.testing.assert_allclose([interpolate(point) for point in self.points], [self.img.EvaluateAtPhysicalPoint(point, interpolator) for point in self.points], rtol=1e-12, atol=1e-9)

    def test_getImgPointInterpolator_outside(self):
        # a point outside the image gives None instead of an error of SimpleITK
        pointsOutside = [self.img.TransformContinuousIndexToPhysicalPoint(ci) for ci in ((-0.6, 2.0, 2.0), (8.6, 2.0, 2.0), (4.0, 5.6, 2.0), (4.0, 2.0, -0.6), (100.0, 100.0, 100.0))]
        for interpolator in (sitk.sitkNearestNeighbor, sitk.sitkLinear, sitk.sitkBSpline3):
            with self.subTest(interpolator=interpolator):
                interpolate = ft._helper.getImgPointInterpolator(self.img, interpolator)
                self.assertEqual([interpolate(point) for point in pointsOutside], [None] * len(pointsOutside))

    def test_getImgPointInterpolator_nearest(self):
        # the nearest voxel, where a position lying exactly halfway between two voxels takes the voxel with the higher index
        img = _halfwayImg()
        interpolate = ft._helper.getImgPointInterpolator(img, sitk.sitkNearestNeighbor)
        for continuousIndex in ((1.5, 2.5, 0.5), (1.4, 2.4, 0.4), (1.6, 2.6, 0.6), (-0.5, -0.5, -0.5), (4.4, 3.4, 2.4)):
            with self.subTest(continuousIndex=continuousIndex):
                point = img.TransformContinuousIndexToPhysicalPoint(continuousIndex)
                self.assertEqual(interpolate(point), _higherIndexValue(img, point))
        # a point at the upper border of the image is outside the image
        self.assertIsNone(interpolate(img.TransformContinuousIndexToPhysicalPoint((4.5, 1.0, 1.0))))

    def test_getImgPointInterpolator_shiftVoxelFraction(self):
        # a position closer to the halfway position than the shift takes the voxel with the higher index
        img = _halfwayImg()
        point = img.TransformContinuousIndexToPhysicalPoint((1.49, 2.0, 1.0))
        self.assertEqual(ft._helper.getImgPointInterpolator(img, sitk.sitkNearestNeighbor)(point), img[1, 2, 1])
        self.assertEqual(ft._helper.getImgPointInterpolator(img, sitk.sitkNearestNeighbor, shiftVoxelFraction=0.1)(point), img[2, 2, 1])

    def test_getImgPointInterpolator_4D(self):
        img, arr = _img4D()
        point, pointOutside = img.TransformContinuousIndexToPhysicalPoint((3.0, 2.0, 1.0, 1.0)), img.TransformContinuousIndexToPhysicalPoint((3.0, 2.0, 1.0, 1.6))
        for interpolator in (sitk.sitkNearestNeighbor, sitk.sitkLinear):
            with self.subTest(interpolator=interpolator):
                interpolate = ft._helper.getImgPointInterpolator(img, interpolator)
                self.assertEqual(interpolate(point), arr[1, 1, 2, 3])
                self.assertIsNone(interpolate(pointOutside))


class test_getProfilePoints(unittest.TestCase):
    """The profile between two points for the images with any direction (flipped or rotated) and for 4D images: the points
    are checked to be inside the image along the axes of the image, the points outside the image get numpy.nan, and
    a point at the border of the image does not raise an error."""

    def setUp(self):
        cos, sin = np.cos(np.deg2rad(30)), np.sin(np.deg2rad(30))
        self.directions = {"flipped": (-1, 0, 0, 0, 1, 0, 0, 0, -1),
                           "rotated by 90 degrees about Z": (0, -1, 0, 1, 0, 0, 0, 0, 1),
                           "rotated by 90 degrees about X": (1, 0, 0, 0, 0, -1, 0, 1, 0),
                           "rotated by 30 degrees about Z": (cos, -sin, 0, sin, cos, 0, 0, 0, 1)}
        self.interpolations = ("nearest", "linear", "spline")

    def valuesFromArray(self, img, points, interpolation):
        """Values at the points calculated from the array of the image and the continuous indices of the points (numpy.nan outside the image)."""
        arr = sitk.GetArrayFromImage(img).astype("float64")
        size = np.array(img.GetSize())
        values = []
        for point in points:
            index = np.array(img.TransformPhysicalPointToContinuousIndex([float(x) for x in point]))
            if interpolation == "nearest":
                values.append(_higherIndexValue(img, point))
            elif not np.all((index >= -0.5) & (index <= size - 0.5)):
                values.append(np.nan)
            elif interpolation == "linear":
                # linear between the voxel centers and constant from the outermost voxel centers to the border of the image
                values.append(float(map_coordinates(arr, np.clip(index, 0, size - 1)[::-1, np.newaxis], order=1)[0]))
            else:
                values.append(img.EvaluateAtContinuousIndex(index.tolist(), sitk.sitkBSpline3))
        return values

    def test_getProfilePoints_rotated_voxelCenters(self):
        # along the X axis of the image through the voxel centers y=2, z=1 -> the voxel values, for every direction of the image
        for name, direction in self.directions.items():
            if "30" in name:
                continue  # the positions of the voxel centers of this image are not exact
            img = _halfwayImg(direction)
            pointA, pointB = img.TransformContinuousIndexToPhysicalPoint((0.0, 2.0, 1.0)), img.TransformContinuousIndexToPhysicalPoint((4.0, 2.0, 1.0))
            for interpolation in self.interpolations:
                with self.subTest(direction=name, interpolation=interpolation):
                    _, values = ft.getProfilePoints(img, pointA, pointB, spacing=2, interpolation=interpolation)
                    np.testing.assert_allclose(values, sitk.GetArrayFromImage(img)[1, 2, :], rtol=0, atol=1e-6)

    def test_getProfilePoints_rotated(self):
        # lines between points inside and outside the image -> the values calculated from the array of the image
        rng = np.random.default_rng(4)
        for name, direction in self.directions.items():
            img = _halfwayImg(direction)
            lines = [[img.TransformContinuousIndexToPhysicalPoint(rng.uniform(-2, np.array(img.GetSize()) + 1).tolist()) for _ in range(2)] for _ in range(6)]
            for interpolation in self.interpolations:
                with self.subTest(direction=name, interpolation=interpolation):
                    valuesAll = []
                    for pointA, pointB in lines:
                        _, values = ft.getProfilePoints(img, pointA, pointB, spacing=0.7, interpolation=interpolation)
                        points = ft.ImgManipulate.imgGetSubimg._calcPointsAlongLine(pointA, pointB, 0.7)
                        np.testing.assert_allclose(values, self.valuesFromArray(img, points, interpolation), rtol=1e-9, atol=1e-9)
                        valuesAll.extend(values)
                    # the lines have points inside and outside the image
                    self.assertTrue(0 < np.isnan(valuesAll).sum() < len(valuesAll))

    def test_getProfilePoints_rotated_leavingImage(self):
        # image of 6x10x12 mm along its axes, rotated by 90 degrees about Z and with the center at [0, 0, 0]: it covers
        # from -5 to 5 mm along the physical X (the image Y axis) and from -3 to 3 mm along the physical Y (the image X axis)
        img = sitk.GetImageFromArray(np.random.default_rng(5).uniform(1, 100, (4, 5, 6)))
        img.SetSpacing((1.0, 2.0, 3.0))
        img.SetDirection((0, -1, 0, 1, 0, 0, 0, 0, 1))
        img.SetOrigin([-x for x in img.TransformContinuousIndexToPhysicalPoint((2.5, 2.0, 1.5))])
        for interpolation in self.interpolations:
            with self.subTest(interpolation=interpolation):
                # a line along the physical Y from -4.25 to 4.25 mm leaves the image: 3 points outside, 12 inside and 3 outside
                _, values = ft.getProfilePoints(img, (0.0, -4.25, 0.0), (0.0, 4.25, 0.0), spacing=0.5, interpolation=interpolation)
                np.testing.assert_array_equal(np.isnan(values), [True] * 3 + [False] * 12 + [True] * 3)
                # a line along the physical X from -4.25 to 4.25 mm is inside the image
                _, values = ft.getProfilePoints(img, (-4.25, 0.0, 0.0), (4.25, 0.0, 0.0), spacing=0.5, interpolation=interpolation)
                self.assertEqual(len(values), 18)
                self.assertFalse(np.any(np.isnan(values)))

    def test_getProfilePoints_border(self):
        # a line along Y through the voxel centers x=9, z=14, from the lower to the upper border of an image for which the positions
        # of the borders are not exact: no error, and a point at the border gets the value at the border or numpy.nan
        arr = np.random.default_rng(6).uniform(1, 100, (30, 21, 19))
        img = sitk.GetImageFromArray(arr)
        img.SetSpacing((0.8064, 4.7484, 1.63))
        img.SetOrigin((197.0, -54.0, 29.756))
        pointCenter = img.TransformContinuousIndexToPhysicalPoint((9.0, 10.0, 14.0))
        extentY = ft.getExtent(img)[1]
        pointA, pointB = (pointCenter[0], extentY[0], pointCenter[2]), (pointCenter[0], extentY[1], pointCenter[2])
        for interpolation in self.interpolations:
            with self.subTest(interpolation=interpolation):
                # points every half of a voxel: the lower border, the voxel center y=0, ..., the voxel center y=20, the upper border
                _, values = ft.getProfilePoints(img, pointA, pointB, spacing=4.7484 / 2, interpolation=interpolation)
                self.assertFalse(np.any(np.isnan(values[1:42])))
                np.testing.assert_allclose(values[1:42:2], arr[14, :, 9], rtol=0, atol=1e-6)
                # the border points and a possible point more beyond the upper border
                valuesBorderLower = [arr[14, 0, 9]] if interpolation == "nearest" else [arr[14, 0, 9], np.nan]
                valuesBorderUpper = [np.nan] if interpolation == "nearest" else [arr[14, 20, 9], np.nan]
                if interpolation == "spline":
                    valuesBorderLower[0], valuesBorderUpper[0] = (img.EvaluateAtContinuousIndex((9.0, index, 14.0), sitk.sitkBSpline3) for index in (-0.5, 20.5))
                self.assertTrue(np.any(np.isclose(values[0], valuesBorderLower, rtol=0, atol=1e-6, equal_nan=True)))
                self.assertTrue(np.any(np.isclose(values[42], valuesBorderUpper, rtol=0, atol=1e-6, equal_nan=True)))
                self.assertTrue(np.all(np.isnan(values[43:])))

    def test_getProfilePoints_4D(self):
        img, arr = _img4D()
        for interpolation in ("nearest", "linear"):
            with self.subTest(interpolation=interpolation):
                # along X through the voxel centers y=1, z=2, t=1 -> the voxel values
                pointA, pointB = img.TransformContinuousIndexToPhysicalPoint((0.0, 1.0, 2.0, 1.0)), img.TransformContinuousIndexToPhysicalPoint((4.0, 1.0, 2.0, 1.0))
                _, values = ft.getProfilePoints(img, pointA, pointB, spacing=2, interpolation=interpolation)
                np.testing.assert_array_equal(values, arr[1, 2, 1, :])
                # along X from two voxels before the image to two voxels behind it -> numpy.nan outside the image
                pointA, pointB = img.TransformContinuousIndexToPhysicalPoint((-2.0, 1.0, 2.0, 1.0)), img.TransformContinuousIndexToPhysicalPoint((6.0, 1.0, 2.0, 1.0))
                _, values = ft.getProfilePoints(img, pointA, pointB, spacing=2, interpolation=interpolation)
                np.testing.assert_array_equal(values, [np.nan] * 2 + arr[1, 2, 1, :].tolist() + [np.nan] * 2)
        # along T through the voxel center x=3, y=1, z=2, every half of a voxel -> the linear interpolation between the two voxels
        pointA, pointB = img.TransformContinuousIndexToPhysicalPoint((3.0, 1.0, 2.0, 0.0)), img.TransformContinuousIndexToPhysicalPoint((3.0, 1.0, 2.0, 1.0))
        _, values = ft.getProfilePoints(img, pointA, pointB, spacing=2.5, interpolation="linear")
        np.testing.assert_allclose(values, [arr[0, 2, 1, 3], (arr[0, 2, 1, 3] + arr[1, 2, 1, 3]) / 2, arr[1, 2, 1, 3]], rtol=1e-12)

    def test_getProfilePoints_4D_nearestHalfway(self):
        # along X through y halfway (1|2), z halfway (0|1) and t halfway (0|1) -> the row y=2, z=1, t=1
        img, arr = _img4D()
        for noise in (0, 1e-12, -1e-12):
            with self.subTest(noise=noise):
                pointA = np.array(img.TransformContinuousIndexToPhysicalPoint((0.0, 1.5, 0.5, 0.5))) + noise
                pointB = np.array(img.TransformContinuousIndexToPhysicalPoint((4.0, 1.5, 0.5, 0.5))) + noise
                _, values = ft.getProfilePoints(img, pointA, pointB, spacing=2, interpolation="nearest")
                np.testing.assert_array_equal(values, arr[1, 1, 2, :])

    def test_getProfilePoints_4D_spline(self):
        # the spline interpolation is not available for 4D images
        img, _ = _img4D()
        pointA, pointB = img.TransformContinuousIndexToPhysicalPoint((0.0, 1.0, 2.0, 1.0)), img.TransformContinuousIndexToPhysicalPoint((4.0, 1.0, 2.0, 1.0))
        with self.assertRaises(ValueError):
            ft.getProfilePoints(img, pointA, pointB, spacing=2, interpolation="spline")


if __name__ == '__main__':
    unittest.main()
