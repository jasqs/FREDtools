import unittest
import SimpleITK as sitk
import numpy as np

import fredtools as ft


class test_getExtent(unittest.TestCase):
    def setUp(self):
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0])
        self.img2D = ft.createImg([10, 10], spacing=[1.0, 1.0])
        self.img3D_custom = ft.createImg([10, 10, 10], spacing=[2.0, 2.0, 2.0], origin=[-5.0, -5.0, -5.0])
        self.img2D_custom = ft.createImg([10, 10], spacing=[2.0, 2.0], origin=[-5.0, -5.0])
        self.img4D = sitk.Image([4, 5, 6, 7], sitk.sitkFloat32)

    def test_getExtent_identity_direction_3D(self):
        expected_extent = ((0.0, 10.0), (0.0, 10.0), (0.0, 10.0))
        extent = ft.getExtent(self.img3D, displayInfo=True)
        self.assertEqual(extent, expected_extent)

    def test_getExtent_non_identity_direction_3D(self):
        self.img3D = sitk.Flip(self.img3D, flipAxes=[True, True, False])
        expected_extent = ((10.0, 0.0), (10.0, 0.0), (0.0, 10.0))
        extent = ft.getExtent(self.img3D, displayInfo=True)
        self.assertEqual(extent, expected_extent)

    def test_getExtent_identity_direction_2D(self):
        expected_extent = ((0.0, 10.0), (0.0, 10.0))
        extent = ft.getExtent(self.img2D, displayInfo=True)
        self.assertEqual(extent, expected_extent)

    def test_getExtent_non_identity_direction_2D(self):
        self.img2D = sitk.Flip(self.img2D, flipAxes=[True, True])
        expected_extent = ((10.0, 0.0), (10.0, 0.0))
        extent = ft.getExtent(self.img2D, displayInfo=True)
        self.assertEqual(extent, expected_extent)

    def test_getExtent_custom_spacing_origin_3D(self):
        expected_extent = ((-6.0, 14.0), (-6.0, 14.0), (-6.0, 14.0))
        extent = ft.getExtent(self.img3D_custom, displayInfo=True)
        self.assertEqual(extent, expected_extent)

    def test_getExtent_custom_spacing_origin_2D(self):
        expected_extent = ((-6.0, 14.0), (-6.0, 14.0))
        extent = ft.getExtent(self.img2D_custom, displayInfo=True)
        self.assertEqual(extent, expected_extent)

    def test_getExtent_4D(self):
        expected_extent = ((-0.5, 3.5), (-0.5, 4.5), (-0.5, 5.5), (-0.5, 6.5))
        extent = ft.getExtent(self.img4D, displayInfo=True)
        self.assertEqual(extent, expected_extent)

    def test_getExtent_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.getExtent(ft.arr(self.img3D))  # type: ignore


class test_getSize(unittest.TestCase):
    def setUp(self):
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img2D = ft.createImg([10, 10], spacing=[1.0, 1.0], origin=[0.0, 0.0])
        self.img3D_custom = ft.createImg([10, 10, 10], spacing=[2.0, 2.0, 2.0], origin=[-5.0, -5.0, -5.0])
        self.img2D_custom = ft.createImg([10, 10], spacing=[2.0, 2.0], origin=[-5.0, -5.0])
        self.img4D = sitk.Image([4, 5, 6, 7], sitk.sitkFloat32)

    def test_getSize_identity_3D(self):
        expected_size = (10.0, 10.0, 10.0)
        size = ft.getSize(self.img3D, displayInfo=True)
        self.assertEqual(size, expected_size)

    def test_getSize_non_identity_3D(self):
        self.img3D = sitk.Flip(self.img3D, flipAxes=[True, True, False])
        expected_size = (10.0, 10.0, 10.0)
        size = ft.getSize(self.img3D, displayInfo=True)
        self.assertEqual(size, expected_size)

    def test_getSize_identity_2D(self):
        expected_size = (10.0, 10.0)
        size = ft.getSize(self.img2D, displayInfo=True)
        self.assertEqual(size, expected_size)

    def test_getSize_non_identity_2D(self):
        self.img2D = sitk.Flip(self.img2D, flipAxes=[True, True])
        expected_size = (10.0, 10.0)
        size = ft.getSize(self.img2D, displayInfo=True)
        self.assertEqual(size, expected_size)

    def test_getSize_custom_spacing_origin_3D(self):
        expected_size = (20.0, 20.0, 20.0)
        size = ft.getSize(self.img3D_custom, displayInfo=True)
        self.assertEqual(size, expected_size)

    def test_getSize_custom_spacing_origin_2D(self):
        expected_size = (20.0, 20.0)
        size = ft.getSize(self.img2D_custom, displayInfo=True)
        self.assertEqual(size, expected_size)

    def test_getSize_4D(self):
        expected_size = (4.0, 5.0, 6.0, 7.0)
        size = ft.getSize(self.img4D, displayInfo=True)
        self.assertEqual(size, expected_size)

    def test_getSize_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.getSize(ft.arr(self.img3D))  # type: ignore


class test_getImageCenter(unittest.TestCase):
    def setUp(self):
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img3D_custom = ft.createImg([10, 10, 10], spacing=[4.0, 2.0, 1.5], centered=True)
        self.img2D = ft.createImg([10, 10], spacing=[1.0, 1.0], origin=[0.0, 0.0])
        self.img2D_custom = ft.createImg([10, 10], spacing=[2.0, 2.0], centered=True)
        self.img4D = sitk.Image([4, 5, 6, 7], sitk.sitkFloat32)

    def test_getImageCenter_3D(self):
        expected_center = (4.5, 4.5, 4.5)
        center = ft.getImageCenter(self.img3D, displayInfo=True)
        self.assertEqual(center, expected_center)

    def test_getImageCenter_custom_spacing_origin_3D(self):
        expected_center = (0.0, 0.0, 0.0)
        center = ft.getImageCenter(self.img3D_custom, displayInfo=True)
        self.assertEqual(center, expected_center)

    def test_getImageCenter_non_identity_3D(self):
        self.img3D = sitk.Flip(self.img3D, flipAxes=[True, True, False])
        expected_center = (4.5, 4.5, 4.5)
        center = ft.getImageCenter(self.img3D, displayInfo=True)
        self.assertEqual(center, expected_center)

    def test_getImageCenter_2D(self):
        expected_center = (4.5, 4.5)
        center = ft.getImageCenter(self.img2D, displayInfo=True)
        self.assertEqual(center, expected_center)

    def test_getImageCenter_custom_spacing_origin_2D(self):
        expected_center = (0.0, 0.0)
        center = ft.getImageCenter(self.img2D_custom, displayInfo=True)
        self.assertEqual(center, expected_center)

    def test_getImageCenter_non_identity_2D(self):
        self.img2D = sitk.Flip(self.img2D, flipAxes=[True, True])
        expected_center = (4.5, 4.5)
        center = ft.getImageCenter(self.img2D, displayInfo=True)
        self.assertEqual(center, expected_center)

    def test_getImageCenter_4D(self):
        expected_center = (1.5, 2.0, 2.5, 3.0)
        center = ft.getImageCenter(self.img4D, displayInfo=True)
        self.assertEqual(center, expected_center)

    def test_getImageCenter_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.getImageCenter(ft.arr(self.img3D))  # type: ignore


class test_getMassCenter(unittest.TestCase):
    def setUp(self):
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0])
        self.img3D[5, 5, 5] = 1.0
        self.img3D_custom = ft.createImg([10, 10, 10], spacing=[2.0, 3.0, 1.5], centered=True)
        self.img3D_custom[5, 5, 5] = 1.0
        self.img2D = ft.createImg([10, 10], spacing=[1.0, 1.0])
        self.img2D[5, 5] = 1.0
        self.img2D_custom = ft.createImg([10, 10], spacing=[2.0, 2.0], centered=True)
        self.img2D_custom[5, 5] = 1.0
        self.img3D_vector = ft.createImg([10, 10, 10], components=7, spacing=[1.0, 1.0, 1.0])
        self.img3D_vector[5, 5, 5] = [1, 2, 3, 4, 5, 6, 7]
        self.img3D_zeros = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img3D_nan = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img3D_nan[5, 5, 5] = 1.0
        self.img3D_nan[0, 0, 0] = float("nan")

    def test_getMassCenter_3D(self):
        expected_center = (5.5, 5.5, 5.5)
        center = ft.getMassCenter(self.img3D, displayInfo=True)
        self.assertEqual(center, expected_center)

    def test_getMassCenter_custom_spacing_origin_3D(self):
        expected_center = (1.0, 1.5, 0.75)
        center = ft.getMassCenter(self.img3D_custom, displayInfo=True)
        self.assertEqual(center, expected_center)

    def test_getMassCenter_non_identity_3D(self):
        self.img3D = sitk.Flip(self.img3D, flipAxes=[True, True, False])
        expected_center = (5.5, 5.5, 5.5)
        center = ft.getMassCenter(self.img3D, displayInfo=True)
        self.assertEqual(center, expected_center)

    def test_getMassCenter_2D(self):
        expected_center = (5.5, 5.5)
        center = ft.getMassCenter(self.img2D, displayInfo=True)
        self.assertEqual(center, expected_center)

    def test_getMassCenter_custom_spacing_origin_2D(self):
        expected_center = (1.0, 1.0)
        center = ft.getMassCenter(self.img2D_custom, displayInfo=True)
        self.assertEqual(center, expected_center)

    def test_getMassCenter_non_identity_2D(self):
        self.img2D = sitk.Flip(self.img2D, flipAxes=[True, True])
        expected_center = (5.5, 5.5)
        center = ft.getMassCenter(self.img2D, displayInfo=True)
        self.assertEqual(center, expected_center)

    def test_getMassCenter_vector_image(self):
        expected_center = (5.5, 5.5, 5.5)
        center = ft.getMassCenter(self.img3D_vector, displayInfo=True)
        self.assertEqual(center, expected_center)

    def test_getMassCenter_zeros(self):
        center = ft.getMassCenter(self.img3D_zeros, displayInfo=True)
        self.assertEqual(center, ft.getImageCenter(self.img3D_zeros))

    def test_getMassCenter_NaN(self):
        expected_center = (5.0, 5.0, 5.0)
        center = ft.getMassCenter(self.img3D_nan, displayInfo=True)
        self.assertEqual(center, expected_center)

    def test_getMassCenter_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.getMassCenter(ft.arr(self.img3D))  # type: ignore


class test_getMaxPosition(unittest.TestCase):
    def setUp(self):
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img3D[5, 5, 5] = 1.0
        self.img3D_custom = ft.createImg([10, 10, 10], spacing=[2.0, 2.0, 2.0], centered=True)
        self.img3D_custom[5, 5, 5] = 1.0
        self.img2D = ft.createImg([10, 10], spacing=[1.0, 1.0], origin=[0.0, 0.0])
        self.img2D[3, 4] = 1.0
        self.img3D_twoMaxima = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img3D_twoMaxima[2, 2, 2] = 1.0
        self.img3D_twoMaxima[7, 7, 7] = 1.0

    def test_getMaxPosition(self):
        expected_position = (5.0, 5.0, 5.0)
        position = ft.getMaxPosition(self.img3D, displayInfo=True)
        self.assertEqual(position, expected_position)

    def test_getMaxPosition_custom_spacing_origin(self):
        expected_position = (1.0, 1.0, 1.0)
        position = ft.getMaxPosition(self.img3D_custom, displayInfo=True)
        self.assertEqual(position, expected_position)

    def test_getMaxPosition_2D(self):
        expected_position = (3.0, 4.0)
        position = ft.getMaxPosition(self.img2D, displayInfo=True)
        self.assertEqual(position, expected_position)

    def test_getMaxPosition_multiple_maxima(self):
        expected_position = (2.0, 2.0, 2.0)
        with self.assertLogs(ft.ImgAnalyse.imgAnalyse._logger, level="WARNING"):
            position = ft.getMaxPosition(self.img3D_twoMaxima)
        self.assertEqual(position, expected_position)

    def test_getMaxPosition_exact(self):
        # the position in double precision (100.1 + 0.1 is 100.19999999999999, not 100.2 as in single precision)
        img = ft.createImg([5, 3, 3], spacing=[0.1, 1.0, 1.0], origin=[100.1, 0.0, 0.0])
        img[1, 0, 0] = 1.0
        position = ft.getMaxPosition(img)
        self.assertEqual(position, (100.19999999999999, 0.0, 0.0))
        self.assertEqual(position, img.TransformIndexToPhysicalPoint([1, 0, 0]))

    def test_getMaxPosition_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.getMaxPosition(ft.arr(self.img3D))  # type: ignore


class test_getMinPosition(unittest.TestCase):
    def setUp(self):
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img3D[5, 5, 5] = -1.0
        self.img3D_custom = ft.createImg([10, 10, 10], spacing=[2.0, 2.0, 2.0], centered=True)
        self.img3D_custom[5, 5, 5] = -1.0
        self.img2D = ft.createImg([10, 10], spacing=[1.0, 1.0], origin=[0.0, 0.0])
        self.img2D[3, 4] = -1.0
        self.img3D_uniform = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])

    def test_getMinPosition(self):
        expected_position = (5.0, 5.0, 5.0)
        position = ft.getMinPosition(self.img3D, displayInfo=True)
        self.assertEqual(position, expected_position)

    def test_getMinPosition_custom_spacing_origin(self):
        expected_position = (1.0, 1.0, 1.0)
        position = ft.getMinPosition(self.img3D_custom, displayInfo=True)
        self.assertEqual(position, expected_position)

    def test_getMinPosition_2D(self):
        expected_position = (3.0, 4.0)
        position = ft.getMinPosition(self.img2D, displayInfo=True)
        self.assertEqual(position, expected_position)

    def test_getMinPosition_multiple_minima(self):
        expected_position = (0.0, 0.0, 0.0)
        with self.assertLogs(ft.ImgAnalyse.imgAnalyse._logger, level="WARNING"):
            position = ft.getMinPosition(self.img3D_uniform)
        self.assertEqual(position, expected_position)

    def test_getMinPosition_exact(self):
        # the position in double precision (100.1 + 0.1 is 100.19999999999999, not 100.2 as in single precision)
        img = ft.createImg([5, 3, 3], spacing=[0.1, 1.0, 1.0], origin=[100.1, 0.0, 0.0])
        img[1, 0, 0] = -1.0
        position = ft.getMinPosition(img)
        self.assertEqual(position, (100.19999999999999, 0.0, 0.0))
        self.assertEqual(position, img.TransformIndexToPhysicalPoint([1, 0, 0]))

    def test_getMinPosition_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.getMinPosition(ft.arr(self.img3D))  # type: ignore


class test_getVoxelCenters(unittest.TestCase):
    def setUp(self):
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img2D = ft.createImg([10, 10], spacing=[1.0, 1.0], origin=[0.0, 0.0])
        self.img3D_custom = ft.createImg([10, 10, 10], spacing=[2.0, 2.0, 2.0], origin=[-5.0, -5.0, -5.0])
        self.img4D = sitk.Image([4, 5, 6, 7], sitk.sitkFloat32)

    def test_getVoxelCenters_3D(self):
        expected_centers = (tuple(np.linspace(0.0, 9.0, 10)),
                            tuple(np.linspace(0.0, 9.0, 10)),
                            tuple(np.linspace(0.0, 9.0, 10)))
        centers = ft.getVoxelCenters(self.img3D, displayInfo=True)
        self.assertEqual(centers, expected_centers)

    def test_getVoxelCenters_2D(self):
        expected_centers = (tuple(np.linspace(0.0, 9.0, 10)),
                            tuple(np.linspace(0.0, 9.0, 10)))
        centers = ft.getVoxelCenters(self.img2D, displayInfo=True)
        self.assertEqual(centers, expected_centers)

    def test_getVoxelCenters_custom_spacing_origin(self):
        expected_centers = (tuple(np.linspace(-5.0, 13.0, 10)),
                            tuple(np.linspace(-5.0, 13.0, 10)),
                            tuple(np.linspace(-5.0, 13.0, 10)))
        centers = ft.getVoxelCenters(self.img3D_custom, displayInfo=True)
        self.assertEqual(centers, expected_centers)

    def test_getVoxelCenters_4D(self):
        centers = ft.getVoxelCenters(self.img4D, displayInfo=True)
        self.assertEqual([len(centersAxis) for centersAxis in centers], [4, 5, 6, 7])
        self.assertEqual(centers[3], tuple(np.linspace(0.0, 6.0, 7)))

    def test_getVoxelCenters_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.getVoxelCenters(ft.arr(self.img3D))  # type: ignore


class test_getVoxelEdges(unittest.TestCase):
    def setUp(self):
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img2D = ft.createImg([10, 10], spacing=[1.0, 2.0], origin=[0.0, 0.0])
        self.img3D_custom = ft.createImg([10, 10, 10], spacing=[2.0, 2.0, 2.0], origin=[-5.0, -5.0, -5.0])
        self.img4D = sitk.Image([4, 5, 6, 7], sitk.sitkFloat32)

    def test_getVoxelEdges(self):
        expected_edges = (tuple(np.linspace(-0.5, 9.5, 11)),
                          tuple(np.linspace(-0.5, 9.5, 11)),
                          tuple(np.linspace(-0.5, 9.5, 11)))
        edges = ft.getVoxelEdges(self.img3D, displayInfo=True)
        self.assertEqual(edges, expected_edges)

    def test_getVoxelEdges_2D(self):
        expected_edges = (tuple(np.linspace(-0.5, 9.5, 11)),
                          tuple(np.linspace(-1.0, 19.0, 11)))
        edges = ft.getVoxelEdges(self.img2D, displayInfo=True)
        self.assertEqual(edges, expected_edges)

    def test_getVoxelEdges_custom_spacing_origin(self):
        expected_edges = (tuple(np.linspace(-6.0, 14.0, 11)),
                          tuple(np.linspace(-6.0, 14.0, 11)),
                          tuple(np.linspace(-6.0, 14.0, 11)))
        edges = ft.getVoxelEdges(self.img3D_custom, displayInfo=True)
        self.assertEqual(edges, expected_edges)

    def test_getVoxelEdges_4D(self):
        edges = ft.getVoxelEdges(self.img4D, displayInfo=True)
        self.assertEqual([len(edgesAxis) for edgesAxis in edges], [5, 6, 7, 8])
        self.assertEqual(edges[3], tuple(np.linspace(-0.5, 6.5, 8)))

    def test_getVoxelEdges_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.getVoxelEdges(ft.arr(self.img3D))  # type: ignore


class test_getVoxelPhysicalPoints(unittest.TestCase):
    def setUp(self):
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img2D = ft.createImg([10, 10], spacing=[1.0, 1.0], origin=[0.0, 0.0])
        self.imgSmall = ft.createImg([2, 2, 2], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.imgMask = ft.createEllipseMask(self.img3D, point=[5, 5, 5], radii=[2, 2, 2])

    def test_getVoxelPhysicalPoints(self):
        points = np.array(ft.getVoxelPhysicalPoints(self.img3D, displayInfo=True))
        self.assertEqual(points.shape, (1000, 3))

    def test_getVoxelPhysicalPoints_2D(self):
        points = np.array(ft.getVoxelPhysicalPoints(self.img2D, displayInfo=True))
        self.assertEqual(points.shape, (100, 2))

    def test_getVoxelPhysicalPoints_values(self):
        points = np.array(ft.getVoxelPhysicalPoints(self.imgSmall))
        expected_points = {(x, y, z) for x in [0.0, 1.0] for y in [0.0, 1.0] for z in [0.0, 1.0]}
        self.assertEqual({tuple(point) for point in points.tolist()}, expected_points)

    def test_getVoxelPhysicalPoints_insideMask(self):
        points = np.array(ft.getVoxelPhysicalPoints(self.imgMask, insideMask=True, displayInfo=True))
        self.assertEqual(points.shape, (int(ft.getStatistics(self.imgMask).GetSum()), 3))
        self.assertTrue(np.all(points >= 3.0) and np.all(points <= 7.0))

    def test_getVoxelPhysicalPoints_dtype(self):
        for imgName, img, insideMask in [("3D", self.img3D, False), ("2D", self.img2D, False), ("mask", self.imgMask, True)]:
            with self.subTest(img=imgName):
                self.assertEqual(ft.getVoxelPhysicalPoints(img, insideMask=insideMask).dtype, np.float64)

    def test_getVoxelPhysicalPoints_rotated(self):
        from scipy.spatial.transform import Rotation
        img = ft.createImg([7, 6, 5], spacing=[0.1, 0.3, 1.1], origin=[100.1, -3.3, 7.7])
        img.SetDirection(Rotation.from_euler("xyz", [20, -35, 50], degrees=True).as_matrix().flatten())
        points = ft.getVoxelPhysicalPoints(img)
        # the same positions as TransformIndexToPhysicalPoint (bit-identical), with x fastest
        expectedPoints = np.array([img.TransformIndexToPhysicalPoint([i, j, k]) for k in range(5) for j in range(6) for i in range(7)])
        self.assertTrue(np.array_equal(points, expectedPoints))

    def test_getVoxelPhysicalPoints_insideMask_invalid_mask(self):
        with self.assertRaises(TypeError):
            ft.getVoxelPhysicalPoints(self.img3D, insideMask=True)

    def test_getVoxelPhysicalPoints_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.getVoxelPhysicalPoints(ft.arr(self.img3D))  # type: ignore


class test_getVoxelCentersGrid(unittest.TestCase):
    def setUp(self):
        from scipy.spatial.transform import Rotation
        self.img2D = ft.createImg([4, 3], spacing=[2.0, 5.0], origin=[10.0, 100.0])
        self.img3D = ft.createImg([7, 6, 5], spacing=[0.1, 0.3, 1.1], origin=[100.1, -3.3, 7.7])
        self.img4D = sitk.Image([4, 5, 6, 7], sitk.sitkFloat32)
        self.img4D.SetSpacing([0.5, 2.0, 3.0, 4.0])
        self.img4D.SetOrigin([-1.0, 2.5, 0.0, 10.0])
        # rotated by 90 degrees (exact zeros in the direction), by oblique angles and with flipped axes
        self.img2DRotated90 = sitk.Image(self.img2D)
        self.img2DRotated90.SetDirection([0.0, -1.0, 1.0, 0.0])
        self.img2DOblique = sitk.Image(self.img2D)
        self.img2DOblique.SetDirection([np.cos(np.deg2rad(30)), -np.sin(np.deg2rad(30)), np.sin(np.deg2rad(30)), np.cos(np.deg2rad(30))])
        self.img3DRotated90 = sitk.Image(self.img3D)
        self.img3DRotated90.SetDirection([0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        self.img3DOblique = sitk.Image(self.img3D)
        self.img3DOblique.SetDirection(Rotation.from_euler("xyz", [20, -35, 50], degrees=True).as_matrix().flatten())
        self.img3DFlipped = sitk.Image(self.img3D)
        self.img3DFlipped.SetDirection([-1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0])
        self.imgsRotated = {"2D rotated by 90 deg": self.img2DRotated90, "2D oblique": self.img2DOblique,
                            "3D rotated by 90 deg": self.img3DRotated90, "3D oblique": self.img3DOblique, "3D flipped": self.img3DFlipped}
        self.imgsAll = {"2D": self.img2D, "3D": self.img3D, **self.imgsRotated}

    @staticmethod
    def _voxelPhysicalPointsGrid(img):
        """Positions from getVoxelPhysicalPoints (ordered with x fastest), as one array of the numpy shape of the image for each coordinate."""
        points = ft.getVoxelPhysicalPoints(img)
        return [points[:, axis].reshape(img.GetSize()[::-1]) for axis in range(img.GetDimension())]

    def _assertPositionsAlmostEqual(self, positions, positionsExpected):
        """Compare positions with positions calculated by SimpleITK. They are calculated with the same formula, but the result of SimpleITK
        can differ in the last digit, depending on the platform (e.g. on Apple Silicon a multiplication and an addition are rounded once)."""
        np.testing.assert_allclose(positions, positionsExpected, rtol=0, atol=1E-12)

    def test_getVoxelCentersGrid_values_2D(self):
        X, Y = ft.getVoxelCentersGrid(self.img2D, displayInfo=True)
        self.assertTrue(np.array_equal(X, [[10.0, 12.0, 14.0, 16.0]] * 3))
        self.assertTrue(np.array_equal(Y, [[100.0] * 4, [105.0] * 4, [110.0] * 4]))

    def test_getVoxelCentersGrid_shape_dtype(self):
        for imgName, img in {**self.imgsAll, "4D": self.img4D}.items():
            with self.subTest(img=imgName):
                voxelCenters = ft.getVoxelCentersGrid(img, displayInfo=True)
                self.assertIsInstance(voxelCenters, tuple)
                self.assertEqual(len(voxelCenters), img.GetDimension())
                for voxelCentersAxis in voxelCenters:
                    self.assertIsInstance(voxelCentersAxis, np.ndarray)
                    self.assertEqual(voxelCentersAxis.shape, img.GetSize()[::-1])
                    self.assertEqual(voxelCentersAxis.dtype, np.float64)

    def test_getVoxelCentersGrid_formula(self):
        # exactly the positions of the formula origin + direction * spacing * index, summed in the order of the index axes
        for imgName, img in {**self.imgsAll, "4D": self.img4D}.items():
            with self.subTest(img=imgName):
                dim = img.GetDimension()
                indexToPhysicalPoint = np.array(img.GetDirection()).reshape(dim, dim) * np.array(img.GetSpacing())
                voxelIndices = np.indices(img.GetSize()[::-1], dtype=np.float64)[::-1]
                for axis, voxelCentersAxis in enumerate(ft.getVoxelCentersGrid(img)):
                    expectedAxis = img.GetOrigin()[axis]
                    for indexAxis in range(dim):
                        expectedAxis = expectedAxis + indexToPhysicalPoint[axis, indexAxis] * voxelIndices[indexAxis]
                    self.assertTrue(np.array_equal(voxelCentersAxis, expectedAxis))

    def test_getVoxelCentersGrid_equal_getVoxelPhysicalPoints(self):
        # the same positions, also for the rotated images
        for imgName, img in self.imgsAll.items():
            with self.subTest(img=imgName):
                voxelCenters = ft.getVoxelCentersGrid(img)
                for voxelCentersAxis, expectedAxis in zip(voxelCenters, self._voxelPhysicalPointsGrid(img)):
                    self._assertPositionsAlmostEqual(voxelCentersAxis, expectedAxis)

    def test_getVoxelCentersGrid_equal_TransformIndexToPhysicalPoint(self):
        for imgName, img in {**self.imgsAll, "4D": self.img4D}.items():
            with self.subTest(img=imgName):
                voxelCenters = ft.getVoxelCentersGrid(img)
                for index in np.ndindex(*img.GetSize()):
                    point = [float(voxelCentersAxis[index[::-1]]) for voxelCentersAxis in voxelCenters]
                    self._assertPositionsAlmostEqual(point, img.TransformIndexToPhysicalPoint([int(i) for i in index]))

    def test_getVoxelCentersGrid_equal_getVoxelCenters(self):
        # for the images which are not rotated, each coordinate changes only along its axis
        for imgName, img in {"2D": self.img2D, "3D": self.img3D, "4D": self.img4D}.items():
            with self.subTest(img=imgName):
                voxelCenters = ft.getVoxelCentersGrid(img)
                expectedGrid = np.meshgrid(*ft.getVoxelCenters(img)[::-1], indexing="ij")[::-1]
                for voxelCentersAxis, expectedAxis in zip(voxelCenters, expectedGrid):
                    self._assertPositionsAlmostEqual(voxelCentersAxis, expectedAxis)

    def test_getVoxelCentersGrid_readonly(self):
        for imgName, img in self.imgsAll.items():
            with self.subTest(img=imgName):
                for voxelCentersAxis in ft.getVoxelCentersGrid(img):
                    self.assertFalse(voxelCentersAxis.flags.writeable)
                    with self.assertRaises(ValueError):
                        voxelCentersAxis[...] = 0
                    # a copy can be modified
                    voxelCentersAxisCopy = np.array(voxelCentersAxis)
                    voxelCentersAxisCopy[...] = 0
                    self.assertTrue(np.all(voxelCentersAxisCopy == 0))

    def test_getVoxelCentersGrid_memory(self):
        # for the images with the axes along the coordinate system axes (plain, flipped or with the axes swapped),
        # the arrays are views of a single row of values, and for the oblique images, they are full arrays
        for imgName, img in {"2D": self.img2D, "3D": self.img3D, "3D flipped": self.img3DFlipped, "2D rotated by 90 deg": self.img2DRotated90, "3D rotated by 90 deg": self.img3DRotated90}.items():
            with self.subTest(img=imgName):
                for voxelCentersAxis in ft.getVoxelCentersGrid(img):
                    self.assertIsNotNone(voxelCentersAxis.base)
                    self.assertIn(np.asarray(voxelCentersAxis.base).size, img.GetSize())
        for imgName, img in {"2D oblique": self.img2DOblique, "3D oblique": self.img3DOblique}.items():
            with self.subTest(img=imgName):
                for voxelCentersAxis in ft.getVoxelCentersGrid(img):
                    self.assertEqual(np.asarray(voxelCentersAxis.base).size, int(np.prod(img.GetSize())))

    def test_getVoxelCentersGrid_unity_axes(self):
        # images describing a slice and a profile (axes of a single voxel)
        for imgName, size in {"slice": [7, 1, 5], "profile": [1, 6, 1], "point": [1, 1, 1]}.items():
            with self.subTest(img=imgName):
                img = ft.createImg(size, spacing=[0.1, 0.3, 1.1], origin=[100.1, -3.3, 7.7])
                voxelCenters = ft.getVoxelCentersGrid(img)
                for voxelCentersAxis, expectedAxis in zip(voxelCenters, self._voxelPhysicalPointsGrid(img)):
                    self.assertEqual(voxelCentersAxis.shape, tuple(size[::-1]))
                    self._assertPositionsAlmostEqual(voxelCentersAxis, expectedAxis)

    def test_getVoxelCentersGrid_pixel_types(self):
        # only the frame of reference of the image is used
        expected = ft.getVoxelCentersGrid(self.img3DOblique)
        imgs = {"int16": sitk.Cast(self.img3DOblique, sitk.sitkInt16), "uint8": sitk.Cast(self.img3DOblique, sitk.sitkUInt8),
                "float64": sitk.Cast(self.img3DOblique, sitk.sitkFloat64), "vector": sitk.Compose([self.img3DOblique] * 3)}
        for imgName, img in imgs.items():
            with self.subTest(img=imgName):
                voxelCenters = ft.getVoxelCentersGrid(img)
                self.assertEqual(len(voxelCenters), 3)
                for voxelCentersAxis, expectedAxis in zip(voxelCenters, expected):
                    self.assertTrue(np.array_equal(voxelCentersAxis, expectedAxis))

    def test_getVoxelCentersGrid_with_arr(self):
        # the arrays are aligned with the array of the image values: an image with the values of 3*x - 2*y + z
        for imgName, img in {"3D": self.img3D, "3D oblique": self.img3DOblique}.items():
            with self.subTest(img=imgName):
                imgValues = ft.createImgFromFunction(sitk.Cast(img, sitk.sitkFloat64), lambda x, y, z: 3 * x - 2 * y + z)
                X, Y, Z = ft.getVoxelCentersGrid(imgValues)
                self.assertTrue(np.array_equal(sitk.GetArrayFromImage(imgValues), 3 * X - 2 * Y + Z))
                for index in [(0, 0, 0), (6, 0, 0), (0, 5, 0), (0, 0, 4), (3, 2, 1)]:
                    x, y, z = imgValues.TransformIndexToPhysicalPoint(index)
                    self.assertAlmostEqual(imgValues[index], 3 * x - 2 * y + z, delta=1E-11)

    def test_getVoxelCentersGrid_mask(self):
        # positions of the voxels inside a mask
        for imgName, img in {"3D": ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0]), "3D oblique": self.img3DOblique}.items():
            with self.subTest(img=imgName):
                imgMask = ft.createImgFromFunction(sitk.Cast(img, sitk.sitkUInt8), lambda x, y, z: (x + y + 2 * z) % 3 < 1)
                mask = sitk.GetArrayFromImage(imgMask).astype(bool)
                self.assertTrue(0 < mask.sum() < mask.size)
                points = np.stack([voxelCentersAxis[mask] for voxelCentersAxis in ft.getVoxelCentersGrid(imgMask)], axis=-1)
                pointsExpected = ft.getVoxelPhysicalPoints(imgMask, insideMask=True)
                self.assertEqual(points.shape, pointsExpected.shape)
                self._assertPositionsAlmostEqual(points, pointsExpected)

    def test_getVoxelCentersGrid_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.getVoxelCentersGrid(ft.arr(self.img3D))  # type: ignore
        with self.assertRaises(TypeError):
            ft.getVoxelCentersGrid("img")  # type: ignore


class test_getExtMpl(unittest.TestCase):
    def setUp(self):
        self.img2D = ft.createImg([10, 10], spacing=[1.0, 2.0], centered=True)
        self.img3Dslice = ft.createImg([10, 1, 20], spacing=[1.0, 1.0, 2.0], origin=[0.0, 0.0, 0.0])
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img3Dprofile = ft.createImg([1, 10, 1], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])

    def test_getExtMpl(self):
        expected_extent = (-5.0, 5.0, 10.0, -10.0)
        extent = ft.getExtMpl(self.img2D)
        self.assertEqual(extent, expected_extent)

    def test_getExtMpl_3D_slice(self):
        expected_extent = (-0.5, 9.5, 39.0, -1.0)
        extent = ft.getExtMpl(self.img3Dslice)
        self.assertEqual(extent, expected_extent)

    def test_getExtMpl_invalid_volume(self):
        with self.assertRaises(TypeError):
            ft.getExtMpl(self.img3D)

    def test_getExtMpl_invalid_profile(self):
        with self.assertRaises(TypeError):
            ft.getExtMpl(self.img3Dprofile)

    def test_getExtMpl_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.getExtMpl(ft.arr(self.img2D))  # type: ignore


class test_pos(unittest.TestCase):
    def setUp(self):
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img3Dprofile = ft.createImg([1, 5, 1], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img3Dslice = ft.createImg([10, 1, 20], spacing=[1.0, 1.0, 2.0], origin=[0.0, 0.0, 0.0])
        self.img2D = ft.createImg([10, 10], spacing=[1.0, 1.0], origin=[0.0, 0.0])

    def test_pos(self):
        expected_pos = (tuple(np.linspace(0.0, 9.0, 10)),
                        tuple(np.linspace(0.0, 9.0, 10)),
                        tuple(np.linspace(0.0, 9.0, 10)))
        pos_values = ft.pos(self.img3D)
        self.assertEqual(pos_values, expected_pos)

    def test_pos_profile(self):
        expected_pos = (0.0, 1.0, 2.0, 3.0, 4.0)
        pos_values = ft.pos(self.img3Dprofile)
        self.assertEqual(pos_values, expected_pos)

    def test_pos_slice(self):
        expected_pos = (tuple(np.linspace(0.0, 9.0, 10)),
                        tuple(np.linspace(0.0, 38.0, 20)))
        pos_values = ft.pos(self.img3Dslice)
        self.assertEqual(pos_values, expected_pos)

    def test_pos_2D(self):
        expected_pos = (tuple(np.linspace(0.0, 9.0, 10)),
                        tuple(np.linspace(0.0, 9.0, 10)))
        pos_values = ft.pos(self.img2D)
        self.assertEqual(pos_values, expected_pos)

    def test_pos_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.pos(ft.arr(self.img3D))  # type: ignore


class test_arr(unittest.TestCase):
    def setUp(self):
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img3Dprofile = ft.createImg([1, 5, 1], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img3Dpoint = ft.createImg([1, 1, 1], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img3D_vector = ft.createImg([4, 4, 4], components=3, spacing=[1.0, 1.0, 1.0])

    def test_arr(self):
        array = ft.arr(self.img3D)
        self.assertEqual(array.shape, (10, 10, 10))

    def test_arr_values(self):
        self.img3D[1, 2, 3] = 5.0
        array = ft.arr(self.img3D)
        self.assertEqual(array[3, 2, 1], 5.0)
        self.assertEqual(array.sum(), 5.0)

    def test_arr_profile(self):
        array = ft.arr(self.img3Dprofile)
        self.assertEqual(array.shape, (5,))

    def test_arr_point(self):
        array = ft.arr(self.img3Dpoint)
        self.assertEqual(array.shape, ())

    def test_arr_vector_image(self):
        array = ft.arr(self.img3D_vector)
        self.assertEqual(array.shape, (4, 4, 4, 3))

    def test_arr_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.arr(np.zeros((10, 10, 10)))  # type: ignore


class test_vec(unittest.TestCase):
    def setUp(self):
        self.img3Dprofile = ft.createImg([1, 10, 1], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img2Dprofile = ft.createImg([10, 1], spacing=[1.0, 1.0], origin=[0.0, 0.0])
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])

    def test_vec(self):
        vector = ft.vec(self.img3Dprofile)
        self.assertEqual(vector.shape, (10,))

    def test_vec_values(self):
        self.img3Dprofile[0, 3, 0] = 1.0
        vector = ft.vec(self.img3Dprofile)
        self.assertEqual(vector[3], 1.0)
        self.assertEqual(vector.sum(), 1.0)

    def test_vec_2D(self):
        vector = ft.vec(self.img2Dprofile)
        self.assertEqual(vector.shape, (10,))

    def test_vec_invalid_volume(self):
        with self.assertRaises(TypeError):
            ft.vec(self.img3D)

    def test_vec_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.vec(ft.arr(self.img3Dprofile))  # type: ignore


class test_isPointInside(unittest.TestCase):
    def setUp(self):
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img2D = ft.createImg([10, 10], spacing=[1.0, 1.0], origin=[0.0, 0.0])

    def test_isPointInside(self):
        point = (5.0, 5.0, 5.0)
        self.assertTrue(ft.isPointInside(self.img3D, point, displayInfo=True))

    def test_isPointInside_outside(self):
        point = (20.0, 0.0, 0.0)
        self.assertFalse(ft.isPointInside(self.img3D, point, displayInfo=True))

    def test_isPointInside_border(self):
        self.assertTrue(ft.isPointInside(self.img3D, (-0.5, -0.5, -0.5)))
        self.assertTrue(ft.isPointInside(self.img3D, (9.5, 9.5, 9.5)))
        self.assertFalse(ft.isPointInside(self.img3D, (-0.6, 0.0, 0.0)))

    def test_isPointInside_list_of_points(self):
        points = [[5.0, 5.0, 5.0], [-0.5, 0.0, 0.0], [-0.6, 0.0, 0.0], [9.5, 9.5, 9.5], [20.0, 0.0, 0.0]]
        expected_inside = (True, True, False, True, False)
        self.assertEqual(ft.isPointInside(self.img3D, points, displayInfo=True), expected_inside)
        self.assertEqual(ft.isPointInside(self.img3D, np.array(points)), expected_inside)

    def test_isPointInside_non_identity_direction(self):
        self.img3D = sitk.Flip(self.img3D, flipAxes=[True, False, False])
        self.assertEqual(ft.isPointInside(self.img3D, [[5.0, 5.0, 5.0], [20.0, 0.0, 0.0]]), (True, False))

    def test_isPointInside_2D(self):
        self.assertTrue(ft.isPointInside(self.img2D, (5.0, 5.0)))
        self.assertFalse(ft.isPointInside(self.img2D, (5.0, 20.0)))

    def _imgRotated(self, direction):
        # image of 6x5x4 voxels of 1x2x3 mm, i.e. of 6x10x12 mm along its axes, with a given direction and with the center at [0, 0, 0]
        img = ft.createImg([6, 5, 4], spacing=[1.0, 2.0, 3.0], origin=[0.0, 0.0, 0.0])
        img.SetDirection(direction)
        img.SetOrigin([-x for x in img.TransformContinuousIndexToPhysicalPoint([2.5, 2.0, 1.5])])
        return img

    def test_isPointInside_rotated_90_about_Z(self):
        # the image X axis (6 mm) is along the physical Y and the image Y axis (10 mm) is along the physical X
        img = self._imgRotated((0, -1, 0, 1, 0, 0, 0, 0, 1))
        points = [[4.0, 0.0, 0.0], [0.0, 2.0, 0.0], [4.9, 2.9, 5.9], [-4.9, -2.9, -5.9], [0.0, 4.0, 0.0], [5.1, 0.0, 0.0], [0.0, 3.1, 0.0], [0.0, 0.0, 6.1]]
        self.assertEqual(ft.isPointInside(img, points), (True, True, True, True, False, False, False, False))

    def test_isPointInside_rotated_90_about_X(self):
        # the image Y axis (10 mm) is along the physical Z and the image Z axis (12 mm) is along the physical Y
        img = self._imgRotated((1, 0, 0, 0, 0, -1, 0, 1, 0))
        points = [[0.0, 5.5, 0.0], [0.0, 0.0, 4.5], [2.9, 5.9, 4.9], [0.0, 0.0, 5.5], [0.0, 6.1, 0.0], [3.1, 0.0, 0.0]]
        self.assertEqual(ft.isPointInside(img, points), (True, True, True, False, False, False))

    def test_isPointInside_axes_swapped(self):
        # the image X axis (6 mm) is along the physical Z and the image Z axis (12 mm) is along the physical X
        img = self._imgRotated((0, 0, 1, 0, 1, 0, 1, 0, 0))
        points = [[5.5, 0.0, 0.0], [0.0, 0.0, 2.5], [0.0, 0.0, 3.5], [6.5, 0.0, 0.0]]
        self.assertEqual(ft.isPointInside(img, points), (True, True, False, False))

    def test_isPointInside_rotated_oblique(self):
        # image rotated by 30 degrees about the Z axis, with the points given by the continuous indices of the image
        cos, sin = np.cos(np.deg2rad(30)), np.sin(np.deg2rad(30))
        img = self._imgRotated((cos, -sin, 0, sin, cos, 0, 0, 0, 1))
        indicesInside = [[0, 0, 0], [5.4, 4.4, 3.4], [-0.4, -0.4, -0.4], [2.5, 2.0, 1.5]]
        indicesOutside = [[-0.6, 2, 2], [5.6, 2, 2], [2, -0.6, 2], [2, 4.6, 2], [2, 2, -0.6], [2, 2, 3.6]]
        points = [img.TransformContinuousIndexToPhysicalPoint([float(index) for index in indices]) for indices in indicesInside + indicesOutside]
        self.assertEqual(ft.isPointInside(img, points), (True,) * len(indicesInside) + (False,) * len(indicesOutside))
        # a corner of the box built around the rotated image along the physical axes is outside the image
        corners = np.array([img.TransformContinuousIndexToPhysicalPoint([indexX, indexY, 1.5]) for indexX in (-0.5, 5.5) for indexY in (-0.5, 4.5)])
        self.assertFalse(ft.isPointInside(img, [corners[:, 0].min() + 0.01, corners[:, 1].min() + 0.01, 0.0]))

    def test_isPointInside_rotated_2D(self):
        # the image X axis (from -0.5 to 5.5 mm) is along the physical Y and the image Y axis (10 mm) is along the reversed physical X (from 1 to -9 mm)
        img = ft.createImg([6, 5], spacing=[1.0, 2.0], origin=[0.0, 0.0])
        img.SetDirection((0, -1, 1, 0))
        points = [[-8.0, 5.0], [0.5, 0.0], [5.0, 0.0], [0.0, 6.0], [-9.5, 0.0]]
        self.assertEqual(ft.isPointInside(img, points), (True, True, False, False, False))

    def test_isPointInside_4D(self):
        img = sitk.Image([4, 5, 6, 7], sitk.sitkFloat32)
        points = [[1.0, 1.0, 1.0, 1.0], [3.4, 4.4, 5.4, 6.4], [1.0, 1.0, 1.0, 6.6], [-0.6, 1.0, 1.0, 1.0]]
        self.assertEqual(ft.isPointInside(img, points), (True, True, False, False))

    def test_isPointInside_continuous_index(self):
        # the same answer as from the continuous indices of SimpleITK (the points closer to a border than 1E-6 of a voxel are not compared)
        cos, sin = np.cos(np.deg2rad(30)), np.sin(np.deg2rad(30))
        directions = {"identity": (1, 0, 0, 0, 1, 0, 0, 0, 1),
                      "flipped": (-1, 0, 0, 0, 1, 0, 0, 0, -1),
                      "rotated by 90 degrees": (0, -1, 0, 1, 0, 0, 0, 0, 1),
                      "rotated by 30 degrees": (cos, -sin, 0, sin, cos, 0, 0, 0, 1)}
        points = np.random.default_rng(0).uniform(-9, 9, size=(2000, 3))
        for name, direction in directions.items():
            with self.subTest(direction=name):
                img = self._imgRotated(direction)
                size = np.array(img.GetSize())
                indices = np.array(ft.transformPhysicalPointToContinuousIndex(img, points))
                isInsideExpected = np.all((indices >= -0.5) & (indices <= size - 0.5), axis=1)
                isNotAtBorder = np.all((np.abs(indices + 0.5) > 1e-6) & (np.abs(indices - size + 0.5) > 1e-6), axis=1)
                isInside = np.array(ft.isPointInside(img, points))
                np.testing.assert_array_equal(isInside[isNotAtBorder], isInsideExpected[isNotAtBorder])
                # the points are both inside and outside the image
                self.assertTrue(0 < isInsideExpected.sum() < isInsideExpected.size)

    def test_isPointInside_invalid_point(self):
        for point in [(5.0, 5.0), (5.0, 5.0, 5.0, 5.0), 5.0, np.zeros((2, 2, 3))]:
            with self.subTest(point=point):
                with self.assertRaises(ValueError):
                    ft.isPointInside(self.img3D, point)  # type: ignore

    def test_isPointInside_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.isPointInside(ft.arr(self.img3D), (5.0, 5.0, 5.0))  # type: ignore


class test_getStatistics(unittest.TestCase):
    def setUp(self):
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img2D = ft.createImg([10, 10], spacing=[1.0, 1.0], origin=[0.0, 0.0])
        self.img3D_vector = ft.createImg([4, 4, 4], components=3, spacing=[1.0, 1.0, 1.0])
        self.img3D_vector[1, 1, 1] = [1, 2, 3]

    def test_getStatistics(self):
        stats = ft.getStatistics(self.img3D, displayInfo=True)
        self.assertEqual(stats.GetMean(), 0.0)

    def test_getStatistics_values(self):
        self.img3D[5, 5, 5] = 2.0
        stats = ft.getStatistics(self.img3D, displayInfo=True)
        self.assertEqual(stats.GetSum(), 2.0)
        self.assertEqual(stats.GetMaximum(), 2.0)
        self.assertEqual(stats.GetMinimum(), 0.0)
        self.assertAlmostEqual(stats.GetMean(), 0.002)

    def test_getStatistics_2D(self):
        self.img2D[3, 4] = 1.0
        stats = ft.getStatistics(self.img2D, displayInfo=True)
        self.assertEqual(stats.GetSum(), 1.0)
        self.assertEqual(stats.GetMaximum(), 1.0)

    def test_getStatistics_vector_image(self):
        with self.assertLogs(ft.ImgAnalyse.imgAnalyse._logger, level="WARNING"):
            stats = ft.getStatistics(self.img3D_vector)
        self.assertEqual(stats.GetSum(), 6.0)
        self.assertEqual(stats.GetMaximum(), 6.0)

    def test_getStatistics_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.getStatistics(ft.arr(self.img3D))  # type: ignore


class test_getIntegral(unittest.TestCase):
    def setUp(self):
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 2.0, 3.0], origin=[0.0, 0.0, 0.0]) + 2.0
        self.img2D = ft.createImg([10, 10], spacing=[1.0, 2.0], origin=[0.0, 0.0]) + 1.0
        self.img3D_zeros = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img3D_vector = ft.createImg([4, 4, 4], components=3, spacing=[1.0, 1.0, 1.0])
        self.img3D_vector[1, 1, 1] = [1, 2, 3]

    def test_getIntegral(self):
        integral = ft.getIntegral(self.img3D, displayInfo=True)
        self.assertIsInstance(integral, float)
        self.assertAlmostEqual(integral, 2.0 * 1000 * 6.0)

    def test_getIntegral_2D(self):
        integral = ft.getIntegral(self.img2D, displayInfo=True)
        self.assertAlmostEqual(integral, 1.0 * 100 * 2.0)

    def test_getIntegral_zeros(self):
        self.assertEqual(ft.getIntegral(self.img3D_zeros), 0.0)

    def test_getIntegral_vector_image(self):
        with self.assertLogs(ft.ImgAnalyse.imgAnalyse._logger, level="WARNING"):
            integral = ft.getIntegral(self.img3D_vector)
        self.assertAlmostEqual(integral, 6.0)

    def test_getIntegral_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.getIntegral(ft.arr(self.img3D))  # type: ignore


class test_getStructVolume(unittest.TestCase):
    def setUp(self):
        # voxel volume 1.0 * 2.0 * 0.5 = 1 mm3; the box edges fall half-way between the voxel centers,
        # so the box covers exactly 10 x 4 x 8 = 320 voxels whatever the boundary rule
        self.img3D = ft.createImg([20, 20, 20], spacing=[1.0, 2.0, 0.5], origin=[0.0, 0.0, 0.0])
        self.maskBinary = ft.createBoxMask(self.img3D, point=[10.5, 21.0, 5.25], size=[10.0, 8.0, 4.0])
        self.maskFloating = sitk.Cast(self.maskBinary, sitk.sitkFloat32) * 0.5
        self.maskEmpty = sitk.Cast(self.img3D, sitk.sitkUInt8)
        self.maskBrain = ft.readMHD("unittests/testData/INMImages/roiBrain.mhd")  # UInt8, 471295 voxels of 1.5 mm
        self.imgCTlike = sitk.Cast(ft.createImg([10, 10, 10]) - 1000, sitk.sitkInt16)
        self.imgDoseLike = ft.createImg([10, 10, 10]) + 2.0
        self.img3D_vector = ft.createImg([4, 4, 4], components=3, spacing=[1.0, 1.0, 1.0])
        self.imgCT = ft.readMHD("unittests/testData/MHDImages/img3D.mhd")
        self.RSfileName = ft.sortDicoms("unittests/testData/TPSDicoms/TPSPlan/", recursive=True).RSfileNames

    def test_getStructVolume_binary_mask(self):
        self.assertEqual(ft.getStatistics(self.maskBinary).GetSum(), 320)
        volume = ft.getStructVolume(self.maskBinary, displayInfo=True)
        self.assertIsInstance(volume, float)
        self.assertAlmostEqual(volume, 0.32)

    def test_getStructVolume_floating_mask(self):
        self.assertAlmostEqual(ft.getStructVolume(self.maskFloating), 0.16)

    def test_getStructVolume_empty_mask(self):
        self.assertEqual(ft.getStructVolume(self.maskEmpty), 0.0)

    def test_getStructVolume_real_mask(self):
        self.assertEqual(ft.getStatistics(self.maskBrain).GetSum(), 471295)
        self.assertEqual(self.maskBrain.GetSpacing(), (1.5, 1.5, 1.5))
        self.assertAlmostEqual(ft.getStructVolume(self.maskBrain), 471295 * 1.5**3 / 1e3, places=6)

    def test_getStructVolume_mapped_struct(self):
        imgMask = ft.mapStructToImg(self.imgCT, self.RSfileName, "testStuct_SphHoleDet")
        # the same structure is asserted to 130987 mm3 (places=-1) in test_imgManipulate.test_mapStructToImg
        self.assertAlmostEqual(ft.getStructVolume(imgMask), 130.987, places=2)

    def test_getStructVolume_displayInfo(self):
        # a mask without the ROIName metadata is reported without a structure name
        self.assertNotIn("ROIName", self.maskBinary.GetMetaDataKeys())
        with self.assertLogs(ft.ImgAnalyse.imgAnalyse._logger, level="INFO") as logs:
            ft.getStructVolume(self.maskBinary, displayInfo=True)
        self.assertIn("Structure volume: 0.320 cm", logs.output[-1])

    def test_getStructVolume_displayInfo_ROIName(self):
        # a mask produced by mapStructToImg carries the structure name in the metadata
        imgMask = ft.mapStructToImg(self.imgCT, self.RSfileName, "testStuct_SphHoleDet")
        self.assertEqual(imgMask.GetMetaData("ROIName"), "testStuct_SphHoleDet")
        with self.assertLogs(ft.ImgAnalyse.imgAnalyse._logger, level="INFO") as logs:
            ft.getStructVolume(imgMask, displayInfo=True)
        self.assertIn("Volume of the structure 'testStuct_SphHoleDet': 130.9", logs.output[-1])

    def test_getStructVolume_not_a_mask(self):
        with self.assertRaises(TypeError):
            ft.getStructVolume(self.imgCTlike)
        with self.assertRaises(TypeError):
            ft.getStructVolume(self.imgDoseLike)
        with self.assertRaises(TypeError):
            ft.getStructVolume(ft.arr(self.maskBinary))  # type: ignore

    def test_getStructVolume_vector_image(self):
        with self.assertRaises(TypeError):
            ft.getStructVolume(self.img3D_vector)


class test_compareImgFoR(unittest.TestCase):
    def setUp(self):
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])

    def test_compareImgFoR(self):
        img2 = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.assertTrue(ft.compareImgFoR(self.img3D, img2, displayInfo=True))

    def test_compareImgFoR_fail(self):
        img2 = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[1.0, 0.0, 0.0])
        self.assertFalse(ft.compareImgFoR(self.img3D, img2, displayInfo=True))

    def test_compareImgFoR_different_size(self):
        img2 = ft.createImg([10, 10, 5], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.assertFalse(ft.compareImgFoR(self.img3D, img2, displayInfo=True))

    def test_compareImgFoR_different_spacing(self):
        img2 = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 2.0], origin=[0.0, 0.0, 0.0])
        self.assertFalse(ft.compareImgFoR(self.img3D, img2, displayInfo=True))

    def test_compareImgFoR_different_direction(self):
        img2 = sitk.Flip(self.img3D, flipAxes=[True, False, False])
        self.assertFalse(ft.compareImgFoR(self.img3D, img2, displayInfo=True))

    def test_compareImgFoR_different_dimension(self):
        img2 = ft.createImg([10, 10], spacing=[1.0, 1.0], origin=[0.0, 0.0])
        self.assertFalse(ft.compareImgFoR(self.img3D, img2, displayInfo=True))

    def test_compareImgFoR_decimal(self):
        img2 = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0004, 0.0, 0.0])
        self.assertTrue(ft.compareImgFoR(self.img3D, img2, decimal=3))
        self.assertFalse(ft.compareImgFoR(self.img3D, img2, decimal=5))

    def test_compareImgFoR_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.compareImgFoR(self.img3D, ft.arr(self.img3D))  # type: ignore
        with self.assertRaises(TypeError):
            ft.compareImgFoR(ft.arr(self.img3D), self.img3D)  # type: ignore


class test_compareImgFoROverlap(unittest.TestCase):
    def setUp(self):
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])

    def _createCube(self, center, direction):
        """Create a 10x10x10 image of 1 mm voxels with the center `center` [mm] and the direction matrix `direction` (columns are the axes)."""
        img = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        img.SetDirection(np.array(direction).flatten().tolist())
        img.SetOrigin((np.array(center) - np.array(direction) @ np.full(3, 4.5)).tolist())
        return img

    def test_compareImgFoROverlap(self):
        img2 = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.assertTrue(ft.compareImgFoROverlap(self.img3D, img2, displayInfo=True))

    def test_compareImgFoROverlap_partial(self):
        img2 = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[5.0, 0.0, 0.0])
        self.assertTrue(ft.compareImgFoROverlap(self.img3D, img2))
        self.assertTrue(ft.compareImgFoROverlap(img2, self.img3D))

    def test_compareImgFoROverlap_inside(self):
        img2 = ft.createImg([2, 2, 2], spacing=[1.0, 1.0, 1.0], origin=[4.0, 4.0, 4.0])
        self.assertTrue(ft.compareImgFoROverlap(self.img3D, img2))
        self.assertTrue(ft.compareImgFoROverlap(img2, self.img3D))

    def test_compareImgFoROverlap_detached(self):
        img2 = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[20.0, 0.0, 0.0])
        self.assertFalse(ft.compareImgFoROverlap(self.img3D, img2, displayInfo=True))

    def test_compareImgFoROverlap_touching(self):
        for origin in ([10.0, 0.0, 0.0], [-10.0, 0.0, 0.0], [10.0, 10.0, 0.0], [10.0, 10.0, 10.0]):  # common face, edge and corner
            with self.subTest(origin=origin):
                img2 = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=origin)
                self.assertFalse(ft.compareImgFoROverlap(self.img3D, img2))

    def test_compareImgFoROverlap_decimal(self):
        img2 = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[9.9998, 0.0, 0.0])  # overlap of 0.0002 mm
        self.assertFalse(ft.compareImgFoROverlap(self.img3D, img2, decimal=3))
        self.assertTrue(ft.compareImgFoROverlap(self.img3D, img2, decimal=5))

    def test_compareImgFoROverlap_different_spacing(self):
        img2 = ft.createImg([4, 4, 4], spacing=[3.0, 3.0, 3.0], origin=[10.0, 0.0, 0.0])  # overlap of 1 mm
        self.assertTrue(ft.compareImgFoROverlap(self.img3D, img2))
        img2 = ft.createImg([4, 4, 4], spacing=[3.0, 3.0, 3.0], origin=[12.0, 0.0, 0.0])  # gap of 1 mm
        self.assertFalse(ft.compareImgFoROverlap(self.img3D, img2))

    def test_compareImgFoROverlap_flipped(self):
        img2 = sitk.Flip(self.img3D, flipAxes=[True, False, False])  # the same physical space with a different direction
        self.assertTrue(ft.compareImgFoROverlap(self.img3D, img2))
        img2.SetOrigin((np.array(img2.GetOrigin()) + [20.0, 0.0, 0.0]).tolist())
        self.assertFalse(ft.compareImgFoROverlap(self.img3D, img2))

    def test_compareImgFoROverlap_rotated(self):
        s = np.sqrt(0.5)
        rotationZ = [[s, -s, 0], [s, s, 0], [0, 0, 1]]
        # the bounding boxes overlap but the vertex of the rotated cube does not reach the edge of the other cube
        img2 = self._createCube([14.5, 14.5, 4.5], rotationZ)
        self.assertFalse(ft.compareImgFoROverlap(self.img3D, img2))
        img2 = self._createCube([11.5, 11.5, 4.5], rotationZ)
        self.assertTrue(ft.compareImgFoROverlap(self.img3D, img2))

    def test_compareImgFoROverlap_rotated_edges(self):
        s = np.sqrt(0.5)
        rotationZX = [[s, -s, 0], [0.5, 0.5, -s], [0.5, 0.5, s]]
        shiftDirection = np.array([-1, -1, 0]) / np.sqrt(2)
        # the cubes are 0.106 mm apart and separated only along the cross product of two edges, not along any face normal
        img2 = self._createCube(np.array([4.5, 4.5, 4.5]) + 14.25 * shiftDirection, rotationZX)
        self.assertFalse(ft.compareImgFoROverlap(self.img3D, img2))
        img2 = self._createCube(np.array([4.5, 4.5, 4.5]) + 13.75 * shiftDirection, rotationZX)
        self.assertTrue(ft.compareImgFoROverlap(self.img3D, img2))

    def test_compareImgFoROverlap_2D(self):
        img1 = ft.createImg([10, 10], spacing=[1.0, 1.0], origin=[0.0, 0.0])
        self.assertTrue(ft.compareImgFoROverlap(img1, ft.createImg([10, 10], spacing=[1.0, 1.0], origin=[5.0, 5.0])))
        self.assertFalse(ft.compareImgFoROverlap(img1, ft.createImg([10, 10], spacing=[1.0, 1.0], origin=[0.0, 20.0])))

    def test_compareImgFoROverlap_4D(self):
        img1 = sitk.Image([5, 5, 5, 3], sitk.sitkFloat32)
        img2 = sitk.Image([5, 5, 5, 3], sitk.sitkFloat32)
        img2.SetOrigin([0.0, 0.0, 0.0, 2.0])
        self.assertTrue(ft.compareImgFoROverlap(img1, img2))
        img2.SetOrigin([0.0, 0.0, 0.0, 3.0])  # touching along the fourth axis
        self.assertFalse(ft.compareImgFoROverlap(img1, img2))

    def test_compareImgFoROverlap_vector(self):
        img2 = ft.createImg([10, 10, 10], components=3, spacing=[1.0, 1.0, 1.0], origin=[5.0, 0.0, 0.0])
        self.assertTrue(ft.compareImgFoROverlap(self.img3D, img2))

    def test_compareImgFoROverlap_invalid_dimension(self):
        with self.assertRaises(ValueError):
            ft.compareImgFoROverlap(self.img3D, ft.createImg([10, 10], spacing=[1.0, 1.0], origin=[0.0, 0.0]))

    def test_compareImgFoROverlap_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.compareImgFoROverlap(self.img3D, ft.arr(self.img3D))  # type: ignore
        with self.assertRaises(TypeError):
            ft.compareImgFoROverlap(ft.arr(self.img3D), self.img3D)  # type: ignore


class test_compareImg(unittest.TestCase):
    def setUp(self):
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])

    def test_compareImg(self):
        img2 = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.assertTrue(ft.compareImg(self.img3D, img2, displayInfo=True))

    def test_compareImg_fail(self):
        img2 = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        img2[5, 5, 5] = 1.0
        self.assertFalse(ft.compareImg(self.img3D, img2, displayInfo=True))

    def test_compareImg_differentFoR(self):
        img2 = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[1.0, 0.0, 0.0])
        self.assertTrue(ft.compareImg(self.img3D, img2, displayInfo=True))

    def test_compareImg_decimal(self):
        img2 = self.img3D + 0.0004
        self.assertTrue(ft.compareImg(self.img3D, img2, decimal=3))
        self.assertFalse(ft.compareImg(self.img3D, img2, decimal=5))

    def test_compareImg_different_pixel_type(self):
        img2 = sitk.Cast(self.img3D, sitk.sitkFloat64)
        self.assertTrue(ft.compareImg(self.img3D, img2, displayInfo=True))

    def test_compareImg_different_size(self):
        img2 = ft.createImg([5, 5, 5], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.assertFalse(ft.compareImg(self.img3D, img2, displayInfo=True))

    def test_compareImg_NaN(self):
        self.img3D[0, 0, 0] = float("nan")
        img2 = sitk.Image(self.img3D)
        self.assertTrue(ft.compareImg(self.img3D, img2))

    def test_compareImg_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.compareImg(self.img3D, ft.arr(self.img3D))  # type: ignore
        with self.assertRaises(TypeError):
            ft.compareImg(ft.arr(self.img3D), self.img3D)  # type: ignore


class test__getAxesVectorNotUnity(unittest.TestCase):
    def setUp(self):
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img3Dslice = ft.createImg([10, 1, 20], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img3Dpoint = ft.createImg([1, 1, 1], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])

    def test__getAxesVectorNotUnity(self):
        self.assertEqual(ft.ImgAnalyse.imgAnalyse._getAxesVectorNotUnity(self.img3D), (1, 1, 1))
        self.assertEqual(ft.ImgAnalyse.imgAnalyse._getAxesVectorNotUnity(self.img3Dslice), (1, 0, 1))
        self.assertEqual(ft.ImgAnalyse.imgAnalyse._getAxesVectorNotUnity(self.img3Dpoint), (0, 0, 0))

    def test__getAxesVectorNotUnity_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.ImgAnalyse.imgAnalyse._getAxesVectorNotUnity(ft.arr(self.img3D))  # type: ignore


class test__getAxesNumberNotUnity(unittest.TestCase):
    def setUp(self):
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img3Dslice = ft.createImg([10, 1, 20], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img3Dpoint = ft.createImg([1, 1, 1], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])

    def test__getAxesNumberNotUnity(self):
        self.assertEqual(ft.ImgAnalyse.imgAnalyse._getAxesNumberNotUnity(self.img3D), (0, 1, 2))
        self.assertEqual(ft.ImgAnalyse.imgAnalyse._getAxesNumberNotUnity(self.img3Dslice), (0, 2))
        self.assertEqual(ft.ImgAnalyse.imgAnalyse._getAxesNumberNotUnity(self.img3Dpoint), ())

    def test__getAxesNumberNotUnity_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.ImgAnalyse.imgAnalyse._getAxesNumberNotUnity(ft.arr(self.img3D))  # type: ignore


class test__getAxesNumberUnity(unittest.TestCase):
    def setUp(self):
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img3Dslice = ft.createImg([10, 1, 20], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img3Dpoint = ft.createImg([1, 1, 1], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])

    def test__getAxesNumberUnity(self):
        self.assertEqual(ft.ImgAnalyse.imgAnalyse._getAxesNumberUnity(self.img3D), ())
        self.assertEqual(ft.ImgAnalyse.imgAnalyse._getAxesNumberUnity(self.img3Dslice), (1,))
        self.assertEqual(ft.ImgAnalyse.imgAnalyse._getAxesNumberUnity(self.img3Dpoint), (0, 1, 2))

    def test__getAxesNumberUnity_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.ImgAnalyse.imgAnalyse._getAxesNumberUnity(ft.arr(self.img3D))  # type: ignore


class test__getDirectionArray(unittest.TestCase):
    def setUp(self):
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img2D = ft.createImg([10, 10], spacing=[1.0, 1.0], origin=[0.0, 0.0])

    def test__getDirectionArray(self):
        direction = ft.ImgAnalyse.imgAnalyse._getDirectionArray(self.img3D)
        self.assertEqual(direction.shape, (3, 3))
        self.assertTrue(np.array_equal(direction, np.identity(3)))

    def test__getDirectionArray_2D(self):
        direction = ft.ImgAnalyse.imgAnalyse._getDirectionArray(self.img2D)
        self.assertEqual(direction.shape, (2, 2))
        self.assertTrue(np.array_equal(direction, np.identity(2)))

    def test__getDirectionArray_non_identity(self):
        direction = ft.ImgAnalyse.imgAnalyse._getDirectionArray(sitk.Flip(self.img3D, flipAxes=[True, False, False]))
        self.assertTrue(np.array_equal(direction, np.diag([-1.0, 1.0, 1.0])))

    def test__getDirectionArray_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.ImgAnalyse.imgAnalyse._getDirectionArray(ft.arr(self.img3D))  # type: ignore


class test__isDirectionIdentity(unittest.TestCase):
    def setUp(self):
        self.img3D = ft.createImg([10, 10, 10], spacing=[1.0, 1.0, 1.0], origin=[0.0, 0.0, 0.0])
        self.img2D = ft.createImg([10, 10], spacing=[1.0, 1.0], origin=[0.0, 0.0])

    def test__isDirectionIdentity(self):
        self.assertTrue(ft.ImgAnalyse.imgAnalyse._isDirectionIdentity(self.img3D))
        self.assertTrue(ft.ImgAnalyse.imgAnalyse._isDirectionIdentity(self.img2D))

    def test__isDirectionIdentity_flipped(self):
        self.assertFalse(ft.ImgAnalyse.imgAnalyse._isDirectionIdentity(sitk.Flip(self.img3D, flipAxes=[True, False, False])))
        self.assertFalse(ft.ImgAnalyse.imgAnalyse._isDirectionIdentity(sitk.Flip(self.img2D, flipAxes=[False, True])))

    def test__isDirectionIdentity_permuted(self):
        self.assertFalse(ft.ImgAnalyse.imgAnalyse._isDirectionIdentity(sitk.PermuteAxes(self.img3D, [1, 0, 2])))

    def test__isDirectionIdentity_invalid_img(self):
        with self.assertRaises(TypeError):
            ft.ImgAnalyse.imgAnalyse._isDirectionIdentity(ft.arr(self.img3D))  # type: ignore


if __name__ == '__main__':
    unittest.main()
