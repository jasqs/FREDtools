import unittest
import tempfile
from pathlib import Path
import numpy as np

import fredtools as ft
from fredtools._typing import *


class TestOmniProIO(unittest.TestCase):

    def setUp(self):
        self.testDir = Path("unittests/testData/OmniPro")
        self.filePath_opg = Path.joinpath(self.testDir, "image.opg")
        self.filePath_opd = Path.joinpath(self.testDir, "image.opd")
        tempDir = tempfile.TemporaryDirectory(prefix="test_OmniPro_io_")
        self.addCleanup(tempDir.cleanup)
        self.tempDir = Path(tempDir.name)

    def _writeOPG(self, fileName, Xcoor=None, Ycoor=None, reverseRows=False):
        """Write a copy of the OPG test file with other X or Y coordinates in [cm], or with the data rows in the reversed order, in the layout of the test file."""
        lines = self.filePath_opg.read_bytes().splitlines(keepends=True)
        lineX = next(lineNo for lineNo, line in enumerate(lines) if line.startswith(b"X[cm]"))
        lineEnd = next(lineNo for lineNo, line in enumerate(lines) if line.startswith(b"</asciibody>"))
        rows = slice(lineX + 2, lineEnd)
        if Xcoor is not None:
            lines[lineX] = ("X[cm]     \t" + "".join(f"{coor:7.3f} \t" for coor in Xcoor) + "\r\n").encode()
        if Ycoor is not None:
            lines[rows] = [f"{coor:7.3f}".encode() + line[7:] for coor, line in zip(Ycoor, lines[rows], strict=True)]
        if reverseRows:
            lines[rows] = lines[rows][::-1]
        filePath = self.tempDir / fileName
        filePath.write_bytes(b"".join(lines))
        return filePath

    def test_readOPG(self):
        img = ft.readOPG(self.filePath_opg, depth=5.0, displayInfo=True)
        self.assertIsInstance(img, SITKImage)
        self.assertEqual(img.GetDepth(), 1)
        self.assertListEqual(np.round(img.GetSpacing(), decimals=5).tolist(), [7.61935, 7.61935, 0.1])
        self.assertListEqual(np.round(img.GetOrigin(), decimals=5).tolist(), [-118.1, -118.1, 5.0])
        self.assertAlmostEqual((ft.getStatistics(img).GetMean()), 0.0609984375)

    def test_readOPG_other_position(self):
        """A file with the spacing of the MatriXX and another position of the first detector is read."""
        filePath = self._writeOPG("position.opg", Xcoor=np.round(-10.0 + 0.7619354838709677 * np.arange(32), 3))
        img = ft.readOPG(filePath)
        self.assertListEqual(np.round(img.GetSpacing(), decimals=5).tolist(), [7.61935, 7.61935, 0.1])
        self.assertListEqual(np.round(img.GetOrigin(), decimals=5).tolist(), [-100.0, -118.1, 0.0])
        self.assertAlmostEqual((ft.getStatistics(img).GetMean()), 0.0609984375)

    def test_readOPG_other_spacing_X(self):
        """A file with the X coordinates of a detector spacing of 5 mm is not read with the default spacing."""
        filePath = self._writeOPG("spacingX.opg", Xcoor=-11.810 + 0.5 * np.arange(32))
        with self.assertLogs(ft.ImgIO.OmniPro_io._logger, level="ERROR"):
            with self.assertRaisesRegex(ImportError, r"The spacing of 7\.619 mm does not agree with the X coordinates .* coordinates is 5\.000 mm, .* by more than 0\.01 mm"):
                ft.readOPG(filePath)

    def test_readOPG_other_spacing_Y(self):
        """A file with the Y coordinates of a detector spacing of 7.5 mm is not read with the default spacing."""
        filePath = self._writeOPG("spacingY.opg", Ycoor=-11.810 + 0.75 * np.arange(32))
        with self.assertLogs(ft.ImgIO.OmniPro_io._logger, level="ERROR"):
            with self.assertRaisesRegex(ImportError, r"The spacing of 7\.619 mm does not agree with the Y coordinates .* coordinates is 7\.500 mm, .* by more than 0\.01 mm"):
                ft.readOPG(filePath)

    def test_readOPG_descending_Y(self):
        """A file with the rows in the descending order of the Y coordinates is not read."""
        filePath = self._writeOPG("descendingY.opg", reverseRows=True)
        with self.assertLogs(ft.ImgIO.OmniPro_io._logger, level="ERROR"):
            with self.assertRaisesRegex(ImportError, r"The spacing of 7\.619 mm does not agree with the Y coordinates .* coordinates is -7\.619 mm, .* must be in ascending order"):
                ft.readOPG(filePath)

    def test_readOPG_spacing(self):
        """A file of a detector with another spacing is read when this spacing is given, and the test file is not read with it."""
        filePath = self._writeOPG("spacing.opg", Xcoor=-11.810 + 0.5 * np.arange(32), Ycoor=-11.810 + 0.5 * np.arange(32))
        img = ft.readOPG(filePath, depth=5.0, spacing=5)
        self.assertListEqual(np.round(img.GetSpacing(), decimals=5).tolist(), [5.0, 5.0, 0.1])
        self.assertListEqual(np.round(img.GetOrigin(), decimals=5).tolist(), [-118.1, -118.1, 5.0])
        self.assertAlmostEqual((ft.getStatistics(img).GetMean()), 0.0609984375)
        with self.assertLogs(ft.ImgIO.OmniPro_io._logger, level="ERROR"):
            with self.assertRaisesRegex(ImportError, r"The spacing of 5\.000 mm does not agree with the X coordinates .* coordinates is 7\.619 mm"):
                ft.readOPG(self.filePath_opg, spacing=5)

    def test_readOPG_spacing_accuracy(self):
        """The spacing must agree within 0.01 mm with the spacing of the coordinates in the file, which is 7.61903 mm in the test file."""
        for spacing in [7.61, 7.619, 7.62]:
            with self.subTest(spacing=spacing):
                self.assertListEqual(list(ft.readOPG(self.filePath_opg, spacing=spacing).GetSpacing()), [spacing, spacing, 0.1])
        for spacing in [7.60, 7.63]:
            with self.subTest(spacing=spacing):
                with self.assertLogs(ft.ImgIO.OmniPro_io._logger, level="ERROR"), self.assertRaises(ImportError):
                    ft.readOPG(self.filePath_opg, spacing=spacing)

    def test_readOPG_invalid_spacing(self):
        for spacing in [0, -7.619354838709677, "7.619", None, True]:
            with self.subTest(spacing=spacing):
                with self.assertLogs(ft.ImgIO.OmniPro_io._logger, level="ERROR"), self.assertRaisesRegex(ValueError, "must be a positive scalar"):
                    ft.readOPG(self.filePath_opg, spacing=spacing)  # type: ignore

    def test_readOPD(self):
        imgs = ft.readOPD(self.filePath_opd, depth=5.0, returnImg=["Integral", "Sum"], raiseWarning=True, displayInfo=True)
        self.assertIsInstance(imgs, list)
        self.assertGreater(len(imgs), 0)
        meanSum = 0
        for img in imgs:
            self.assertIsInstance(img, SITKImage)
            self.assertEqual(img.GetDepth(), 1)
            self.assertListEqual(np.round(img.GetSpacing(), decimals=5).tolist(), [7.61935, 7.61935, 0.1])
            self.assertListEqual(np.round(img.GetOrigin(), decimals=5).tolist(), [-118.1, -118.1, 5.0])
            meanSum += ft.getStatistics(img).GetMean()
        self.assertAlmostEqual((meanSum), 0.06504363671874999)


if __name__ == '__main__':
    unittest.main()
