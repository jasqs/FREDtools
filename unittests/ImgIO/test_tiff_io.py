import unittest
import struct
import tempfile
from pathlib import Path
import numpy as np
import SimpleITK as sitk
from PIL import Image
import fredtools as ft

_tagTypes = {"ASCII": (2, "s"), "SHORT": (3, "H"), "LONG": (4, "I"), "RATIONAL": (5, "II")}


def _writeTIFF(filePath, pages, tags=None, byteOrder="<", bigTIFF=False):
    """Write an uncompressed TIFF file (classic or BigTIFF) without any TIFF library.

    The parameter `pages` is an array of the shape (rows, columns) or (rows, columns, samples), or a list
    of such arrays for a multi-page file. The parameter `tags` is a dictionary {tag code: (type, values)}
    with the tags to be added to the basic ones, or to replace them.
    """
    offsetFormat, countFormat = ("Q", "Q") if bigTIFF else ("I", "H")
    offsetSize = struct.calcsize(offsetFormat)

    content = bytearray(struct.pack(byteOrder + "2sH", b"II" if byteOrder == "<" else b"MM", 43 if bigTIFF else 42))
    if bigTIFF:
        content += struct.pack(byteOrder + "HH", 8, 0)
    offsetPosition = len(content)  # place of the offset to the next page
    content += bytes(offsetSize)

    for arr in pages if isinstance(pages, list) else [pages]:
        samples = 1 if arr.ndim == 2 else arr.shape[2]
        pageTags = {256: ("LONG", [arr.shape[1]]),  # ImageWidth
                    257: ("LONG", [arr.shape[0]]),  # ImageLength
                    258: ("SHORT", [arr.dtype.itemsize * 8] * samples),  # BitsPerSample
                    259: ("SHORT", [1]),  # Compression: none
                    262: ("SHORT", [1 if samples == 1 else 2]),  # PhotometricInterpretation: black is zero or RGB
                    273: ("LONG", [len(content)]),  # StripOffsets
                    277: ("SHORT", [samples]),  # SamplesPerPixel
                    278: ("LONG", [arr.shape[0]]),  # RowsPerStrip
                    279: ("LONG", [arr.nbytes]),  # StripByteCounts
                    284: ("SHORT", [1]),  # PlanarConfiguration: samples of a pixel are stored together
                    339: ("SHORT", [{"u": 1, "i": 2, "f": 3}[arr.dtype.kind]] * samples)}  # SampleFormat
        pageTags.update(tags or {})
        content += arr.astype(arr.dtype.newbyteorder(byteOrder)).tobytes()
        content += bytes(len(content) % 2)

        entries = b""
        for tagCode in sorted(pageTags):
            typeName, values = pageTags[tagCode]
            typeCode, typeFormat = _tagTypes[typeName]
            if typeName == "ASCII":
                values = [values.encode() + b"\x00"]
                count = len(values[0])
                data = values[0]
            elif typeName == "RATIONAL":
                count = len(values)
                data = b"".join(struct.pack(byteOrder + typeFormat, *value) for value in values)
            else:
                count = len(values)
                data = struct.pack(byteOrder + typeFormat * count, *values)
            if len(data) > offsetSize:  # the values do not fit into the entry and are stored elsewhere
                dataOffset = len(content)
                content += data + bytes(len(data) % 2)
                data = struct.pack(byteOrder + offsetFormat, dataOffset)
            entries += struct.pack(byteOrder + "HH" + offsetFormat, tagCode, typeCode, count) + data.ljust(offsetSize, b"\x00")

        content[offsetPosition:offsetPosition + offsetSize] = struct.pack(byteOrder + offsetFormat, len(content))
        content += struct.pack(byteOrder + countFormat, len(pageTags)) + entries
        offsetPosition = len(content)
        content += bytes(offsetSize)

    Path(filePath).write_bytes(content)


def _resolutionTags(XResolution, YResolution=None, unit=2):
    """Get the resolution tags from the fractions (numerator, denominator) and the unit (1: none, 2: inch, 3: cm, None: no unit tag)."""
    tags = {282: ("RATIONAL", [XResolution]), 283: ("RATIONAL", [XResolution if YResolution is None else YResolution])}
    if unit is not None:
        tags[296] = ("SHORT", [unit])
    return tags


class test_readTIFF(unittest.TestCase):

    def setUp(self):
        # the files are written to a system temporary folder, outside the repository
        tempDir = tempfile.TemporaryDirectory(prefix="test_tiff_io_")
        self.addCleanup(tempDir.cleanup)
        self.testDir = Path(tempDir.name)
        self.filePath = Path.joinpath(self.testDir, "test.tif")
        self.rng = np.random.default_rng(1)
        self.arr = self.rng.integers(0, 60000, size=(5, 7), dtype=np.uint16)  # 5 rows and 7 columns
        self.tags = _resolutionTags((72, 1))  # 72 DPI

    def _assertError(self, errorType, fileNames, message=None):
        with self.assertLogs(ft.ImgIO.tiff_io._logger, level="ERROR") as logs, self.assertRaises(errorType) as raised:
            ft.readTIFF(fileNames)
        self.assertEqual(len(logs.records), 1)
        self.assertEqual((logs.records[0].name, logs.records[0].funcName, logs.records[0].getMessage()), ("fredtools.ImgIO.tiff_io", "readTIFF", str(raised.exception)))
        if message is not None:
            self.assertEqual(str(raised.exception), message)
        return raised.exception

    def _readWithLogs(self, fileName, level="DEBUG"):
        """Read the file and get the image and the messages logged at the given level."""
        with self.assertLogs(ft.ImgIO.tiff_io._logger, level="DEBUG") as logs:
            img = ft.readTIFF(fileName)
        for record in logs.records:
            self.assertEqual((record.name, record.funcName), ("fredtools.ImgIO.tiff_io", "readTIFF"))
        return img, [record.getMessage() for record in logs.records if record.levelname == level]

    def _assertCentered(self, img):
        np.testing.assert_allclose(ft.getImageCenter(img), (0, 0), atol=1e-9)
        np.testing.assert_allclose(img.GetOrigin(), [-(size - 1) / 2 * spacing for size, spacing in zip(img.GetSize(), img.GetSpacing())], rtol=1e-12)

    def test_readTIFF(self):
        _writeTIFF(self.filePath, self.arr, self.tags)
        img = ft.readTIFF(self.filePath)
        self.assertIsInstance(img, sitk.Image)
        self.assertTrue(ft._imgTypeChecker.isSITK2D(img))
        self.assertEqual(img.GetSize(), (7, 5))
        self.assertEqual((img.GetPixelID(), img.GetNumberOfComponentsPerPixel()), (sitk.sitkUInt16, 1))
        self.assertEqual(img.GetDirection(), (1, 0, 0, 1))
        np.testing.assert_allclose(img.GetSpacing(), (25.4 / 72, 25.4 / 72), rtol=1e-12)
        np.testing.assert_array_equal(sitk.GetArrayFromImage(img), self.arr)
        self._assertCentered(img)

    def test_readTIFF_path_types(self):
        _writeTIFF(self.filePath, self.arr, self.tags)
        for fileName in (self.filePath, str(self.filePath), [self.filePath]):
            with self.subTest(fileName=type(fileName).__name__):
                img = ft.readTIFF(fileName)
                self.assertIsInstance(img, sitk.Image)
                np.testing.assert_array_equal(sitk.GetArrayFromImage(img), self.arr)

    def test_readTIFF_multiple_files(self):
        filePaths = [Path.joinpath(self.testDir, "test1.tif"), Path.joinpath(self.testDir, "test2.tiff")]
        _writeTIFF(filePaths[0], self.arr, self.tags)
        _writeTIFF(filePaths[1], self.arr[:3, :4] + 1, _resolutionTags((150, 1)))
        for fileNames in (filePaths, tuple(map(str, filePaths)), (filePath for filePath in filePaths)):
            with self.subTest(fileNames=type(fileNames).__name__):
                imgs = ft.readTIFF(fileNames)
                self.assertIsInstance(imgs, tuple)
                self.assertEqual(len(imgs), 2)
                np.testing.assert_array_equal(sitk.GetArrayFromImage(imgs[0]), self.arr)
                np.testing.assert_array_equal(sitk.GetArrayFromImage(imgs[1]), self.arr[:3, :4] + 1)
                np.testing.assert_allclose(imgs[0].GetSpacing(), (25.4 / 72, 25.4 / 72), rtol=1e-12)
                np.testing.assert_allclose(imgs[1].GetSpacing(), (25.4 / 150, 25.4 / 150), rtol=1e-12)

    def test_readTIFF_displayInfo(self):
        _writeTIFF(self.filePath, self.arr, self.tags)
        with self.assertLogs(ft.ImgIO.tiff_io._logger, level="INFO") as logs:
            ft.readTIFF(self.filePath, displayInfo=True)
        self.assertEqual([record.levelname for record in logs.records], ["INFO"])

    def test_readTIFF_pixel_types(self):
        for dtype in ("uint8", "int8", "uint16", "int16", "uint32", "int32", "float32"):
            with self.subTest(dtype=dtype):
                arr = (self.rng.random((5, 7)) * 200 - 100 * (np.dtype(dtype).kind != "u")).astype(dtype)
                if dtype == "float32":
                    arr[0, :2] = [np.nan, np.inf]
                _writeTIFF(self.filePath, arr, self.tags)
                result = sitk.GetArrayFromImage(ft.readTIFF(self.filePath))
                self.assertEqual(result.dtype, arr.dtype)
                np.testing.assert_array_equal(result, arr)

    def test_readTIFF_color(self):
        """A color file is read to a vector image with the values as stored."""
        for dtype in ("uint8", "uint16"):
            with self.subTest(dtype=dtype):
                arr = self.rng.integers(0, 250, size=(5, 7, 3)).astype(dtype)
                _writeTIFF(self.filePath, arr, self.tags)
                img = ft.readTIFF(self.filePath)
                self.assertTrue(ft._imgTypeChecker.isSITK2D(img))
                self.assertTrue(ft._imgTypeChecker.isSITK_vector(img))
                self.assertEqual((img.GetSize(), img.GetNumberOfComponentsPerPixel()), ((7, 5), 3))
                result = sitk.GetArrayFromImage(img)
                self.assertEqual(result.dtype, arr.dtype)
                np.testing.assert_array_equal(result, arr)
                self._assertCentered(img)

    def test_readTIFF_other_layouts(self):
        """Big-endian, BigTIFF and white-is-zero files are read with the values as stored."""
        layouts = {"big endian": dict(byteOrder=">"),
                   "BigTIFF": dict(bigTIFF=True),
                   "white is zero": dict(tags={**self.tags, 262: ("SHORT", [0])})}
        for layout, parameters in layouts.items():
            for arr in (self.arr, (self.arr // 256).astype("uint8")):
                with self.subTest(layout=layout, dtype=arr.dtype.name):
                    _writeTIFF(self.filePath, arr, **{"tags": self.tags, **parameters})
                    img = ft.readTIFF(self.filePath)
                    np.testing.assert_array_equal(sitk.GetArrayFromImage(img), arr)
                    np.testing.assert_allclose(img.GetSpacing(), (25.4 / 72, 25.4 / 72), rtol=1e-12)

    def test_readTIFF_compressed(self):
        """Compressed files, written by Pillow."""
        for compression in ("tiff_lzw", "tiff_adobe_deflate", "packbits"):
            with self.subTest(compression=compression):
                Image.fromarray(self.arr).save(self.filePath, compression=compression, dpi=(254, 254))
                img = ft.readTIFF(self.filePath)
                np.testing.assert_array_equal(sitk.GetArrayFromImage(img), self.arr)
                np.testing.assert_allclose(img.GetSpacing(), (0.1, 0.1), rtol=1e-12)

    def test_readTIFF_written_by_SimpleITK(self):
        imgWritten = sitk.GetImageFromArray(self.arr)
        imgWritten.SetSpacing((0.5, 0.25))
        imgWritten.SetOrigin((10, 20))
        sitk.WriteImage(imgWritten, str(self.filePath))
        img = ft.readTIFF(self.filePath)
        np.testing.assert_array_equal(sitk.GetArrayFromImage(img), self.arr)
        np.testing.assert_allclose(img.GetSpacing(), (0.5, 0.25), rtol=1e-6)  # the resolution is rounded by the SimpleITK writer
        self._assertCentered(img)  # the origin is not written to the TIFF file

    def test_readTIFF_pixel_size(self):
        cases = {"inch": (_resolutionTags((72, 1)), (25.4 / 72, 25.4 / 72)),
                 "inch, different in X and Y": (_resolutionTags((72, 1), (150, 1)), (25.4 / 72, 25.4 / 150)),
                 "inch, fraction": (_resolutionTags((254, 10)), (1, 1)),
                 "inch, 254 DPI": (_resolutionTags((254, 1)), (0.1, 0.1)),
                 "inch, no unit tag": (_resolutionTags((50, 1), unit=None), (0.508, 0.508)),
                 "cm": (_resolutionTags((100, 1), unit=3), (0.1, 0.1)),
                 "cm, fractions": (_resolutionTags((100, 3), (100, 7), unit=3), (0.3, 0.7))}
        for case, (tags, spacing) in cases.items():
            with self.subTest(case=case):
                _writeTIFF(self.filePath, self.arr, tags)
                img, messages = self._readWithLogs(self.filePath)
                np.testing.assert_allclose(img.GetSpacing(), spacing, rtol=1e-12)
                self.assertTrue(any("pixel size" in message and "was calculated from the resolution" in message for message in messages))
                self._assertCentered(img)

    def test_readTIFF_no_pixel_size(self):
        """A file without the resolution or its unit gets the pixel size of 1 mm and a warning."""
        cases = {"unit none": _resolutionTags((72, 1), unit=1),
                 "no resolution tags": {},
                 "only X resolution": {282: ("RATIONAL", [(72, 1)]), 296: ("SHORT", [2])},
                 "only Y resolution": {283: ("RATIONAL", [(72, 1)]), 296: ("SHORT", [2])},
                 "zero resolution": _resolutionTags((0, 1))}
        for case, tags in cases.items():
            with self.subTest(case=case):
                _writeTIFF(self.filePath, self.arr, tags)
                img, messages = self._readWithLogs(self.filePath, level="WARNING")
                self.assertEqual(messages, [f"The file '{self.filePath}' does not define the pixel size (the resolution or its unit is missing). The pixel size was set to 1 mm."])
                self.assertEqual(img.GetSpacing(), (1, 1))
                np.testing.assert_array_equal(sitk.GetArrayFromImage(img), self.arr)
                self._assertCentered(img)

    def test_readTIFF_centered(self):
        """Without the position tags, the image center is at (0, 0)."""
        for shape in ((5, 7), (4, 6), (1, 9), (8, 1)):
            with self.subTest(shape=shape):
                _writeTIFF(self.filePath, self.rng.integers(0, 60000, size=shape, dtype=np.uint16), _resolutionTags((72, 1), (150, 1)))
                img, messages = self._readWithLogs(self.filePath)
                self.assertIn(f"The file '{self.filePath}' does not define the position of the image. The image center was set to (0, 0).", messages)
                self._assertCentered(img)
                extent = np.array(ft.getExtent(img))
                np.testing.assert_allclose(extent[:, 1], -extent[:, 0], rtol=1e-12)
                np.testing.assert_allclose(extent[:, 1] - extent[:, 0], (shape[1] * 25.4 / 72, shape[0] * 25.4 / 150), rtol=1e-12)

    def test_readTIFF_position_tags(self):
        """The position tags describe the left and top edges of the image, in the unit of the resolution."""
        cases = {"inch": ({**_resolutionTags((254, 10)), 286: ("RATIONAL", [(3, 2)]), 287: ("RATIONAL", [(5, 4)])}, (38.1, 31.75), (1, 1)),
                 "cm": ({**_resolutionTags((20, 1), (40, 1), unit=3), 286: ("RATIONAL", [(7, 2)]), 287: ("RATIONAL", [(1, 4)])}, (35, 2.5), (0.5, 0.25)),
                 "zero position": ({**_resolutionTags((254, 10)), 286: ("RATIONAL", [(0, 1)]), 287: ("RATIONAL", [(0, 1)])}, (0, 0), (1, 1))}
        for case, (tags, position, spacing) in cases.items():
            with self.subTest(case=case):
                _writeTIFF(self.filePath, self.arr, tags)
                img, messages = self._readWithLogs(self.filePath)
                self.assertIn(f"The position of the image '{self.filePath}' was taken from the XPosition and YPosition tags.", messages)
                np.testing.assert_allclose(img.GetSpacing(), spacing, rtol=1e-12)
                np.testing.assert_allclose(np.array(ft.getExtent(img))[:, 0], position, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(img.GetOrigin(), np.array(position) + np.array(spacing) / 2, rtol=1e-12)
                np.testing.assert_array_equal(sitk.GetArrayFromImage(img), self.arr)

    def test_readTIFF_position_tags_not_used(self):
        """The image is centered when only one position tag is present or when the pixel size is not defined."""
        positionTags = {286: ("RATIONAL", [(3, 2)]), 287: ("RATIONAL", [(5, 4)])}
        cases = {"only X position": ({**self.tags, 286: positionTags[286]}, "does not define the position of the image"),
                 "only Y position": ({**self.tags, 287: positionTags[287]}, "does not define the position of the image"),
                 "no pixel size": ({**_resolutionTags((72, 1), unit=1), **positionTags}, "cannot be used without the pixel size")}
        for case, (tags, message) in cases.items():
            with self.subTest(case=case):
                _writeTIFF(self.filePath, self.arr, tags)
                img, messages = self._readWithLogs(self.filePath)
                self.assertTrue(any(message in loggedMessage and "The image center was set to (0, 0)." in loggedMessage for loggedMessage in messages))
                self._assertCentered(img)

    def test_readTIFF_row_order(self):
        """The first row of the file is the first row of the image and has the lowest Y coordinate."""
        _writeTIFF(self.filePath, self.arr, self.tags)
        img = ft.readTIFF(self.filePath)
        self.assertEqual([img[column, 0] for column in range(7)], self.arr[0].tolist())
        self.assertEqual([img[0, row] for row in range(5)], self.arr[:, 0].tolist())
        self.assertLess(img.TransformIndexToPhysicalPoint((0, 0))[1], img.TransformIndexToPhysicalPoint((0, 4))[1])
        self.assertLess(img.TransformIndexToPhysicalPoint((0, 0))[0], img.TransformIndexToPhysicalPoint((6, 0))[0])

    def test_readTIFF_metadata(self):
        """The text tags are in the metadata of the image, without the NUL characters."""
        _writeTIFF(self.filePath, self.arr, {**self.tags, 270: ("ASCII", "scan of a film"), 305: ("ASCII", "scanner software"), 306: ("ASCII", "2026:12:01 10:00:00"), 315: ("ASCII", "somebody")})
        img = ft.readTIFF(self.filePath)
        metadata = {key: img.GetMetaData(key) for key in img.GetMetaDataKeys()}
        self.assertEqual((metadata["ImageDescription"], metadata["Software"], metadata["DateTime"], metadata["Artist"]), ("scan of a film", "scanner software", "2026:12:01 10:00:00", "somebody"))
        self.assertFalse(any("\x00" in value for value in metadata.values()))

    def test_readTIFF_missing_file(self):
        filePath = Path.joinpath(self.testDir, "missing.tif")
        self._assertError(FileNotFoundError, filePath, f"The file '{filePath}' does not exist.")
        _writeTIFF(self.filePath, self.arr, self.tags)
        self._assertError(FileNotFoundError, [self.filePath, filePath], f"The file '{filePath}' does not exist.")

    def test_readTIFF_not_TIFF_file(self):
        filePathPNG = Path.joinpath(self.testDir, "image.tif")
        Image.fromarray(self.arr).save(filePathPNG, format="PNG")
        filePathText = Path.joinpath(self.testDir, "text.tif")
        filePathText.write_text("not an image")
        filePathEmpty = Path.joinpath(self.testDir, "empty.tif")
        filePathEmpty.write_bytes(b"")
        for filePath in (filePathPNG, filePathText, filePathEmpty, self.testDir):
            with self.subTest(fileName=filePath.name):
                self._assertError(TypeError, filePath, f"The file '{filePath}' is not a TIFF file.")

    def test_readTIFF_multiple_pages(self):
        _writeTIFF(self.filePath, [self.arr, self.arr + 1, self.arr + 2], self.tags)
        self._assertError(NotImplementedError, self.filePath, f"The file '{self.filePath}' has 3 pages. Multi-page TIFF files are not supported.")
        sitk.WriteImage(sitk.GetImageFromArray(np.stack([self.arr, self.arr + 1])), str(self.filePath))
        self._assertError(NotImplementedError, self.filePath, f"The file '{self.filePath}' has 2 pages. Multi-page TIFF files are not supported.")

    def test_readTIFF_converted_pixels(self):
        """A file for which SimpleITK does not return the pixels as they are stored is refused."""
        _writeTIFF(self.filePath, self.arr, {**self.tags, 274: ("SHORT", [2])})  # the columns are stored from right to left
        error = self._assertError(TypeError, self.filePath)
        self.assertIn("cannot be read as they are stored: the file holds 1 x 16-bit unsigned integer values per pixel and 4 x 8-bit unsigned integer values were read", str(error))

    def test_readTIFF_not_supported_pixel_type(self):
        """A file with the pixel type not known to the libraries is refused."""
        _writeTIFF(self.filePath, self.rng.random((5, 7)), self.tags)  # 64-bit float
        self._assertError(TypeError, self.filePath, f"The structure or the pixel type of the TIFF file '{self.filePath}' is not supported.")

    def test_readTIFF_error_of_SimpleITK(self):
        _writeTIFF(self.filePath, self.arr, {**self.tags, 273: ("LONG", [10**6])})  # the pixel data are not in the file
        self._assertError(RuntimeError, self.filePath)

    def test_readTIFF_size_limit(self):
        """An image above the size limit of Pillow is refused with the error of Pillow."""
        _writeTIFF(self.filePath, self.arr, {**self.tags, 256: ("LONG", [20000]), 257: ("LONG", [20000])})  # 400 megapixels declared
        self._assertError(Image.DecompressionBombError, self.filePath)

    def test_isTIFF(self):
        _writeTIFF(self.filePath, self.arr, self.tags)
        self.assertTrue(ft.ImgIO.tiff_io._isTIFF(self.filePath))
        self.assertTrue(ft.ImgIO.tiff_io._isTIFF(str(self.filePath), raiseError=True))
        for magic in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
            with self.subTest(magic=magic):
                filePath = Path.joinpath(self.testDir, "magic.dat")
                filePath.write_bytes(magic + bytes(12))
                self.assertTrue(ft.ImgIO.tiff_io._isTIFF(filePath))
        Path.joinpath(self.testDir, "other.tif").write_bytes(b"II\x00*" + bytes(12))
        Path.joinpath(self.testDir, "short.tif").write_bytes(b"II")
        for fileName in ("other.tif", "short.tif", "missing.tif", ""):
            with self.subTest(fileName=fileName):
                self.assertFalse(ft.ImgIO.tiff_io._isTIFF(Path.joinpath(self.testDir, fileName)))


if __name__ == '__main__':
    unittest.main()
