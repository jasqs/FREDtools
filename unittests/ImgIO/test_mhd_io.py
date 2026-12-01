import unittest
import os
import re
import zlib
from pathlib import Path
import numpy as np
import SimpleITK as sitk
import fredtools as ft

testPath = Path(os.path.dirname(__file__))


def _parseMHD(filePath):
    """Read a MetaImage file without SimpleITK: the fields of the header and the data as a flat array."""
    content = Path(filePath).read_bytes()
    headerEnd = re.search(rb"^ElementDataFile = .*?\r?\n", content, flags=re.MULTILINE)
    fields = dict(line.split(" = ", 1) for line in content[:headerEnd.end()].decode().splitlines())
    data = content[headerEnd.end():] if fields["ElementDataFile"] == "LOCAL" else Path(filePath).parent.joinpath(fields["ElementDataFile"]).read_bytes()
    if fields.get("CompressedData") == "True":
        data = zlib.decompress(data)
    return fields, np.frombuffer(data, dtype={"MET_FLOAT": "<f4", "MET_SHORT": "<i2"}[fields["ElementType"]])


def _writeMHDText(filePath, fields, data=b""):
    """Write a MetaImage file without SimpleITK, from the lines of the header and the bytes of the data."""
    Path(filePath).write_bytes(("\n".join(fields) + "\n").encode() + data)


class _testMHD(unittest.TestCase):

    testDirName = ""

    def setUp(self):
        self.testDir = Path.joinpath(testPath, self.testDirName)
        self.testDir.mkdir(exist_ok=True)
        self.filePath = Path.joinpath(self.testDir, "test.mha")
        self.filePathHeader = Path.joinpath(self.testDir, "test.mhd")
        self.img = ft.createImg((10, 12, 14), spacing=(0.7, 1.3, 2.5), origin=(-10.5, 3.3, 7.1), fillRandom=True)
        self.arr = sitk.GetArrayFromImage(self.img)

    def tearDown(self):
        self._removeFiles()
        self.testDir.rmdir()

    def _removeFiles(self):
        for file in self.testDir.glob("*"):
            file.unlink()

    def _fileNames(self):
        return sorted(file.name for file in self.testDir.iterdir())

    def _writeMHD(self, img, filePath, **kwargs):
        """Write the image and check that the reminder is logged for the .mhd extension only."""
        if str(filePath).endswith(".mhd"):
            with self.assertLogs(ft.ImgIO.mhd_io._logger, level="WARNING") as logs:
                ft.writeMHD(img, filePath, **kwargs)
            self.assertEqual([(record.levelname, record.funcName) for record in logs.records], [("WARNING", "writeMHD")])
        else:
            with self.assertNoLogs(ft.ImgIO.mhd_io._logger, level="WARNING"):
                ft.writeMHD(img, filePath, **kwargs)


class test_writeMHD(_testMHD):

    testDirName = "test_mhd_io_write"

    def _assertError(self, errorType, img, filePath, message=None, **kwargs):
        with self.assertLogs(ft.ImgIO.mhd_io._logger, level="ERROR") as logs, self.assertRaises(errorType) as raised:
            ft.writeMHD(img, filePath, **kwargs)
        self.assertEqual(len(logs.records), 1)
        self.assertEqual((logs.records[0].name, logs.records[0].funcName, logs.records[0].getMessage()), ("fredtools.ImgIO.mhd_io", "writeMHD", str(raised.exception)))
        if message is not None:
            self.assertEqual(str(raised.exception), message)

    def test_writeMHD_single_file(self):
        self._writeMHD(self.img, self.filePath)
        self.assertEqual(self._fileNames(), ["test.mha"])
        fields, data = _parseMHD(self.filePath)
        self.assertEqual((fields["ObjectType"], fields["NDims"], fields["DimSize"], fields["ElementType"], fields["CompressedData"], fields["ElementDataFile"]), ("Image", "3", "10 12 14", "MET_FLOAT", "False", "LOCAL"))
        np.testing.assert_array_equal(data, self.arr.ravel())

    def test_writeMHD_header_and_data_files(self):
        self._writeMHD(self.img, self.filePathHeader)
        self.assertEqual(self._fileNames(), ["test.mhd", "test.raw"])
        fields, data = _parseMHD(self.filePathHeader)
        self.assertEqual((fields["ObjectType"], fields["NDims"], fields["DimSize"], fields["ElementType"], fields["CompressedData"], fields["ElementDataFile"]), ("Image", "3", "10 12 14", "MET_FLOAT", "False", "test.raw"))
        self.assertEqual(Path.joinpath(self.testDir, "test.raw").stat().st_size, self.arr.nbytes)
        np.testing.assert_array_equal(data, self.arr.ravel())

    def test_writeMHD_same_bytes_in_both_layouts(self):
        """The single file is the header followed by the data file, apart from the field pointing to the data."""
        self._writeMHD(self.img, self.filePath)
        self._writeMHD(self.img, self.filePathHeader)
        header = self.filePathHeader.read_bytes().replace(b"ElementDataFile = test.raw", b"ElementDataFile = LOCAL")
        self.assertEqual(self.filePath.read_bytes(), header + Path.joinpath(self.testDir, "test.raw").read_bytes())

    def test_writeMHD_geometry(self):
        self._writeMHD(self.img, self.filePath)
        fields, _ = _parseMHD(self.filePath)
        np.testing.assert_allclose(np.array(fields["ElementSpacing"].split(), dtype=float), [0.7, 1.3, 2.5], rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.array(fields["Offset"].split(), dtype=float), [-10.5, 3.3, 7.1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.array(fields["TransformMatrix"].split(), dtype=float).reshape(3, 3), np.eye(3), rtol=0, atol=1e-12)

    def test_writeMHD_str_path(self):
        self._writeMHD(self.img, str(self.filePath))
        self.assertEqual(self._fileNames(), ["test.mha"])
        self._removeFiles()
        self._writeMHD(self.img, str(self.filePathHeader))
        self.assertEqual(self._fileNames(), ["test.mhd", "test.raw"])

    def test_writeMHD_compression(self):
        img = ft.createImg((40, 40, 40))
        arr = sitk.GetArrayFromImage(img)
        for filePath, fileNames, dataFile in ((self.filePath, ["test.mha"], "LOCAL"), (self.filePathHeader, ["test.mhd", "test.zraw"], "test.zraw")):
            with self.subTest(fileName=filePath.name):
                self._removeFiles()
                self._writeMHD(img, filePath, useCompression=True)
                self.assertEqual(self._fileNames(), fileNames)
                fields, data = _parseMHD(filePath)
                self.assertEqual((fields["CompressedData"], fields["ElementDataFile"]), ("True", dataFile))
                np.testing.assert_array_equal(data, arr.ravel())
                self.assertLess(sum(Path.joinpath(self.testDir, fileName).stat().st_size for fileName in fileNames), arr.nbytes / 10)

    def test_writeMHD_compressionLevel(self):
        arr = (np.arange(40 * 40 * 40) % 97).astype("int16").reshape(40, 40, 40)
        img = sitk.GetImageFromArray(arr)
        fileSizes = {}
        for compressionLevel in (1, 9):
            self._writeMHD(img, self.filePath, useCompression=True, compressionLevel=compressionLevel)
            fileSizes[compressionLevel] = self.filePath.stat().st_size
            np.testing.assert_array_equal(_parseMHD(self.filePath)[1], arr.ravel())
        self.assertLess(fileSizes[1], arr.nbytes)
        self.assertLessEqual(fileSizes[9], fileSizes[1])

    def test_writeMHD_reminder(self):
        """A warning reminds that the .mhd extension means a header with a separate data file."""
        for useCompression, dataExtension in ((False, ".raw"), (True, ".zraw")):
            with self.subTest(useCompression=useCompression):
                with self.assertLogs(ft.ImgIO.mhd_io._logger, level="WARNING") as logs:
                    ft.writeMHD(self.img, self.filePathHeader, useCompression=useCompression)
                self.assertEqual([(record.levelname, record.name, record.funcName) for record in logs.records], [("WARNING", "fredtools.ImgIO.mhd_io", "writeMHD")])
                self.assertEqual(logs.records[0].getMessage(), f"The image was written to the header file '{self.filePathHeader}' and the separate data file '{self.filePathHeader.with_suffix(dataExtension)}'. "
                                 "Use the '.mha' extension to write a single file, which the earlier versions of FREDtools wrote for the '.mhd' extension. This warning will be removed in a future version.")
        with self.assertNoLogs(ft.ImgIO.mhd_io._logger, level="WARNING"):
            ft.writeMHD(self.img, self.filePath)

    def test_writeMHD_wrong_extension(self):
        for fileName in ("test.nrrd", "test.MHA", "test.MHD", "test.mhd.gz", "test.raw", "test"):
            with self.subTest(fileName=fileName):
                filePath = Path.joinpath(self.testDir, fileName)
                self._assertError(ValueError, self.img, filePath, f"The extension of the file '{filePath}' must be '.mha' (a single file) or '.mhd' (a header with a separate data file).")
                self.assertEqual(self._fileNames(), [])

    def test_writeMHD_wrong_image(self):
        with self.assertRaises(TypeError):
            ft.writeMHD(self.arr, self.filePath)  # type: ignore
        self.assertEqual(self._fileNames(), [])

    def test_writeMHD_no_singleFile_parameter(self):
        """The layout is chosen by the extension, and not by a parameter."""
        for singleFile in (True, False):
            with self.subTest(singleFile=singleFile), self.assertRaises(TypeError):
                ft.writeMHD(self.img, self.filePathHeader, singleFile=singleFile)  # type: ignore
        self.assertEqual(self._fileNames(), [])

    def test_writeMHD_overwrite(self):
        self._writeMHD(self.img, self.filePath)
        self._writeMHD(self.img, self.filePath)
        self._writeMHD(self.img, self.filePath, overwrite=True)
        self._assertError(ValueError, self.img, self.filePath, f"{self.filePath} file already exists.", overwrite=False)

    def test_writeMHD_overwrite_header_and_data_files(self):
        self._writeMHD(self.img, self.filePathHeader, overwrite=False)
        self._assertError(ValueError, self.img, self.filePathHeader, f"{self.filePathHeader} file already exists.", overwrite=False)
        self._writeMHD(self.img * 2, self.filePathHeader)
        np.testing.assert_array_equal(_parseMHD(self.filePathHeader)[1], self.arr.ravel() * 2)

    def test_writeMHD_overwrite_data_file(self):
        # a data file of the same name is not replaced, also when no header exists
        filePathData = Path.joinpath(self.testDir, "test.raw")
        filePathData.write_bytes(b"other data")
        self._assertError(ValueError, self.img, self.filePathHeader, f"{filePathData} file already exists.", overwrite=False)
        self.assertEqual(self._fileNames(), ["test.raw"])
        # the data file of a compressed image has another name
        self._writeMHD(self.img, self.filePathHeader, overwrite=False, useCompression=True)
        self.assertEqual(self._fileNames(), ["test.mhd", "test.raw", "test.zraw"])
        self.assertEqual(filePathData.read_bytes(), b"other data")
        # and it is not replaced as well
        self.filePathHeader.unlink()
        self._assertError(ValueError, self.img, self.filePathHeader, f"{Path.joinpath(self.testDir, 'test.zraw')} file already exists.", overwrite=False, useCompression=True)
        # a single file does not touch the data files
        self._writeMHD(self.img, self.filePath, overwrite=False)
        self.assertEqual(self._fileNames(), ["test.mha", "test.raw", "test.zraw"])
        self.assertEqual(filePathData.read_bytes(), b"other data")

    def test_writeMHD_metadata(self):
        self.img.SetMetaData("ROIName", "PTV 1")
        self.img.SetMetaData("ROIColor", "[255, 0, 0]")
        self.img.SetMetaData("empty", "")
        metadata = {key: self.img.GetMetaData(key) for key in self.img.GetMetaDataKeys()}
        for filePath in (self.filePath, self.filePathHeader):
            with self.subTest(fileName=filePath.name):
                self._writeMHD(self.img, filePath)
                fields, data = _parseMHD(filePath)
                # an entry with an empty value cannot be saved in a MetaImage file
                self.assertEqual((fields["ROIName"], fields["ROIColor"]), ("PTV 1", "[255, 0, 0]"))
                self.assertNotIn("empty", fields)
                np.testing.assert_array_equal(data, self.arr.ravel())
                # the metadata of the image are not changed
                self.assertEqual({key: self.img.GetMetaData(key) for key in self.img.GetMetaDataKeys()}, metadata)

    def test_writeMHD_metadata_of_copied_image(self):
        """An image which shares its data with another image is written and both images keep their metadata."""
        self.img.SetMetaData("ROIName", "PTV 1")
        self.img.SetMetaData("empty", "")
        self.img.SetMetaData("zLast", "last")
        metadata = {key: self.img.GetMetaData(key) for key in self.img.GetMetaDataKeys()}
        imgCopy = sitk.Image(self.img)
        self._writeMHD(imgCopy, self.filePath)
        fields, data = _parseMHD(self.filePath)
        self.assertEqual((fields["ROIName"], fields["zLast"]), ("PTV 1", "last"))
        np.testing.assert_array_equal(data, self.arr.ravel())
        self.assertEqual({key: imgCopy.GetMetaData(key) for key in imgCopy.GetMetaDataKeys()}, metadata)
        self.assertEqual({key: self.img.GetMetaData(key) for key in self.img.GetMetaDataKeys()}, metadata)

    def test_writeMHD_metadata_not_saved(self):
        """A metadata entry which would damage the file is refused and nothing is written."""
        cases = {"line break inside": ("note", "line 1\nline 2", "its value contains a line break"),
                 "line break at the end": ("note", "line 1\n", "its value contains a line break"),
                 "line break of Windows": ("note", "line 1\r\nline 2", "its value contains a line break"),
                 "key of the data file field": ("ElementDataFile", "other.raw", "it has the name of the header field describing the data file")}
        for name, (key, value, reason) in cases.items():
            for filePath in (self.filePath, self.filePathHeader):
                with self.subTest(case=name, fileName=filePath.name):
                    img = sitk.GetImageFromArray(self.arr)
                    img.SetMetaData("ROIName", "PTV 1")
                    img.SetMetaData(key, value)
                    self._assertError(ValueError, img, filePath, f"The metadata entry '{key}' cannot be saved in a MetaImage file, because {reason}.")
                    self.assertEqual(self._fileNames(), [])
                    self.assertEqual(img.GetMetaData(key), value)

    def test_writeMHD_displayInfo(self):
        with self.assertLogs(ft.ImgIO.mhd_io._logger, level="INFO") as logs:
            ft.writeMHD(self.img, self.filePath, displayInfo=True)
        self.assertEqual([record.levelname for record in logs.records], ["INFO"])

    def test_writeMHD_error_of_SimpleITK(self):
        # a folder which does not exist
        with self.assertLogs(ft.ImgIO.mhd_io._logger, level="ERROR") as logs, self.assertRaises(RuntimeError) as raised:
            ft.writeMHD(self.img, Path.joinpath(self.testDir, "missing", "test.mha"))
        self.assertEqual((logs.records[0].funcName, logs.records[0].getMessage()), ("writeMHD", str(raised.exception)))
        self.assertEqual(self._fileNames(), [])

    def test_writeMHD_warning_display_of_ITK(self):
        """The display of the ITK warnings, switched off for the time of writing, is restored."""
        self.img.SetMetaData("empty", "")
        warningDisplay = sitk.ProcessObject.GetGlobalWarningDisplay()
        try:
            for warningDisplayGiven in (True, False):
                with self.subTest(warningDisplay=warningDisplayGiven):
                    sitk.ProcessObject.SetGlobalWarningDisplay(warningDisplayGiven)
                    self._writeMHD(self.img, self.filePath)
                    self.assertEqual(sitk.ProcessObject.GetGlobalWarningDisplay(), warningDisplayGiven)
                    with self.assertLogs(ft.ImgIO.mhd_io._logger, level="ERROR"), self.assertRaises(RuntimeError):
                        ft.writeMHD(self.img, Path.joinpath(self.testDir, "missing", "test.mha"))
                    self.assertEqual(sitk.ProcessObject.GetGlobalWarningDisplay(), warningDisplayGiven)
        finally:
            sitk.ProcessObject.SetGlobalWarningDisplay(warningDisplay)


class test_readMHD(_testMHD):

    testDirName = "test_mhd_io_read"

    def _assertSameImg(self, img, imgRef):
        # the geometry of an image is saved exactly in a MetaImage file
        self.assertEqual((img.GetSize(), img.GetOrigin(), img.GetSpacing(), img.GetDirection()), (imgRef.GetSize(), imgRef.GetOrigin(), imgRef.GetSpacing(), imgRef.GetDirection()))
        self.assertEqual((img.GetPixelID(), img.GetNumberOfComponentsPerPixel()), (imgRef.GetPixelID(), imgRef.GetNumberOfComponentsPerPixel()))
        np.testing.assert_array_equal(sitk.GetArrayFromImage(img), sitk.GetArrayFromImage(imgRef))

    def _assertError(self, errorType, fileNames, message=None):
        with self.assertLogs(ft.ImgIO.mhd_io._logger, level="ERROR") as logs, self.assertRaises(errorType) as raised:
            ft.readMHD(fileNames)
        self.assertEqual(len(logs.records), 1)
        self.assertEqual((logs.records[0].name, logs.records[0].funcName, logs.records[0].getMessage()), ("fredtools.ImgIO.mhd_io", "readMHD", str(raised.exception)))
        if message is not None:
            self.assertEqual(str(raised.exception), message)

    def test_readMHD_single_file(self):
        self._writeMHD(self.img, self.filePath)
        for fileName in (self.filePath, str(self.filePath), [self.filePath]):
            with self.subTest(fileName=type(fileName).__name__):
                result = ft.readMHD(fileName)
                self.assertIsInstance(result, sitk.Image)
                self._assertSameImg(result, self.img)

    def test_readMHD_header_and_data_files(self):
        self._writeMHD(self.img, self.filePathHeader)
        self._assertSameImg(ft.readMHD(self.filePathHeader), self.img)

    def test_readMHD_multiple_files(self):
        self._writeMHD(self.img, self.filePath)
        self._writeMHD(self.img * 2, self.filePathHeader)
        fileNames = [self.filePath, self.filePathHeader]
        for name, fileNamesGiven in (("list", fileNames), ("tuple", tuple(fileNames)), ("strings", list(map(str, fileNames))), ("generator", (fileName for fileName in fileNames))):
            with self.subTest(fileNames=name):
                with self.assertLogs(ft.ImgIO.mhd_io._logger, level="DEBUG") as logs:
                    result = ft.readMHD(fileNamesGiven)
                self.assertEqual(logs.records[-1].getMessage(), f"Read 2 files from:\n\t{self.filePath}\n\t{self.filePathHeader}")
                self.assertIsInstance(result, tuple)
                self.assertEqual(len(result), 2)
                self._assertSameImg(result[0], self.img)
                self._assertSameImg(result[1], self.img * 2)

    def test_readMHD_displayInfo(self):
        self._writeMHD(self.img, self.filePath)
        with self.assertLogs(ft.ImgIO.mhd_io._logger, level="INFO") as logs:
            ft.readMHD(self.filePath, displayInfo=True)
        self.assertEqual([record.levelname for record in logs.records], ["INFO"])

    def test_readMHD_compare(self):
        """An image written and read is the same image, for both layouts, with and without the compression."""
        rng = np.random.default_rng(1)

        def createImg(shape, dtype="float32", isVector=False, direction=None):
            img = sitk.GetImageFromArray((rng.random(shape) * 100).astype(dtype), isVector=isVector)
            img.SetSpacing([0.7, 1.3, 2.5, 4.0][:img.GetDimension()])
            img.SetOrigin([-10.5, 3.3, 7.1, 1.0][:img.GetDimension()])
            if direction is not None:
                img.SetDirection(np.array(direction, dtype=float).ravel().tolist())
            return img

        imgNaN = createImg((4, 5, 6))
        imgNaN[0, 0, 0], imgNaN[1, 0, 0], imgNaN[2, 0, 0] = np.nan, np.inf, -np.inf
        angle = np.deg2rad(30)
        imgs = {"2D": createImg((5, 6)),
                "3D": createImg((4, 5, 6)),
                "4D": createImg((3, 4, 5, 6), isVector=False),
                "2D vector": createImg((5, 6, 3), isVector=True),
                "3D vector": createImg((4, 5, 6, 3), isVector=True),
                "uint8": createImg((4, 5, 6), dtype="uint8"),
                "int16": createImg((4, 5, 6), dtype="int16"),
                "int64": createImg((4, 5, 6), dtype="int64"),
                "float64": createImg((4, 5, 6), dtype="float64"),
                "NaN and inf": imgNaN,
                "flipped axes": createImg((4, 5, 6), direction=np.diag([-1, 1, -1])),
                "permuted axes": createImg((4, 5, 6), direction=[[0, 1, 0], [0, 0, 1], [1, 0, 0]]),
                "rotated": createImg((4, 5, 6), direction=[[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])}
        self.assertEqual([imgs[name].GetDimension() for name in ("2D", "3D", "4D", "2D vector", "3D vector")], [2, 3, 4, 2, 3])
        for name, img in imgs.items():
            for filePath in (self.filePath, self.filePathHeader):
                for useCompression in (False, True):
                    with self.subTest(img=name, fileName=filePath.name, useCompression=useCompression):
                        self._removeFiles()
                        self._writeMHD(img, filePath, useCompression=useCompression)
                        self._assertSameImg(ft.readMHD(filePath), img)

    def test_readMHD_metadata(self):
        metadata = {"ROIName": "PTV 1", "ROIColor": "[255, 0, 0]", "key with spaces": "value = with signs"}
        for key, value in metadata.items():
            self.img.SetMetaData(key, value)
        self.img.SetMetaData("empty", "")
        for filePath in (self.filePath, self.filePathHeader):
            with self.subTest(fileName=filePath.name):
                self._writeMHD(self.img, filePath)
                result = ft.readMHD(filePath)
                self.assertEqual({key: result.GetMetaData(key) for key in metadata}, metadata)
                self.assertFalse(result.HasMetaDataKey("empty"))

    def test_readMHD_single_file_with_mhd_extension(self):
        """The single files with the .mhd extension, written by the earlier versions of FREDtools, are read."""
        self._writeMHD(self.img, self.filePath)
        self.filePath.rename(self.filePathHeader)
        self.assertEqual(self._fileNames(), ["test.mhd"])
        self.assertEqual(_parseMHD(self.filePathHeader)[0]["ElementDataFile"], "LOCAL")
        self._assertSameImg(ft.readMHD(self.filePathHeader), self.img)
        # the files of the test data are of this kind
        filePathTestData = sorted(Path.joinpath(testPath.parent, "testData", "MHDImages").glob("*.mhd"))[0]
        self.assertIn(b"\nElementDataFile = LOCAL\n", filePathTestData.read_bytes())
        self.assertIsInstance(ft.readMHD(filePathTestData), sitk.Image)

    def test_readMHD_header_with_mha_extension(self):
        """The layout of the file is recognised by its header and not by its extension."""
        self._writeMHD(self.img, self.filePathHeader)
        self.filePathHeader.rename(self.filePath)
        self.assertEqual(self._fileNames(), ["test.mha", "test.raw"])
        self._assertSameImg(ft.readMHD(self.filePath), self.img)

    def test_readMHD_other_header(self):
        """Files written by other programs: compressed data, big-endian data, lines ending as in Windows and a data file with another name."""
        arr = np.arange(24, dtype="<i2")
        fields = ["ObjectType = Image", "NDims = 3", "DimSize = 4 3 2", "ElementSpacing = 0.5 1.5 2.5", "Offset = 10 20 30", "myKey = my value", "ElementType = MET_SHORT"]
        cases = {"raw": (fields + ["ElementDataFile = LOCAL"], arr.tobytes(), None),
                 "compressed": (fields + ["CompressedData = True", f"CompressedDataSize = {len(zlib.compress(arr.tobytes()))}", "ElementDataFile = LOCAL"], zlib.compress(arr.tobytes()), None),
                 "big endian": (fields + ["BinaryDataByteOrderMSB = True", "ElementDataFile = LOCAL"], arr.astype(">i2").tobytes(), None),
                 "lines of Windows": ([field + "\r" for field in fields + ["ElementDataFile = data.bin"]], b"", arr.tobytes()),
                 "data file": (fields + ["ElementDataFile = data.bin"], b"", arr.tobytes())}
        for name, (fieldsFile, data, dataFile) in cases.items():
            with self.subTest(case=name):
                self._removeFiles()
                _writeMHDText(self.filePathHeader, fieldsFile, data)
                if dataFile is not None:
                    Path.joinpath(self.testDir, "data.bin").write_bytes(dataFile)
                self.assertTrue(ft.ImgIO.mhd_io._isMHD(self.filePathHeader))
                result = ft.readMHD(self.filePathHeader)
                self.assertEqual((result.GetSize(), result.GetPixelID(), result.GetSpacing(), result.GetOrigin()), ((4, 3, 2), sitk.sitkInt16, (0.5, 1.5, 2.5), (10, 20, 30)))
                np.testing.assert_array_equal(sitk.GetArrayFromImage(result).ravel(), arr)
                self.assertEqual(result.GetMetaData("myKey"), "my value")

    def test_readMHD_missing_file(self):
        filePath = Path.joinpath(self.testDir, "missing.mha")
        self._assertError(FileNotFoundError, filePath, f"The file '{filePath}' does not exist.")
        self._writeMHD(self.img, self.filePath)
        self._assertError(FileNotFoundError, [self.filePath, filePath], f"The file '{filePath}' does not exist.")

    def test_readMHD_not_MHD_file(self):
        filePathNRRD = Path.joinpath(self.testDir, "test.nrrd")
        ft.writeNRRD(self.img, filePathNRRD)
        filePathText = Path.joinpath(self.testDir, "text.mhd")
        filePathText.write_text("NDims is not a field here\nand ElementDataFile = neither")
        filePathEmpty = Path.joinpath(self.testDir, "empty.mha")
        filePathEmpty.write_bytes(b"")
        for filePath in (filePathNRRD, filePathText, filePathEmpty, self.testDir):
            with self.subTest(fileName=filePath.name):
                self._assertError(TypeError, filePath, f"The file '{filePath}' is not a MetaImage file.")

    def test_readMHD_missing_data_file(self):
        self._writeMHD(self.img, self.filePathHeader)
        Path.joinpath(self.testDir, "test.raw").unlink()
        self._assertError(RuntimeError, self.filePathHeader)

    def test_isMHD(self):
        self._writeMHD(self.img, self.filePath)
        self._writeMHD(self.img, self.filePathHeader)
        self._writeMHD(self.img, Path.joinpath(self.testDir, "compressed.mha"), useCompression=True)
        ft.writeNRRD(self.img, Path.joinpath(self.testDir, "test.nrrd"))
        self.assertTrue(ft.ImgIO.mhd_io._isMHD(self.filePath))
        self.assertTrue(ft.ImgIO.mhd_io._isMHD(self.filePathHeader))
        self.assertTrue(ft.ImgIO.mhd_io._isMHD(Path.joinpath(self.testDir, "compressed.mha")))
        self.assertTrue(ft.ImgIO.mhd_io._isMHD(str(self.filePath), raiseError=True))
        for fileName in ("test.nrrd", "test.raw", "missing.mha", ""):
            with self.subTest(fileName=fileName):
                self.assertFalse(ft.ImgIO.mhd_io._isMHD(Path.joinpath(self.testDir, fileName)))


if __name__ == '__main__':
    unittest.main()
