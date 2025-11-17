//
//  CandleModel.swift
//  DepthSample
//
//  Created by Pedro Cuenca on 14/11/25.
//
import CoreGraphics
import CoreImage
import CoreVideo
import Foundation
import CandleDepth
import Hub

struct DepthError: Error, CustomStringConvertible {
    var message: String

    init(_ message: String) {
      self.message = message
    }

    var description: String {
      message
    }
}

func makeCGImage(from image: inout CandleDepthImage) -> CGImage? {
    // Expect Candle to return 8‑bit RGBA.
    guard image.channels == 4, let baseAddress = image.data else { return nil }

    // Copy data and free candle buffer
    let width = Int(image.width)
    let height = Int(image.height)
    let bytesPerPixel = 4
    let bytesPerRow = width * bytesPerPixel
    let byteCount = width * height * bytesPerPixel
    assert(byteCount == image.len)

    let buffer = UnsafeBufferPointer(start: baseAddress, count: byteCount)
    let pixelData = Data(buffer: buffer)

    let bitmapInfo = CGBitmapInfo([
        .byteOrder32Big,
        CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue)
    ])
    guard let provider = CGDataProvider(data: pixelData as CFData) else { return nil }
    return CGImage(
        width: width,
        height: height,
        bitsPerComponent: 8,
        bitsPerPixel: 32,
        bytesPerRow: bytesPerRow,
        space: CGColorSpaceCreateDeviceRGB(),   // should be sRGB
        bitmapInfo: bitmapInfo,
        provider: provider,
        decode: nil,
        shouldInterpolate: true,
        intent: .defaultIntent
    )
}

func makeDepthInput(from image: CIImage, context: CIContext) -> (Data, CandleDepthImageView)? {
    let width = Int(image.extent.width.rounded(.down))
    let height = Int(image.extent.height.rounded(.down))
    guard width > 0, height > 0 else { return nil }

    guard let cgImage = context.createCGImage(image, from: image.extent) else {
        return nil
    }

    let rowBytes = width * 4
    var rgba = Data(count: rowBytes * height)
    let ok = rgba.withUnsafeMutableBytes { (bufferPtr: UnsafeMutableRawBufferPointer) -> Bool in
        guard let base = bufferPtr.baseAddress else { return false }
        guard let cgCtx = CGContext(data: base,
                                    width: width,
                                    height: height,
                                    bitsPerComponent: 8,
                                    bytesPerRow: rowBytes,
                                    space: CGColorSpaceCreateDeviceRGB(),
                                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        else { return false }
        cgCtx.draw(cgImage, in: CGRect(x: 0, y: 0, width: width, height: height))
        return true
    }
    guard ok else { return nil }

    let pointer = rgba.withUnsafeBytes { $0.bindMemory(to: UInt8.self).baseAddress! }
    let view = CandleDepthImageView(
        data: pointer,
        len: rgba.count,
        width: UInt32(width),
        height: UInt32(height),
        channels: 4
    )
    return (rgba, view)
}

func makeDepthInput(from pixelBuffer: CVPixelBuffer) -> CandleDepthImageView? {
    let pixelFormat = CVPixelBufferGetPixelFormatType(pixelBuffer)
    guard pixelFormat == kCVPixelFormatType_32BGRA else {
        return nil
    }

    CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
    defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }

    guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
    let width = CVPixelBufferGetWidth(pixelBuffer)
    let height = CVPixelBufferGetHeight(pixelBuffer)
    let rowBytes = CVPixelBufferGetBytesPerRow(pixelBuffer)
    let expectedRowBytes = width * 4
    guard rowBytes == expectedRowBytes else { return nil }

    let len = rowBytes * height
    return CandleDepthImageView(
        data: base.bindMemory(to: UInt8.self, capacity: len),
        len: len,
        width: UInt32(width),
        height: UInt32(height),
        channels: 4
    )
}

func downloadCandleModel() async throws -> URL {
    // TODO: maybe push fp16 variants to the Hub
    try await Hub.snapshot(from: "pcuenq/candle-depth-anything-v2-small", matching: ["*.fp16.safetensors"]) { progress in
        print(progress.fractionCompleted)
    }
}

func loadCandleModel() async throws {
    let downloadedTo = try await downloadCandleModel()
    let initStatus = downloadedTo.path.withCString { cPath in
        var options = CandleDepthInitOptions(asset_dir: cPath)
        return candle_depth_init(&options)
    }

    guard initStatus == Ok else {
        let lastError = String(cString: candle_depth_last_error())
        throw DepthError("Model loading error: \(lastError)")
    }
}
