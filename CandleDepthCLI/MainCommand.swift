import ArgumentParser
import CoreImage
import ImageIO
import UniformTypeIdentifiers

import CandleDepth
import Hub

// The candle DINOv2 implementation seems to expect square images
let targetSize = CGSize(width: 518, height: 518)
let context = CIContext()

struct DepthError: Error, CustomStringConvertible {
    var message: String

    init(_ message: String) {
      self.message = message
    }

    var description: String {
      message
    }
}

@main
struct MainCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "depth",
        abstract: "Performs depth estimation on an image."
    )

    @Option(name: .shortAndLong, help: "The input image file.")
    var input: String

    @Option(name: .shortAndLong, help: "The output image file.")
    var output: String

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

    mutating func run() async throws {
        // Load model
        try await loadCandleModel()

        // Load the input image
        guard let inputImage = CIImage(contentsOf: URL(filePath: input)) else {
            print("Failed to load image.")
            throw ExitCode(EXIT_FAILURE)
        }
        print("Original image size \(inputImage.extent)")

        let resizedImage = inputImage.resized(to: targetSize)

        // TODO: in a video app, we would want to use the CVPixelBuffer memory directly

        // Render to CandleDepthImageView
        guard let (data, candleInputImage) = makeDepthInput(from: resizedImage, context: context) else {
            throw DepthError("Could not render image as CandleDepthImageView")
        }

        var candleOutputImage = CandleDepthImage()

        // Run inference
        let clock = ContinuousClock()
        let start = clock.now
        var candleRequest = CandleDepthRequest(image: candleInputImage, use_color_map: 0)
        let status = candle_depth_infer(&candleRequest, &candleOutputImage)
        guard status == Ok else {
            let lastError = String(cString: candle_depth_last_error())
            throw DepthError("Candle depth inference error: \(lastError)") 
        }
        var duration = clock.now - start
        print("Model inference took \(duration.formatted(.units(allowed: [.seconds, .milliseconds])))")

        // Run a second inference after warmup
        let status2 = candle_depth_infer(&candleRequest, &candleOutputImage)
        guard status2 == Ok else {
            let lastError = String(cString: candle_depth_last_error())
            throw DepthError("Candle depth inference error: \(lastError)")
        }
        duration = clock.now - start - duration
        print("Second inference took \(duration.formatted(.units(allowed: [.seconds, .milliseconds])))")

        // TODO: In a real app we could maybe use a pixel buffer instead. Candle could ideally write into the pixel buffer memory.
        guard let cgImage = makeCGImage(from: &candleOutputImage) else {
            throw DepthError("Could not represent result as CGImage")
        }
        // We would keep it around in an iterative app
        candle_depth_free_image(&candleOutputImage)

        // Undo the scale to match the original image size
        var outputImage = CIImage(cgImage: cgImage)
        outputImage = outputImage.resized(to: CGSize(width: inputImage.extent.width, height: inputImage.extent.height))

        // Save the depth image
        context.writePNG(outputImage, to: URL(filePath: output))
    }
}
